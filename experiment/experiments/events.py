"""
Определение событий розыгрыша по кадрам системы зрения (чистые функции, без сети).

Исход передачи определяется ТОЛЬКО по наблюдаемому движению мяча и роботов, а не по
самооценке алгоритма: так результат одинаково измеряется для всех вариантов.
Журнал решений используется лишь для сопоставления плана (точка, t_b, Delta) с фактом.

Формат кадра (мировые координаты, мм; время — time.time() рабочей машины):
  {"t": 1700000000.123, "b": [x, y] | null, "B": {"0": [x, y, th], ...}, "Y": {...}}
Метаданные розыгрыша (meta): ally ("B"/"Y"), attack_sign (+1/-1), roles {gk, passer, receiver},
t_start (момент RUN), field (half_length, half_width, goal_half_width).
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

# --- пороги (мм, с, мм/с); значения обоснованы в МЕТОДИКА-RU.md ---
CONTACT_R = 90 + 21.5 + 45  # касание: центр робота — центр мяча
KICK_SPEED = 700.0  # мяч «отправлен»
KICK_AWAY = 200.0  # и удалился от передающего
STOP_SPEED = 100.0
STOP_TIME = 0.3
CONTROL_TIME = 0.2  # непрерывный контакт для «принял под контроль»
SHOT_SPEED = 1500.0
OUT_TOL = 30.0


def _series(frames: list[dict], meta: dict):
    s = meta["attack_sign"]
    t = np.array([f["t"] for f in frames], dtype=float) - meta["t_start"]
    ball = np.array([f["b"] if f.get("b") else [np.nan, np.nan] for f in frames], dtype=float) * s
    # заполнение коротких пропусков мяча линейной интерполяцией
    for k in range(2):
        col = ball[:, k]
        ok = ~np.isnan(col)
        if ok.sum() >= 2:
            ball[:, k] = np.interp(t, t[ok], col[ok])
    ally_key = meta["ally"]
    opp_key = "Y" if ally_key == "B" else "B"
    robots: dict[tuple[str, int], np.ndarray] = {}
    for team, tag in ((ally_key, "A"), (opp_key, "O")):
        ids = sorted({int(i) for f in frames for i in f.get(team, {})})
        for rid in ids:
            arr = np.full((len(frames), 2), np.nan)
            for i, f in enumerate(frames):
                p = f.get(team, {}).get(str(rid))
                if p is not None:
                    arr[i] = [p[0] * s, p[1] * s]
            # протянуть последнее известное положение вперёд/назад
            for k in range(2):
                col = arr[:, k]
                ok = ~np.isnan(col)
                if ok.any():
                    arr[:, k] = np.interp(t, t[ok], col[ok])
            robots[(tag, rid)] = arr
    # скорость мяча: центральная разность по окну ±2 кадра
    v = np.zeros_like(ball)
    n = len(t)
    for i in range(n):
        a, b = max(0, i - 2), min(n - 1, i + 2)
        if t[b] > t[a]:
            v[i] = (ball[b] - ball[a]) / (t[b] - t[a])
    speed = np.linalg.norm(v, axis=1)
    return t, ball, v, speed, robots


def _first(mask: np.ndarray, start: int = 0) -> Optional[int]:
    idx = np.flatnonzero(mask[start:])
    return int(idx[0] + start) if len(idx) else None


def analyze_trial(meta: dict, frames: list[dict], decisions: Optional[list[dict]] = None) -> dict[str, Any]:
    """Показатели одного розыгрыша. Все координаты результата — в системе атаки."""
    out: dict[str, Any] = {
        "trial": meta.get("trial_id"),
        "variant": meta.get("variant"),
        "algo": meta.get("algo"),
        "scenario": meta.get("scenario"),
        "seed": meta.get("seed"),
        "end_reason": meta.get("end_reason"),
    }
    if len(frames) < 5:
        out["outcome"] = "no_data"
        return out
    fld = meta.get("field", {})
    L = fld.get("half_length", 2250.0)
    W = fld.get("half_width", 1500.0)
    GW = fld.get("goal_half_width", 400.0)
    t, ball, v, speed, robots = _series(frames, meta)
    roles = meta["roles"]
    passer_k, recv_k = ("A", int(roles["passer"])), ("A", int(roles["receiver"]))
    if passer_k not in robots or recv_k not in robots:
        out["outcome"] = "no_data"
        return out
    dist = {k: np.linalg.norm(p - ball, axis=1) for k, p in robots.items()}
    start = _first(t >= 0) or 0

    # ---------- владение передающего и удар
    p_contact = dist[passer_k] <= CONTACT_R
    first_contact = _first(p_contact, start)
    kick_i = None
    if first_contact is not None:
        cand = (speed > KICK_SPEED) & (dist[passer_k] > KICK_AWAY)
        j = _first(cand, first_contact)
        if j is not None:
            last = np.flatnonzero(p_contact[: j + 1])
            kick_i = int(last[-1]) if len(last) else j
    out["t_first_contact"] = None if first_contact is None else round(float(t[first_contact]), 3)
    if kick_i is None:
        out["outcome"] = "no_pass"
        out["success"] = 0
        out["attempt"] = 0
        _decision_stats(out, meta, decisions, None)
        return out
    out["attempt"] = 1
    t_k = float(t[kick_i])
    out["t_kick"] = round(t_k, 3)
    out["hold_time"] = round(t_k - float(t[first_contact]), 3)
    w = (t >= t_k) & (t <= t_k + 0.25)
    out["kick_speed_meas"] = round(float(speed[w].max()), 1) if w.any() else None
    j15 = _first(t >= t_k + 0.15, kick_i) or kick_i
    d = ball[j15] - ball[kick_i]
    out["kick_dir_deg"] = round(math.degrees(math.atan2(d[1], d[0])), 1)
    out["kick_x"], out["kick_y"] = round(float(ball[kick_i][0]), 1), round(float(ball[kick_i][1]), 1)

    # ---------- первое касание после удара / выход / остановка
    outcome, toucher, touch_i, stop_i = None, None, None, None
    i0 = _first(t >= t_k + 0.08, kick_i) or kick_i + 1
    for i in range(i0, len(t)):
        x, y = ball[i]
        if abs(x) > L + OUT_TOL or abs(y) > W + OUT_TOL:
            if abs(x) > L and abs(y) <= GW:
                outcome = "goal_direct" if x > 0 else "own_goal"
            else:
                outcome = "out"
            touch_i = i
            break
        near = [(dist[k][i], k) for k in robots if dist[k][i] <= CONTACT_R and not (k == passer_k and t[i] < t_k + 0.4)]
        if near:
            toucher = min(near)[1]
            touch_i = i
            break
        if stop_i is None and speed[i] < STOP_SPEED:
            j = _first(t >= t[i] + STOP_TIME, i)
            if j is not None and np.all(speed[i : j + 1] < STOP_SPEED):
                stop_i = i
    if outcome is None:
        if toucher is None:
            outcome = "stopped_none" if stop_i is not None else "unresolved"
        else:
            team, _ = toucher
            if stop_i is not None and stop_i < touch_i:
                outcome = "stopped_ally" if team == "A" else "stopped_opp"
            elif toucher == recv_k:
                outcome = "received"
            elif team == "A":
                outcome = "ally_other"
            else:
                outcome = "intercepted"
    out["outcome"] = outcome
    out["success"] = int(outcome == "received")
    out["toucher"] = None if toucher is None else f"{toucher[0]}{toucher[1]}"
    if touch_i is not None:
        out["t_touch"] = round(float(t[touch_i]), 3)
        out["flight_time"] = round(float(t[touch_i]) - t_k, 3)
        out["touch_x"], out["touch_y"] = round(float(ball[touch_i][0]), 1), round(float(ball[touch_i][1]), 1)
        out["advance"] = round(float(ball[touch_i][0] - ball[kick_i][0]), 1)
        out["progressive"] = int(outcome == "received" and ball[touch_i][0] - ball[kick_i][0] >= 500)

    # ---------- после приёма: контроль, удар, гол
    if outcome == "received":
        rc = dist[recv_k] <= CONTACT_R + 30
        w1 = (t >= t[touch_i]) & (t <= t[touch_i] + 1.0)
        dt = np.diff(t, prepend=t[0])
        out["controlled"] = int(float(np.sum(dt[w1 & rc])) >= CONTROL_TIME)
        shot, goal = 0, 0
        for i in range(touch_i + 1, len(t)):
            if t[i] > t[touch_i] + 4.0:
                break
            if not shot and speed[i] > SHOT_SPEED and dist[recv_k][i] > KICK_AWAY:
                if v[i][0] > 0:
                    y_at = ball[i][1] + v[i][1] * (L - ball[i][0]) / v[i][0]
                    shot = int(abs(y_at) <= GW + 100)
                    if shot:
                        out["controlled"] = 1  # удар в одно касание тоже считается обработкой
            if ball[i][0] > L and abs(ball[i][1]) <= GW:
                goal = 1
                break
        out["shot_after"] = shot
        out["goal_after"] = goal
    _decision_stats(out, meta, decisions, float(frames[kick_i]["t"]))
    return out


def _decision_stats(out: dict, meta: dict, decisions: Optional[list[dict]], kick_wall_t: Optional[float]) -> None:
    """Сопоставление с журналом решений: план на момент удара, время расчёта, смены точки."""
    if not decisions:
        return
    ticks = [d for d in decisions if d.get("ev") == "tick"]
    if ticks:
        ms = np.array([d["compute_ms"] for d in ticks], dtype=float)
        out["compute_ms_mean"] = round(float(ms.mean()), 2)
        out["compute_ms_p95"] = round(float(np.percentile(ms, 95)), 2)
        out["compute_ms_max"] = round(float(ms.max()), 2)
        out["share_ticks_with_pass"] = round(float(np.mean([bool(d["has_pass"]) for d in ticks])), 3)
        # смены выбранной точки, пока передающий у мяча (до удара)
        pre = [d for d in ticks if d.get("near_ball") and d.get("target") and (kick_wall_t is None or d["t"] <= kick_wall_t)]
        sw = 0
        for a, b in zip(pre, pre[1:]):
            if math.dist(a["target"], b["target"]) > 300:
                sw += 1
        dur = (pre[-1]["t"] - pre[0]["t"]) if len(pre) > 1 else 0.0
        out["target_switches"] = sw
        out["switch_rate"] = round(sw / dur, 3) if dur > 0.2 else None
    plan = None
    kd = [d for d in decisions if d.get("ev") == "kick_detected"]
    if kd:
        plan = kd[0]["decision"]
    elif kick_wall_t is not None:
        before = [d for d in ticks if d["t"] <= kick_wall_t and d.get("has_pass")]
        plan = before[-1] if before else None
    if plan is None:
        return
    out["plan_label"] = plan.get("label")
    out["plan_margin"] = plan.get("margin")
    out["plan_intercept"] = plan.get("intercept_score")
    out["plan_t_ball"] = plan.get("t_ball")
    out["plan_voltage"] = plan.get("voltage")
    out["plan_kick_speed"] = plan.get("kick_speed")
    out["plan_one_touch"] = int(bool(plan.get("one_touch")))
    tgt = plan.get("target")
    if tgt is not None:
        out["plan_x"], out["plan_y"] = tgt
        if "touch_x" in out:
            out["recv_error_mm"] = round(math.dist(tgt, (out["touch_x"], out["touch_y"])), 1)
        if "flight_time" in out and plan.get("t_ball"):
            out["time_error_s"] = round(out["flight_time"] - plan["t_ball"], 3)
        if "kick_x" in out:
            plan_dir = math.degrees(math.atan2(tgt[1] - out["kick_y"], tgt[0] - out["kick_x"]))
            err = (out["kick_dir_deg"] - plan_dir + 180) % 360 - 180
            out["dir_error_deg"] = round(err, 1)


def quick_status(meta: dict, frames: list[dict]) -> dict[str, Any]:
    """Упрощённая проверка для досрочного завершения розыгрыша в runner.py."""
    res = analyze_trial(meta, frames, None)
    return {"outcome": res.get("outcome"), "t_touch": res.get("t_touch"), "t_kick": res.get("t_kick")}
