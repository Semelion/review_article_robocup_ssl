"""
Правила выбора передачи. Каждый класс реализует один вариант из статьи (раздел VI):

  B0 — исходная стратегия: фиксированная точка приёма (позиция получателя в начале
       розыгрыша) и сила удара по формуле заготовки SPbUnited (get_pass_voltage).
  A1 — модель 1, ZJUNlict 2019: полный перебор направлений и скоростей удара,
       время первого перехвата своими/соперником, взвешенная сумма признаков.
  A2 — модель 2, TIGERs 2025: случайная выборка точек в области достижимости
       получателя, независимые оценки, поэтапный выбор (4 фазы).
  A3 — модель 3, RobôCIn 2026: сетка 24x18, семь признаков, нечёткая классификация
       FTOPSIS-Class (оптимальная / приемлемая / неоптимальная), гистерезис.

Модели времени (мяч, свои, соперник) и ограничения допустимости — общие (models.py).
Отличия от первоисточников перечислены в ALGORITHMS-RU.md.
"""

from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np

from . import models as M
from .models import Decision, Snapshot


def one_touch_rule(ev: dict, i: int, cfg) -> bool:
    """Общее правило приёма «в одно касание» для B0/A1/A3."""
    return bool(
        ev["redirect_angle"][i] <= math.radians(cfg["redirect_max_angle_deg"]) and ev["goal_chance"][i] >= 0.3
    )


class BaseSelector:
    name = "base"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.prev_target: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Сброс памяти между розыгрышами (новый trial)."""
        self.prev_target = None

    def on_pass_result(self, success: bool) -> None:  # noqa: D401
        """Обратная связь об исходе передачи (используется только A2 при a2_adaptive)."""

    def select(self, snap: Snapshot) -> Decision:
        t0 = time.perf_counter()
        dec = self._select(snap)
        dec.compute_ms = (time.perf_counter() - t0) * 1000.0
        if dec.target is not None:
            self.prev_target = dec.target.copy()
        return dec

    def _select(self, snap: Snapshot) -> Decision:
        raise NotImplementedError


# ======================================================================================
# B0: исходная стратегия
# ======================================================================================
def template_pass_voltage(length: float) -> int:
    """bridge/router/actions/extra_functions.py: get_pass_voltage(length, is_upper=False)."""
    return int(round(min(max(-2.5 + math.sqrt(0.015 * length + 19.16) + 1, 2), 15)))


class B0Fixed(BaseSelector):
    name = "B0"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.fixed: Optional[np.ndarray] = None

    def reset(self):
        super().reset()
        self.fixed = None

    def _select(self, snap):
        cfg = self.cfg
        if self.fixed is None:
            self.fixed = snap.receiver.copy()
        target = self.fixed[None, :]
        ev = M.evaluate_targets(snap, target, cfg)  # только для журнала (Delta и др.)
        length = float(np.linalg.norm(self.fixed - snap.ball))
        volt = template_pass_voltage(length)
        kick = volt * cfg["kick_mm_per_volt"]
        v0 = M.ball_v0(kick, cfg)
        t_ball = float(M.ball_time_to(length, v0, cfg["ball_decel"]))
        t_ball = min(t_ball, cfg["max_pass_time"])
        margin = float(M.pass_margin(snap, snap.ball, target, np.array([kick]), np.array([t_ball]), cfg)[0])
        return Decision(
            algo=self.name,
            has_pass=length >= cfg["min_pass_len"] * 0.5,
            target=self.fixed.copy(),
            kick_speed=kick,
            voltage=volt,
            t_ball=t_ball,
            t_recv=float(ev["t_recv"][0]),
            margin=margin,
            intercept_score=float(ev["intercept"][0]),
            arrive_speed=float(M.ball_speed_at(length, v0, cfg["ball_decel"])),
            label="fixed",
            n_candidates=1,
            n_feasible=int(ev["feasible"][0]),
        )


# ======================================================================================
# A1: ZJUNlict 2019 — перебор (направление x скорость), SBIP, взвешенная сумма
# ======================================================================================
class A1ZJUNlict(BaseSelector):
    name = "A1"

    def _select(self, snap):
        cfg = self.cfg
        a = cfg["ball_decel"]
        L, W = cfg["field_half_length"], cfg["field_half_width"]
        n_dir = cfg["a1_directions"]
        volts, speeds = M.achievable_kick_speeds(cfg)
        ang = np.arange(n_dir) * 2 * math.pi / n_dir
        A, S = np.meshgrid(ang, speeds, indexing="ij")
        A, S = A.ravel(), S.ravel()
        V = np.repeat(volts[None, :], n_dir, axis=0).ravel()
        n = len(A)
        u = np.stack([np.cos(A), np.sin(A)], axis=1)
        v0 = M.ball_v0(S, cfg)
        # точки траектории равномерно по расстоянию (шаг ~80 мм) до остановки мяча
        step = 80.0
        d_stop = v0 * v0 / (2 * a)
        k_max = int(math.ceil(min(d_stop.max(), 2 * math.hypot(L, W)) / step)) + 1
        d = np.arange(k_max)[None, :] * step  # (1,K)
        d = np.minimum(d, d_stop[:, None])
        tau = M.ball_time_to(d, v0[:, None], a)  # (N,K)
        tau = np.where(tau > M.INF / 2, cfg["max_pass_time"] + 1, tau)
        pts = snap.ball[None, None, :] + u[:, None, :] * d[..., None]  # (N,K,2)
        in_field = (np.abs(pts[..., 0]) <= L) & (np.abs(pts[..., 1]) <= W)
        # мяч, вышедший за поле, дальше не рассматриваем
        alive = np.cumprod(in_field, axis=1).astype(bool) & (tau <= cfg["max_pass_time"])
        # время получателя до точки траектории (SBIP для своего робота)
        t_r = M.reach_time(np.linalg.norm(pts - snap.receiver, axis=-1), cfg["ally_vmax"], cfg["ally_amax"])
        spd = M.ball_speed_at(d, v0[:, None], a)
        legal = M.legal_target_mask(pts.reshape(-1, 2), cfg).reshape(d.shape)
        ally_ok = (
            alive
            & legal
            & (t_r + cfg["recv_prep_time"] <= tau)
            & (spd >= cfg["recv_speed_min"])
            & (spd <= cfg["recv_speed_max"])
            & (d >= cfg["min_pass_len"])
        )
        has_ally = ally_ok.any(axis=1)
        k_ally = np.argmax(ally_ok, axis=1)
        idx = np.arange(n)
        tau_ally = tau[idx, k_ally]
        # время первого перехвата соперником (на всей живой части траектории)
        if len(snap.opps):
            tj = M.opp_time_to_points(snap, pts, cfg).min(axis=-1)  # (N,K)
            opp_ok = alive & (tj <= tau)
            has_opp = opp_ok.any(axis=1)
            tau_opp = np.where(has_opp, tau[idx, np.argmax(opp_ok, axis=1)], cfg["max_pass_time"] + 1)
        else:
            tau_opp = np.full(n, cfg["max_pass_time"] + 1)
        margin_zju = tau_opp - tau_ally
        feasible = has_ally & (margin_zju > 0) & (S >= cfg["kick_speed_min"])
        n_feas = int(feasible.sum())
        if n_feas == 0:
            return Decision(algo=self.name, has_pass=False, n_candidates=n, n_feasible=0, label="none")
        targets = pts[idx, k_ally]
        fi = np.flatnonzero(feasible)
        tg = targets[fi]
        go = M.goal_open_fraction(tg, snap, cfg)
        gd = np.linalg.norm(tg - np.array([L, 0.0]), axis=1)
        ra = M.redirect_angle(snap.ball, tg, cfg)
        w = cfg["a1_weights"]
        f = {
            "margin": np.clip(margin_zju[fi] / cfg["a1_margin_norm"], 0, 1),
            "goal_open": go,
            "goal_dist": 1 - np.clip(gd / (2 * L), 0, 1),
            "redirect": 1 - ra / math.pi,
            "recv_time": 1 - np.clip(tau_ally[fi] / cfg["max_pass_time"], 0, 1),
        }
        score = sum(w[k] * f[k] for k in w)
        j = int(np.argmax(score))
        i = fi[j]
        tgt = targets[i]
        t_ball = float(tau_ally[i])
        margin = float(M.pass_margin(snap, snap.ball, tgt[None], np.array([S[i]]), np.array([t_ball]), cfg)[0])
        icpt = float(M.tigers_intercept_score(snap, snap.ball, tgt[None], np.array([S[i]]), np.array([t_ball]), cfg)[0])
        ev1 = {
            "redirect_angle": np.array([ra[j]]),
            "goal_chance": M.goal_chance(tgt[None], snap, cfg),
        }
        return Decision(
            algo=self.name,
            has_pass=True,
            target=tgt.copy(),
            kick_speed=float(S[i]),
            voltage=int(V[i]),
            t_ball=t_ball,
            t_recv=float(t_r[i, k_ally[i]]),
            margin=margin,
            intercept_score=icpt,
            arrive_speed=float(spd[i, k_ally[i]]),
            one_touch=one_touch_rule(ev1, 0, cfg),
            label="grid",
            score=float(score[j]),
            n_candidates=n,
            n_feasible=n_feas,
            info={"margin_zju": float(margin_zju[i])},
        )


# ======================================================================================
# A2: TIGERs 2025 — выборка в области достижимости, независимые оценки, 4 фазы
# ======================================================================================
class A2TIGERs(BaseSelector):
    name = "A2"

    def __init__(self, cfg):
        super().__init__(cfg)
        self.rng = np.random.default_rng(cfg["a2_seed"])
        self.keep: np.ndarray = np.zeros((0, 2))
        self.adapt = 1.0  # множитель скорости соперника при a2_adaptive
        self.results: list[bool] = []

    def reset(self):
        super().reset()
        self.keep = np.zeros((0, 2))
        self.rng = np.random.default_rng(self.cfg["a2_seed"])

    def on_pass_result(self, success: bool) -> None:
        if not self.cfg["a2_adaptive"]:
            return
        self.results = (self.results + [success])[-20:]
        rate = sum(self.results) / len(self.results)
        # ниже цели -> пессимистичнее (быстрее соперник), выше -> агрессивнее
        self.adapt = float(np.clip(self.adapt + 0.05 * (self.cfg["a2_target_success"] - rate), 0.7, 1.3))

    def _ratings(self, snap, ev):
        cfg = self.cfg
        L = cfg["field_half_length"]
        passability = (ev["kick_speed"] >= cfg["kick_speed_min"]) * np.clip(ev["arrive_speed"] / 2000.0, 0, 1)
        pressure = np.clip(
            0.5 * np.clip(0.5 + ev["advance"] / 3000.0, 0, 1) + 0.5 * (ev["targets"][:, 0] + L) / (2 * L), 0, 1
        )
        gk_ball = float(M.goal_chance(snap.ball[None], snap, cfg)[0])
        ang = np.degrees(ev["redirect_angle"])
        ang_f = np.clip((70.0 - ang) / 20.0, 0, 1)  # 1 при <50°, 0 при >70°
        redirect = np.clip((ev["goal_chance"] - gk_ball) / 0.5, 0, 1) * ang_f
        return {
            "passability": passability,
            "pressure": pressure,
            "intercept": ev["intercept"],
            "goal_kick": ev["goal_chance"],
            "redirect": redirect,
        }

    def _generate(self, snap, n):
        cfg = self.cfg
        # горизонт: длительность приближённой передачи текущему положению получателя
        ev0 = M.evaluate_targets(snap, snap.receiver[None], cfg)
        T = float(min(max(ev0["t_ball"][0], 0.5), cfg["max_pass_time"]))
        R = float(M.stop_reach_dist(T, cfg["ally_vmax"], cfg["ally_amax"]))
        R = max(R, 200.0)
        r = R * np.sqrt(self.rng.random(n))
        phi = self.rng.random(n) * 2 * math.pi
        return snap.receiver + np.stack([r * np.cos(phi), r * np.sin(phi)], axis=1)

    def _select(self, snap):
        cfg = self.cfg
        if cfg["a2_adaptive"] and self.adapt != 1.0:
            cfg = dict(cfg, opp_vmax=cfg["opp_vmax"] * self.adapt)
        pts = [self.keep] if len(self.keep) else []
        ev = None
        for _ in range(cfg["a2_max_rounds"]):
            pts.append(self._generate(snap, cfg["a2_samples"]))
            cand = np.concatenate(pts, axis=0)
            ev = M.evaluate_targets(snap, cand, cfg)
            if ev["feasible"].sum() >= cfg["a2_min_feasible"]:
                break
        n = len(ev["targets"])
        fi = np.flatnonzero(ev["feasible"])
        if len(fi) == 0:
            self.keep = np.zeros((0, 2))
            return Decision(algo=self.name, has_pass=False, n_candidates=n, n_feasible=0, label="none")
        sub = {k: v[fi] for k, v in ev.items()}
        rt = self._ratings(snap, sub)
        ph = cfg["a2_phases"]
        near = cfg["a2_near_best"]
        chosen, phase = None, "none"
        for name, main in (("redirect", "redirect"), ("goal_kick", "goal_kick"), ("pressure", "pressure")):
            thr = ph[name]
            mask = np.ones(len(fi), dtype=bool)
            for key, val in thr.items():
                mask &= rt[key] >= val
            if mask.any():
                best = rt[main][mask].max()
                mask2 = mask & (rt[main] >= best - near)
                cand_idx = np.flatnonzero(mask2)
                chosen = cand_idx[int(np.argmax(rt["intercept"][cand_idx]))]
                phase = name
                break
        if chosen is None:
            thr = ph["last_resort"]
            mask = (rt["intercept"] >= thr["intercept"]) & (
                (rt["redirect"] >= thr["any_of"]) | (rt["goal_kick"] >= thr["any_of"]) | (rt["pressure"] >= 0.5)
            )
            if mask.any():
                cand_idx = np.flatnonzero(mask)
                chosen = cand_idx[int(np.argmax(rt["intercept"][cand_idx]))]
                phase = "last_resort"
        # сохраняем лучшие кандидаты для следующего такта (TIGERs перебирает их повторно)
        order = np.argsort(-rt["intercept"])[: cfg["a2_keep_previous"]]
        self.keep = sub["targets"][order]
        if chosen is None:
            return Decision(algo=self.name, has_pass=False, n_candidates=n, n_feasible=len(fi), label="none")
        dec = M.decision_from(
            self.name,
            sub,
            chosen,
            one_touch=phase == "redirect",
            label=phase,
            score=float(rt["intercept"][chosen]),
            n_candidates=n,
            n_feasible=len(fi),
        )
        dec.info = {k: round(float(v[chosen]), 3) for k, v in rt.items()}
        return dec


# ======================================================================================
# A3: RobôCIn 2026 — сетка 24x18, 7 признаков, FTOPSIS-Class, гистерезис
# ======================================================================================
_TFN = {
    "VP": (0.0, 0.0, 0.25),
    "P": (0.0, 0.25, 0.5),
    "N": (0.25, 0.5, 0.75),
    "G": (0.5, 0.75, 1.0),
    "VG": (0.75, 1.0, 1.0),
}
_LABELS = ["VP", "P", "N", "G", "VG"]
CRITERIA = ["ATM", "EP", "GD", "GO", "IR", "PI", "RGK"]
CLASSES = ["optimal", "acceptable", "suboptimal"]


def a3_metrics(ev: dict, cfg) -> dict[str, np.ndarray]:
    r0, r1 = cfg["a3_ideal_range"]
    length = ev["length"]
    ir = np.where(
        length < r0,
        M.linear_score(length, 300.0, r0),
        np.where(length > r1, 1 - M.linear_score(length, r1, 4000.0), 1.0),
    )
    return {
        "ATM": M.linear_score(ev["slack"], 0.0, 1.0),
        "EP": M.linear_score(ev["opp_lead"], -0.2, 0.8),
        "GD": 1 - M.linear_score(ev["goal_dist"], cfg["shot_ideal_dist"], cfg["shot_max_dist"]),
        "GO": ev["goal_open"],
        "IR": ir,
        "PI": M.linear_score(ev["margin"], -0.1, 0.5),
        "RGK": 1 - M.linear_score(ev["redirect_angle"], 0.0, math.pi / 2),
    }


def ftopsis_class(metrics: dict[str, np.ndarray], cfg) -> tuple[np.ndarray, np.ndarray]:
    """
    FTOPSIS-Class: значения -> лингвистические метки (пороги) -> треугольные нечёткие числа;
    для каждого класса: положительный идеал = профиль класса, отрицательный = наиболее
    удалённые элементы других профилей; CC_k = D-/(D+ + D-); класс = argmax CC_k.
    Возвращает (индекс класса (N,), матрица CC (N,K)).
    """
    thr = np.asarray(cfg["a3_thresholds"])
    w = np.array([cfg["a3_weights"][c] for c in CRITERIA], dtype=float)
    w = w / w.sum()
    tfn = np.array([_TFN[lbl] for lbl in _LABELS])  # (5,3)
    vals = np.stack([metrics[c] for c in CRITERIA], axis=1)  # (N,C)
    lab = np.searchsorted(thr, vals, side="right")  # 0..4
    alt = tfn[lab] * w[None, :, None]  # (N,C,3)
    prof = np.array([[_TFN[cfg["a3_profiles"][k][c]] for c in CRITERIA] for k in CLASSES]) * w[None, :, None]  # (K,C,3)

    def vdist(x, y):
        return np.sqrt(np.mean((x - y) ** 2, axis=-1))

    n_k = len(CLASSES)
    cc = np.zeros((vals.shape[0], n_k))
    for k in range(n_k):
        pos = prof[k]  # (C,3)
        neg = np.empty_like(pos)
        for c in range(len(CRITERIA)):
            others = [prof[j, c] for j in range(n_k) if j != k]
            dists = [vdist(o, pos[c]) for o in others]
            neg[c] = others[int(np.argmax(dists))]
        d_pos = vdist(alt, pos[None]).sum(axis=1)
        d_neg = vdist(alt, neg[None]).sum(axis=1)
        cc[:, k] = d_neg / np.maximum(d_pos + d_neg, 1e-12)
    return np.argmax(cc, axis=1), cc


class A3RoboCIn(BaseSelector):
    name = "A3"

    def __init__(self, cfg):
        super().__init__(cfg)
        nx, ny = cfg["a3_grid"]
        L, W = cfg["field_half_length"], cfg["field_half_width"]
        xs = -L + (np.arange(nx) + 0.5) * 2 * L / nx
        ys = -W + (np.arange(ny) + 0.5) * 2 * W / ny
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        self.grid = np.stack([X.ravel(), Y.ravel()], axis=1)

    def _select(self, snap):
        cfg = self.cfg
        L = cfg["field_half_length"]
        cand = self.grid
        has_prev = self.prev_target is not None
        if has_prev:
            cand = np.concatenate([cand, self.prev_target[None]], axis=0)
        ev = M.evaluate_targets(snap, cand, cfg)
        feas = ev["feasible"] & (cand[:, 0] > -L + cfg["a3_own_zone_exclude"])
        n = len(cand)
        fi = np.flatnonzero(feas)
        if len(fi) == 0:
            return Decision(algo=self.name, has_pass=False, n_candidates=n, n_feasible=0, label="none")
        sub = {k: v[fi] for k, v in ev.items()}
        met = a3_metrics(sub, cfg)
        prev_j = int(np.flatnonzero(fi == n - 1)[0]) if has_prev and (n - 1) in fi else None

        if cfg["a3_mode"] == "product":
            score = np.prod(np.stack([met[c] for c in CRITERIA], axis=1), axis=1)
            j = int(np.argmax(score))
            if prev_j is not None and score[j] < score[prev_j] + cfg["a3_hysteresis"]:
                j = prev_j
            label = "product"
            execute = score[j] > 0
            sc = float(score[j])
        else:
            cls, cc = ftopsis_class(met, cfg)
            j, label = None, "none"
            for k, name in enumerate(CLASSES):
                members = np.flatnonzero(cls == k)
                if len(members):
                    j = int(members[np.argmax(cc[members, k])])
                    label = name
                    if prev_j is not None and cls[prev_j] == k and cc[j, k] < cc[prev_j, k] + cfg["a3_hysteresis"]:
                        j = prev_j
                    break
            # неоптимальная точка служит лишь позицией получателя, удар не выполняется
            execute = label in ("optimal", "acceptable")
            sc = float(cc[j, CLASSES.index(label)])
        dec = M.decision_from(self.name, sub, j, label=label, score=sc, n_candidates=n, n_feasible=len(fi))
        dec.has_pass = bool(execute)
        dec.one_touch = one_touch_rule(sub, j, cfg)
        dec.info = {c: round(float(met[c][j]), 3) for c in CRITERIA}
        return dec


SELECTORS = {"B0": B0Fixed, "A1": A1ZJUNlict, "A2": A2TIGERs, "A3": A3RoboCIn}


def make_selector(name: str, cfg: dict) -> BaseSelector:
    return SELECTORS[name](cfg)
