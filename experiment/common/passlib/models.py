"""
Общие модели движения мяча и роботов, общие признаки кандидатов передачи.

Все вычисления — в «системе атаки»: ворота соперника на +x, свои на -x.
Перевод из мировых координат делает tactics (умножение на знак атаки).

Обозначения соответствуют статье (раздел II):
  t_b  — время прихода мяча в точку приёма p_t;
  t_r  — время, за которое получатель достигает p_t;
  t_j  — время, за которое соперник j достигает точки;
  Delta (margin) — минимальный по траектории и соперникам запас min(t_j(x_b(tau)) - tau).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

INF = 1e9


# --------------------------------------------------------------------------------------
# Снимок состояния игры
# --------------------------------------------------------------------------------------
@dataclass
class Snapshot:
    """Состояние в системе атаки, мм и мм/с."""

    ball: np.ndarray  # (2,)
    ball_vel: np.ndarray  # (2,)
    passer: np.ndarray  # (2,)
    receiver: np.ndarray  # (2,)
    receiver_vel: np.ndarray  # (2,)
    opps: np.ndarray  # (M,2) все активные соперники, включая вратаря
    opps_vel: np.ndarray  # (M,2)
    t: float = 0.0
    extra: dict = field(default_factory=dict)

    @staticmethod
    def make(ball, passer, receiver, opps, ball_vel=(0, 0), receiver_vel=(0, 0), opps_vel=None, t=0.0) -> "Snapshot":
        opps_a = np.asarray(opps, dtype=float).reshape(-1, 2)
        if opps_vel is None:
            opps_v = np.zeros_like(opps_a)
        else:
            opps_v = np.asarray(opps_vel, dtype=float).reshape(-1, 2)
        return Snapshot(
            ball=np.asarray(ball, dtype=float),
            ball_vel=np.asarray(ball_vel, dtype=float),
            passer=np.asarray(passer, dtype=float),
            receiver=np.asarray(receiver, dtype=float),
            receiver_vel=np.asarray(receiver_vel, dtype=float),
            opps=opps_a,
            opps_vel=opps_v,
            t=t,
        )


@dataclass
class Decision:
    """Результат выбора передачи на одном такте."""

    algo: str
    has_pass: bool
    target: Optional[np.ndarray] = None  # p_t, система атаки
    kick_speed: float = 0.0  # мм/с (после квантования)
    voltage: int = 0
    t_ball: float = 0.0
    t_recv: float = 0.0
    margin: float = -INF  # Delta, с (общая модель, считается для ЛЮБОГО варианта — для анализа)
    intercept_score: float = 0.0  # оценка TIGERs [0,1] (общая модель)
    arrive_speed: float = 0.0
    one_touch: bool = False
    label: str = ""  # фаза (A2) / класс (A3) / "" — для журнала
    score: float = 0.0
    n_candidates: int = 0
    n_feasible: int = 0
    compute_ms: float = 0.0
    info: dict[str, Any] = field(default_factory=dict)

    def to_log(self) -> dict[str, Any]:
        return {
            "algo": self.algo,
            "has_pass": self.has_pass,
            "target": None if self.target is None else [round(float(self.target[0]), 1), round(float(self.target[1]), 1)],
            "kick_speed": round(self.kick_speed, 1),
            "voltage": int(self.voltage),
            "t_ball": round(self.t_ball, 3),
            "t_recv": round(self.t_recv, 3),
            "margin": round(float(self.margin), 3) if self.margin > -INF / 2 else None,
            "intercept_score": round(float(self.intercept_score), 3),
            "arrive_speed": round(self.arrive_speed, 1),
            "one_touch": self.one_touch,
            "label": self.label,
            "score": round(float(self.score), 4),
            "n_candidates": self.n_candidates,
            "n_feasible": self.n_feasible,
            "compute_ms": round(self.compute_ms, 2),
        }


# --------------------------------------------------------------------------------------
# Модели роботов: разгон с ограничением скорости (bang-bang, старт с нуля)
# --------------------------------------------------------------------------------------
def reach_time(d, vmax: float, amax: float):
    """Время прохождения расстояния d из покоя (без торможения в конце)."""
    d = np.maximum(np.asarray(d, dtype=float), 0.0)
    d_acc = vmax * vmax / (2 * amax)
    return np.where(d <= d_acc, np.sqrt(2 * d / amax), vmax / amax + (d - d_acc) / vmax)


def reach_dist(t, vmax: float, amax: float):
    """Расстояние, проходимое из покоя за время t (r_j(tau) в статье)."""
    t = np.maximum(np.asarray(t, dtype=float), 0.0)
    t_acc = vmax / amax
    return np.where(t <= t_acc, 0.5 * amax * t * t, 0.5 * vmax * t_acc + vmax * (t - t_acc))


def stop_reach_dist(t, vmax: float, amax: float):
    """Наибольшее расстояние с остановкой к моменту t (stopping moving robot, TIGERs)."""
    t = np.maximum(np.asarray(t, dtype=float), 0.0)
    return np.where(t <= 2 * vmax / amax, amax * t * t / 4, vmax * (t - vmax / amax))


# --------------------------------------------------------------------------------------
# Модель мяча
# --------------------------------------------------------------------------------------
def ball_v0(kick_speed, cfg):
    return np.asarray(kick_speed, dtype=float) * cfg["slide_factor"]


def ball_dist(t, v0, a):
    t = np.asarray(t, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    t_stop = v0 / a
    tt = np.minimum(t, t_stop)
    return v0 * tt - 0.5 * a * tt * tt


def ball_time_to(d, v0, a):
    """Время, за которое мяч проходит d; INF, если мяч остановится раньше."""
    d = np.asarray(d, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    disc = v0 * v0 - 2 * a * d
    ok = disc >= 0
    return np.where(ok, (v0 - np.sqrt(np.maximum(disc, 0))) / a, INF)


def ball_speed_at(d, v0, a):
    d = np.asarray(d, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    return np.sqrt(np.maximum(v0 * v0 - 2 * a * d, 0.0))


def quantize_kick(kick_speed, cfg):
    """Скорость удара -> «вольты» PAcmaCS -> фактическая скорость удара."""
    k = np.asarray(kick_speed, dtype=float)
    volt = np.clip(np.round(k / cfg["kick_mm_per_volt"]), cfg["kick_volt_min"], cfg["kick_volt_max"]).astype(int)
    return volt, volt * cfg["kick_mm_per_volt"]


def achievable_kick_speeds(cfg) -> tuple[np.ndarray, np.ndarray]:
    """Все различимые скорости удара в допустимом диапазоне (для перебора A1)."""
    volts = np.arange(cfg["kick_volt_min"], cfg["kick_volt_max"] + 1)
    speeds = volts * cfg["kick_mm_per_volt"]
    ok = (speeds >= cfg["kick_speed_min"]) & (speeds <= cfg["kick_speed_max"])
    return volts[ok], speeds[ok]


def plan_kick_for_targets(src: np.ndarray, targets: np.ndarray, t_recv: np.ndarray, cfg) -> dict[str, np.ndarray]:
    """
    Скорость удара для заданных точек (концепция передачи TIGERs, её же использует RobôCIn):
    желаемая скорость на приёме recv_speed_desired; если мяч придёт раньше,
    чем t_recv + delta, удар ослабляется до t_b = t_recv + delta; затем квантование.
    """
    a = cfg["ball_decel"]
    sf = cfg["slide_factor"]
    d = np.linalg.norm(targets - src, axis=1)
    t_min = t_recv + cfg["recv_prep_time"]
    v_des = np.sqrt(cfg["recv_speed_desired"] ** 2 + 2 * a * d)  # начальная скорость качения
    t_des = ball_time_to(d, v_des, a)
    # ослабление под минимальную длительность: d = v0*T - a*T^2/2
    v_slow = (d + 0.5 * a * t_min * t_min) / np.maximum(t_min, 1e-6)
    v_slow_valid = v_slow / a >= t_min  # мяч ещё катится в момент T
    v0 = np.where(t_des >= t_min, v_des, np.where(v_slow_valid, v_slow, np.sqrt(cfg["recv_speed_min"] ** 2 + 2 * a * d)))
    kick = np.clip(v0 / sf, cfg["kick_speed_min"], cfg["kick_speed_max"])
    # квантование: из двух соседних уровней берём допустимый, предпочитая более быстрый
    step = cfg["kick_mm_per_volt"]
    lo = np.clip(np.floor(kick / step), cfg["kick_volt_min"], cfg["kick_volt_max"])
    hi = np.clip(np.ceil(kick / step), cfg["kick_volt_min"], cfg["kick_volt_max"])
    res = {}
    best = None
    for volts in (hi, lo):
        k = volts * step
        v0q = k * sf
        tb = ball_time_to(d, v0q, a)
        va = ball_speed_at(d, v0q, a)
        ok = (tb >= t_min) & (va >= cfg["recv_speed_min"]) & (va <= cfg["recv_speed_max"]) & (k >= cfg["kick_speed_min"])
        cand = {"voltage": volts.astype(int), "kick_speed": k, "t_ball": tb, "arrive_speed": va, "ok": ok}
        if best is None:
            best = cand
        else:
            take = ~best["ok"] & cand["ok"]
            for key in best:
                best[key] = np.where(take, cand[key], best[key])
    res.update(best)
    res["dist"] = d
    return res


# --------------------------------------------------------------------------------------
# Соперники: время достижения точек, запас Delta, оценка перехвата TIGERs
# --------------------------------------------------------------------------------------
def _opp_start(snap: Snapshot, cfg) -> np.ndarray:
    if cfg["opp_use_velocity"] and len(snap.opps):
        return snap.opps + snap.opps_vel * cfg["opp_reaction"]
    return snap.opps


def opp_time_to_points(snap: Snapshot, pts: np.ndarray, cfg) -> np.ndarray:
    """t_j(x) для всех соперников: shape pts.shape[:-1] + (M,)."""
    if len(snap.opps) == 0:
        return np.full(pts.shape[:-1] + (0,), INF)
    start = _opp_start(snap, cfg)
    rho = cfg["robot_r"] + cfg["ball_r"]
    dist = np.linalg.norm(pts[..., None, :] - start, axis=-1) - rho
    return cfg["opp_reaction"] + reach_time(dist, cfg["opp_vmax"], cfg["opp_amax"])


def trajectory_samples(src: np.ndarray, targets: np.ndarray, kick_speed: np.ndarray, t_ball: np.ndarray, cfg):
    """
    Точки траектории мяча от src до каждой цели (K точек, равномерно по расстоянию)
    и моменты прохождения: (N,K,2), (N,K). Аргумент t_ball оставлен для совместимости.
    """
    k = cfg["traj_samples"]
    frac = np.linspace(0.0, 1.0, k)
    u = targets - src
    length = np.linalg.norm(u, axis=1, keepdims=True)
    u = u / np.maximum(length, 1e-9)
    d = length * frac[None, :]
    v0 = ball_v0(kick_speed, cfg)
    tau = np.minimum(ball_time_to(d, v0[:, None], cfg["ball_decel"]), cfg["max_pass_time"])
    pts = src[None, None, :] + u[:, None, :] * d[..., None]
    return pts, tau


def pass_margin(snap: Snapshot, src, targets, kick_speed, t_ball, cfg) -> np.ndarray:
    """Delta(pi) = min_j min_tau (t_j(x_b(tau)) - tau). INF, если соперников нет."""
    if len(snap.opps) == 0:
        return np.full(len(targets), INF)
    pts, tau = trajectory_samples(src, targets, kick_speed, t_ball, cfg)
    tj = opp_time_to_points(snap, pts, cfg)  # (N,K,M)
    return np.min(tj - tau[..., None], axis=(1, 2))


def tigers_intercept_score(snap: Snapshot, src, targets, kick_speed, t_ball, cfg) -> np.ndarray:
    """
    Оценка перехвата TIGERs 2025 (разд. 3.1, ур. 5-9): для каждого соперника два круга —
    медленный (slow) и быстрый (fast); s = (|P_center - P_t| - r_slow) / (r_fast - r_slow),
    обрезка [0,1], минимум по времени и соперникам. 1 — перехват невозможен.
    """
    if len(snap.opps) == 0:
        return np.ones(len(targets))
    pts, tau = trajectory_samples(src, targets, kick_speed, t_ball, cfg)
    start = _opp_start(snap, cfg)
    rho = cfg["robot_r"] + cfg["ball_r"]
    t_eff = np.maximum(tau - cfg["opp_reaction"], 0.0)[..., None]  # (N,K,1)
    r_slow = rho + stop_reach_dist(t_eff, cfg["opp_slow_vmax"], cfg["opp_slow_amax"])
    r_fast = rho + reach_dist(tau[..., None], cfg["opp_vmax"], cfg["opp_amax"])
    d = np.linalg.norm(pts[..., None, :] - start, axis=-1)  # (N,K,M)
    s = (d - r_slow) / np.maximum(r_fast - r_slow, 1.0)
    return np.clip(np.min(s, axis=(1, 2)), 0.0, 1.0)


# --------------------------------------------------------------------------------------
# Геометрия поля и ворот
# --------------------------------------------------------------------------------------
def legal_target_mask(targets: np.ndarray, cfg) -> np.ndarray:
    L, W = cfg["field_half_length"], cfg["field_half_width"]
    m = cfg["field_margin"]
    in_field = (np.abs(targets[:, 0]) <= L - m) & (np.abs(targets[:, 1]) <= W - m)
    pd, pw, pm = cfg["pen_depth"], cfg["pen_half_width"], cfg["pen_margin"]
    in_enemy_pen = (targets[:, 0] >= L - pd - pm) & (np.abs(targets[:, 1]) <= pw + pm)
    in_own_pen = (targets[:, 0] <= -L + pd + pm) & (np.abs(targets[:, 1]) <= pw + pm)
    return in_field & ~in_enemy_pen & ~in_own_pen


def goal_open_fraction(points: np.ndarray, snap: Snapshot, cfg) -> np.ndarray:
    """Доля ширины ворот соперника, видимая из точек (отрезки до ворот не перекрыты соперниками)."""
    L = cfg["field_half_length"]
    gy = np.linspace(-cfg["goal_half_width"], cfg["goal_half_width"], cfg["goal_samples"])
    goal_pts = np.stack([np.full_like(gy, L), gy], axis=1)  # (G,2)
    if len(snap.opps) == 0:
        return np.ones(len(points))
    p = points[:, None, None, :]  # (N,1,1,2)
    g = goal_pts[None, :, None, :]  # (1,G,1,2)
    o = snap.opps[None, None, :, :]  # (1,1,M,2)
    seg = g - p
    seg_len2 = np.maximum(np.sum(seg * seg, axis=-1), 1e-9)
    t = np.clip(np.sum((o - p) * seg, axis=-1) / seg_len2, 0.0, 1.0)
    closest = p + seg * t[..., None]
    dist = np.linalg.norm(o - closest, axis=-1)  # (N,G,M)
    blocked = np.any(dist < cfg["robot_r"] + cfg["ball_r"], axis=-1)  # (N,G)
    return 1.0 - blocked.mean(axis=1)


def best_goal_point(point: np.ndarray, snap: Snapshot, cfg) -> tuple[np.ndarray, float]:
    """Середина самого широкого открытого участка ворот из точки; и доля открытости."""
    L = cfg["field_half_length"]
    gy = np.linspace(-cfg["goal_half_width"] * 0.85, cfg["goal_half_width"] * 0.85, cfg["goal_samples"])
    pts = np.stack([np.full_like(gy, L), gy], axis=1)
    if len(snap.opps):
        seg = pts - point
        seg_len2 = np.maximum(np.sum(seg * seg, axis=-1), 1e-9)[:, None]
        t = np.clip(np.sum((snap.opps[None, :, :] - point) * seg[:, None, :], axis=-1) / seg_len2, 0, 1)
        closest = point + seg[:, None, :] * t[..., None]
        dist = np.linalg.norm(snap.opps[None] - closest, axis=-1)
        open_ = ~np.any(dist < cfg["robot_r"] + cfg["ball_r"], axis=1)
    else:
        open_ = np.ones(len(gy), dtype=bool)
    if not open_.any():
        return np.array([L, 0.0]), 0.0
    best_len, best_mid, run_start = 0, 0, None
    for i, ok in enumerate(list(open_) + [False]):
        if ok and run_start is None:
            run_start = i
        if not ok and run_start is not None:
            if i - run_start > best_len:
                best_len, best_mid = i - run_start, (run_start + i - 1) / 2
            run_start = None
    y = float(np.interp(best_mid, np.arange(len(gy)), gy))
    return np.array([L, y]), float(open_.mean())


def goal_chance(points: np.ndarray, snap: Snapshot, cfg) -> np.ndarray:
    """Эвристическая оценка удара из точки: открытость ворот * множитель расстояния. Не вероятность."""
    L = cfg["field_half_length"]
    d = np.linalg.norm(points - np.array([L, 0.0]), axis=1)
    near, far = cfg["shot_ideal_dist"], cfg["shot_max_dist"]
    dist_f = np.clip((far - d) / (far - near), 0.0, 1.0)
    return goal_open_fraction(points, snap, cfg) * dist_f


def redirect_angle(src: np.ndarray, targets: np.ndarray, cfg) -> np.ndarray:
    """Угол между направлением прихода мяча и направлением на центр ворот, рад."""
    L = cfg["field_half_length"]
    u_in = targets - src
    u_in /= np.maximum(np.linalg.norm(u_in, axis=1, keepdims=True), 1e-9)
    u_out = np.array([L, 0.0]) - targets
    u_out /= np.maximum(np.linalg.norm(u_out, axis=1, keepdims=True), 1e-9)
    return np.arccos(np.clip(np.sum(u_in * u_out, axis=1), -1.0, 1.0))


def linear_score(x, x0, x1):
    """0 при x<=x0, 1 при x>=x1 (или наоборот при x0>x1), линейно между."""
    return np.clip((np.asarray(x, dtype=float) - x0) / (x1 - x0), 0.0, 1.0)


# --------------------------------------------------------------------------------------
# Общий набор признаков для кандидатов-точек (A2, A3, B0, журнал)
# --------------------------------------------------------------------------------------
def evaluate_targets(snap: Snapshot, targets: np.ndarray, cfg) -> dict[str, np.ndarray]:
    """Скорость удара, времена, запас, признаки и маска допустимости для точек приёма."""
    src = snap.ball
    t_recv = reach_time(np.linalg.norm(targets - snap.receiver, axis=1), cfg["ally_vmax"], cfg["ally_amax"])
    plan = plan_kick_for_targets(src, targets, t_recv, cfg)
    t_ball = np.where(plan["t_ball"] < INF / 2, plan["t_ball"], cfg["max_pass_time"])
    margin = pass_margin(snap, src, targets, plan["kick_speed"], t_ball, cfg)
    icpt = tigers_intercept_score(snap, src, targets, plan["kick_speed"], t_ball, cfg)
    legal = legal_target_mask(targets, cfg)
    length = plan["dist"]
    feasible = (
        legal
        & plan["ok"]
        & (length >= cfg["min_pass_len"])
        & (t_ball <= cfg["max_pass_time"])
        & (t_recv + cfg["recv_prep_time"] <= t_ball + 1e-6)
    )
    opp_at_target = opp_time_to_points(snap, targets, cfg)
    opp_first = opp_at_target.min(axis=1) if opp_at_target.shape[1] else np.full(len(targets), INF)
    return {
        "targets": targets,
        "t_recv": t_recv,
        "t_ball": t_ball,
        "kick_speed": plan["kick_speed"],
        "voltage": plan["voltage"],
        "arrive_speed": plan["arrive_speed"],
        "length": length,
        "margin": margin,
        "intercept": icpt,
        "slack": t_ball - t_recv - cfg["recv_prep_time"],
        "opp_lead": opp_first - t_ball,  # >0: соперник приходит в точку позже мяча
        "goal_open": goal_open_fraction(targets, snap, cfg),
        "goal_chance": goal_chance(targets, snap, cfg),
        "goal_dist": np.linalg.norm(targets - np.array([cfg["field_half_length"], 0.0]), axis=1),
        "redirect_angle": redirect_angle(src, targets, cfg),
        "advance": targets[:, 0] - src[0],
        "feasible": feasible,
    }


def decision_from(algo: str, ev: dict, i: int, **kw) -> Decision:
    return Decision(
        algo=algo,
        has_pass=True,
        target=ev["targets"][i].copy(),
        kick_speed=float(ev["kick_speed"][i]),
        voltage=int(ev["voltage"][i]),
        t_ball=float(ev["t_ball"][i]),
        t_recv=float(ev["t_recv"][i]),
        margin=float(ev["margin"][i]),
        intercept_score=float(ev["intercept"][i]),
        arrive_speed=float(ev["arrive_speed"][i]),
        **kw,
    )
