"""
Общие параметры моделей и признаков для всех вариантов выбора передачи.

Единицы: мм, с, мм/с, мм/с^2. Значения по умолчанию — ориентиры для grSim, Division C.
Параметры с пометкой CAL надо уточнить калибровкой (experiments/calibrate_ball.py).
Переопределение: JSON-файл, путь в переменной окружения PASS_CONFIG
(по умолчанию bridge/passlib/pass_config.json, если он существует).
Все варианты (B0, A1, A2, A3) читают ОДИН И ТОТ ЖЕ файл: модели движения общие,
различаются только генерация кандидатов и правило выбора.
"""

from __future__ import annotations

import json
import os
from copy import deepcopy
from typing import Any

DEFAULTS: dict[str, Any] = {
    # --- поле (Division C, 4500x3000) ---
    "field_half_length": 2250.0,
    "field_half_width": 1500.0,
    "goal_half_width": 400.0,  # GOAL_DY=800 в bridge/const.py
    "pen_depth": 500.0,  # GOAL_PEN_DX
    "pen_half_width": 675.0,  # GOAL_PEN_DY / 2
    "robot_r": 90.0,  # радиус робота grSim (в const.py ROBOT_R=100 — запас маршрутизатора)
    "ball_r": 21.5,
    # --- свои роботы (bridge/const.py: MAX_SPEED=1000, MAX_ACCELERATION=4000) ---
    "ally_vmax": 1000.0,
    "ally_amax": 2000.0,  # эффективное ускорение ниже командного (регулятор, разворот)
    "recv_prep_time": 0.3,  # delta: запас на разворот/остановку (ZJUNlict: ~0.3 с)
    # --- модель соперника ---
    "opp_vmax": 1500.0,
    "opp_amax": 3000.0,
    "opp_reaction": 0.15,  # задержка реакции, с
    "opp_use_velocity": True,  # сдвигать стартовую точку на v*reaction
    # медленная модель для оценки TIGERs (slow moving robot)
    "opp_slow_vmax": 500.0,
    "opp_slow_amax": 1000.0,
    # --- модель мяча (CAL) ---
    # После удара: скорость v0 = kick_speed * slide_factor (мгновенное проскальзывание, ZJUNlict 5/7),
    # затем равнозамедленное качение с замедлением ball_decel.
    "ball_decel": 600.0,  # CAL
    "slide_factor": 1.0,  # CAL; 5/7 для реального мяча по ZJUNlict
    # --- удар (PAcmaCS control_decoder/simulator.py: kick_speed = setting * 6/15 м/с) ---
    "kick_mm_per_volt": 400.0,  # CAL для реальных роботов
    "kick_volt_min": 2,
    "kick_volt_max": 15,
    "kick_speed_min": 1000.0,  # TIGERs: удар медленнее 1 м/с неисполним
    "kick_speed_max": 5000.0,
    # --- приём ---
    "recv_speed_desired": 3000.0,  # TIGERs: желаемая скорость мяча на приёме ~3 м/с
    "recv_speed_max": 3500.0,
    "recv_speed_min": 400.0,  # мяч не должен остановиться до точки
    # --- общие ограничения кандидатов ---
    "field_margin": 200.0,
    "pen_margin": 150.0,
    "min_pass_len": 500.0,
    "traj_samples": 30,  # точек на траектории мяча
    "max_pass_time": 3.0,
    # --- удар по воротам / оценка ворот ---
    "goal_samples": 21,
    "shot_ideal_dist": 1500.0,
    "shot_max_dist": 3500.0,
    # ===== вариант A1 (ZJUNlict 2019) =====
    "a1_directions": 128,
    "a1_weights": {  # авторы весов не публикуют — заданы нами, одинаковы во всех опытах
        "margin": 0.35,
        "goal_open": 0.20,
        "goal_dist": 0.20,
        "redirect": 0.10,
        "recv_time": 0.15,
    },
    "a1_margin_norm": 1.0,  # с; запас нормируется делением и обрезается до [0,1]
    # ===== вариант A2 (TIGERs 2025) =====
    "a2_samples": 64,
    "a2_min_feasible": 16,
    "a2_max_rounds": 3,
    "a2_keep_previous": 8,
    "a2_seed": 12345,
    "a2_near_best": 0.1,  # второй фильтр фазы: оставить кандидатов в пределах 0.1 от лучшего
    "a2_phases": {
        "redirect": {"redirect": 0.3, "passability": 0.5, "intercept": 0.3},
        "goal_kick": {"goal_kick": 0.3, "passability": 0.5, "intercept": 0.5},
        "pressure": {"pressure": 0.55, "passability": 0.5, "intercept": 0.7},
        "last_resort": {"intercept": 0.3, "any_of": 0.1},
    },
    "a2_adaptive": False,  # подстройка модели соперника к 70 % успешных передач (выкл.: ломает независимость опытов)
    "a2_target_success": 0.7,
    # ===== вариант A3 (RobôCIn 2026) =====
    "a3_grid": [24, 18],
    "a3_own_zone_exclude": 1000.0,  # не принимать ближе 1 м к своей лицевой линии
    "a3_mode": "ftopsis",  # "ftopsis" | "product" (прежняя версия RobôCIn)
    "a3_hysteresis": 0.05,
    "a3_ideal_range": [1000.0, 2500.0],
    # веса RobôCIn не опубликованы; приоритет безопасности (PI, EP) выбран по статическому прогону
    "a3_weights": {"ATM": 0.15, "EP": 0.20, "GD": 0.10, "GO": 0.10, "IR": 0.05, "PI": 0.30, "RGK": 0.10},
    # профили классов в лингвистических метках (VP,P,N,G,VG); заданы нами
    "a3_profiles": {
        "optimal": {"ATM": "G", "EP": "G", "GD": "VG", "GO": "G", "IR": "G", "PI": "G", "RGK": "N"},
        "acceptable": {"ATM": "N", "EP": "N", "GD": "N", "GO": "N", "IR": "N", "PI": "N", "RGK": "P"},
        "suboptimal": {"ATM": "P", "EP": "P", "GD": "P", "GO": "P", "IR": "P", "PI": "P", "RGK": "VP"},
    },
    "a3_thresholds": [0.2, 0.4, 0.6, 0.8],  # границы перевода [0,1] -> VP/P/N/G/VG
    # ===== тактическая оболочка (одинакова для всех вариантов) =====
    "hold_timeout": 4.0,  # сколько передающий ждёт допустимой передачи
    "shot_volt": 10,  # сила удара по воротам в симуляторе (VOLTAGE_SHOOT=6 Div C даёт лишь 2.4 м/с)
    "redirect_max_angle_deg": 50.0,
    "match_shot_threshold": 0.45,  # оценка шанса удара, при которой в матче бьём вместо паса
}


def _merge(base: dict, extra: dict) -> dict:
    out = deepcopy(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | None = None) -> dict[str, Any]:
    """Загрузить параметры: DEFAULTS + JSON (если есть)."""
    if path is None:
        path = os.getenv("PASS_CONFIG") or os.path.join(os.path.dirname(__file__), "pass_config.json")
    cfg = deepcopy(DEFAULTS)
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            cfg = _merge(cfg, json.load(f))
    return cfg
