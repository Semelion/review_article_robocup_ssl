"""Загрузка сценариев и детерминированные случайные смещения (одинаковые для всех вариантов)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BALL_OFFSET = 90 + 21.5 + 8  # мм: центр мяча перед передающим (радиус робота grSim 90)


def load(path: str | Path = HERE / "scenarios.json") -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def instance(spec: dict, name: str, seed: int) -> dict:
    """
    Расстановка сценария name для seed в системе атаки.
    seed=0 — без смещений; иначе ГСЧ инициализируется (seed, имя) — повторяемо и одинаково для всех вариантов.
    """
    sc = spec["scenarios"][name]
    jm, jd = spec.get("jitter_mm", 0), spec.get("jitter_deg", 0)
    rng = np.random.default_rng([seed, sum(ord(c) for c in name)])

    def jit(p, amount):
        if seed == 0 or amount == 0:
            return [float(p[0]), float(p[1])]
        return [float(p[0] + rng.uniform(-amount, amount)), float(p[1] + rng.uniform(-amount, amount))]

    ally = {int(k): jit(v, jm) for k, v in sorted(sc["ally"].items())}
    opp = {int(k): jit(v, jm if int(k) != 0 else 0) for k, v in sorted(sc["opp"].items())}
    ally[0] = [float(v) for v in sc["ally"]["0"]]  # вратари без смещений
    pdir = sc["passer_dir"] + (rng.uniform(-jd, jd) if seed else 0.0)
    p = ally[1]
    th = math.radians(pdir)
    ball = [p[0] + BALL_OFFSET * math.cos(th), p[1] + BALL_OFFSET * math.sin(th)]
    return {"name": name, "seed": seed, "ally": ally, "opp": opp, "passer_dir": pdir, "ball": ball, "title": sc["title"]}


def to_world(pt, attack_sign: int):
    """Система атаки -> мировые координаты (поворот на 180°, если атакуем -x)."""
    return [attack_sign * pt[0], attack_sign * pt[1]]


def world_dir(deg: float, attack_sign: int) -> float:
    return deg if attack_sign == 1 else deg + 180.0
