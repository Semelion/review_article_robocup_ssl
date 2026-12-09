#!/usr/bin/env python3
"""
Проверка детектора событий на синтетических кадрах (без симулятора).
  python3 tests/test_events.py
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
import events  # noqa: E402

FPS = 60.0
DECEL = 600.0


def make_frames(passer, receiver, opp, kick_at=0.5, kick_speed=3000.0, aim=None, sign=1, duration=4.0,
                receiver_follow=True, opp_path=None, no_kick=False):
    """Мяч у передающего, удар в момент kick_at к aim; равнозамедленное качение; мировые координаты."""
    aim = aim or receiver
    frames = []
    bx, by = passer[0] + 115, passer[1]
    dx, dy = aim[0] - bx, aim[1] - by
    n = math.hypot(dx, dy)
    ux, uy = dx / n, dy / n
    stopped_by = None
    t0 = 1000.0
    for i in range(int(duration * FPS)):
        t = i / FPS
        if no_kick or t < kick_at:
            ball = [bx, by]
        else:
            tau = t - kick_at
            t_stop = kick_speed / DECEL
            tt = min(tau, t_stop)
            d = kick_speed * tt - 0.5 * DECEL * tt * tt
            ball = [bx + ux * d, by + uy * d]
            if stopped_by is not None:
                ball = stopped_by
        o = opp_path(t) if opp_path else opp
        # мяч останавливается у первого робота, которого коснулся
        if stopped_by is None and not no_kick and t > kick_at + 0.1:
            for p in (receiver, o):
                if math.dist(p, ball) <= events.CONTACT_R - 5:
                    stopped_by = ball
        frames.append({
            "t": t0 + t,
            "b": [ball[0] * sign, ball[1] * sign],
            "B": {"0": [-2050 * sign, 0, 0], "1": [passer[0] * sign, passer[1] * sign, 0],
                  "2": [receiver[0] * sign, receiver[1] * sign, 0]},
            "Y": {"0": [2050 * sign, 0, 0], "1": [o[0] * sign, o[1] * sign, 0]},
        })
    meta = {"ally": "B", "attack_sign": sign, "t_start": t0, "roles": {"gk": 0, "passer": 1, "receiver": 2},
            "field": {"half_length": 2250, "half_width": 1500, "goal_half_width": 400}, "trial_id": "x"}
    return meta, frames


def check(name, res, **expect):
    bad = {k: (res.get(k), v) for k, v in expect.items() if res.get(k) != v}
    print(f"{'OK ' if not bad else 'ERR'} {name}: outcome={res.get('outcome')} toucher={res.get('toucher')} "
          f"t_kick={res.get('t_kick')} flight={res.get('flight_time')} adv={res.get('advance')}" + (f"  !! {bad}" if bad else ""))
    return not bad


def main():
    ok = True
    m, f = make_frames((-800, -600), (300, 600), (1500, -1000))
    r = events.analyze_trial(m, f, [{"ev": "kick_detected", "decision": {"target": [300, 600], "t_ball": 0.6, "label": "x",
                                                                         "margin": 0.3, "voltage": 7}}])
    ok &= check("приём", r, outcome="received", success=1, toucher="A2")
    ok &= r["recv_error_mm"] < 200

    m, f = make_frames((-800, -600), (300, 600), (-250, 0))
    ok &= check("перехват на линии", events.analyze_trial(m, f), outcome="intercepted", success=0, toucher="O1")

    m, f = make_frames((-800, -600), (300, 600), (1500, -1000), aim=(300, 1700))
    ok &= check("аут", events.analyze_trial(m, f), outcome="out")

    m, f = make_frames((-800, -600), (300, 600), (1500, -1000), no_kick=True)
    ok &= check("нет передачи", events.analyze_trial(m, f), outcome="no_pass", attempt=0)

    m, f = make_frames((-800, -600), (300, 600), (1500, -1000), kick_speed=1000.0, aim=(1500, -500))
    ok &= check("мяч остановился", events.analyze_trial(m, f), outcome="stopped_none")

    m, f = make_frames((-800, -600), (300, 600), (-250, 0), sign=-1)
    ok &= check("перехват, атака на -x", events.analyze_trial(m, f), outcome="intercepted")
    m, f = make_frames((-800, -600), (300, 600), (1500, -1000), sign=-1)
    r = events.analyze_trial(m, f)
    ok &= check("приём, атака на -x", r, outcome="received")
    ok &= r["advance"] > 0
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ" if ok else "ЕСТЬ ОШИБКИ")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
