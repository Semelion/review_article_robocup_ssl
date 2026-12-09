#!/usr/bin/env python3
"""
Калибровка общей модели мяча по grSim (стратегии должны быть ОСТАНОВЛЕНЫ, PAcmaCS и grSim запущены).

  python3 experiments/calibrate_ball.py --mode roll    # мячу задаётся скорость через replacement
  python3 experiments/calibrate_ball.py --mode kick    # удар роботом: команда grSim kickspeedx

roll: оценивает замедление качения ball_decel (мм/с^2) — наклон v(t).
kick: оценивает фактическую начальную скорость после удара роботом при заданной kickspeedx,
      т.е. slide_factor (и проверяет отображение «вольты» -> скорость PAcmaCS: setting*6/15 м/с).
Результат: runs/calibration/<время>.json и предложение для common/passlib/pass_config.json.
После правки pass_config.json выполните: python3 tools/build_strategies.py --sync
Для реальных роботов эту процедуру нужно повторить по записям настоящих ударов (см. МЕТОДИКА-RU.md).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from runner import ROOT, Sim

PARK = {"B": {str(i): [-1500 + 400 * i, 1350, 0] for i in range(6)},
        "Y": {str(i): [-1300 + 400 * i, -1350, 0] for i in range(6)}}


def record(sim: Sim, seconds: float) -> list[dict]:
    frames, t_end = [], time.time() + seconds
    while time.time() < t_end:
        frames += sim.poll()
        time.sleep(0.003)
    return frames


def fit(frames: list[dict], t0: float, x_lim: float = 2100.0) -> dict | None:
    pts = [(f["t"] - t0, f["b"][0], f["b"][1]) for f in frames if f.get("b") and f["t"] >= t0]
    if len(pts) < 10:
        return None
    t = np.array([p[0] for p in pts])
    xy = np.array([[p[1], p[2]] for p in pts])
    sp = np.zeros(len(t))
    for i in range(len(t)):
        a, b = max(0, i - 3), min(len(t) - 1, i + 3)
        if t[b] > t[a]:
            sp[i] = np.linalg.norm(xy[b] - xy[a]) / (t[b] - t[a])
    ok = (np.abs(xy[:, 0]) < x_lim) & (np.abs(xy[:, 1]) < 1400) & (sp > 200) & (t > 0.05)
    if ok.sum() < 8:
        return None
    k, c = np.polyfit(t[ok], sp[ok], 1)
    return {"decel": round(float(-k), 1), "v0": round(float(c), 1), "n": int(ok.sum()),
            "t_span": round(float(t[ok].max() - t[ok].min()), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["roll", "kick"], default="roll")
    ap.add_argument("--speeds", default="1000,1500,2000,2500,3000,4000")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--rcssl", default=str(Path.home() / "RoboCup-SSL"))
    ap.add_argument("--grsim", default="127.0.0.1:20011")
    ap.add_argument("--vision", default="tcp://127.0.0.1:4242")
    args = ap.parse_args()
    host, port = args.grsim.split(":")
    sim = Sim(Path(args.rcssl) / "PAcmaCS", (host, int(port)), args.vision)
    speeds = [float(s) for s in args.speeds.split(",")]
    results = []
    for v in speeds:
        for rep in range(args.repeats):
            y = -600 + 600 * (rep % 3)
            if args.mode == "roll":
                sim.place({"ball": [-2000, y], **PARK})
                record(sim, 0.5)
                t0 = time.time()
                sim.place_ball(-2000, y, v, 0.0)
            else:
                park = json.loads(json.dumps(PARK))
                park["B"]["1"] = [-2000, y, 0]
                sim.place({"ball": [-2000 + 90 + 21.5 + 2, y], **park})
                record(sim, 0.6)
                p = sim.Packet()
                p.commands.timestamp = time.time()
                p.commands.isteamyellow = False
                r = p.commands.robot_commands.add()
                r.id, r.kickspeedx, r.kickspeedz = 1, v / 1000, 0
                r.veltangent = r.velnormal = r.velangular = 0
                r.spinner = r.wheelsspeed = False
                t0 = time.time()
                for _ in range(5):
                    sim.send(p)
                    time.sleep(0.016)
            fr = record(sim, 2.5)
            f = fit(fr, t0)
            print(f"v={v:.0f} мм/с, повтор {rep + 1}: {f}")
            if f:
                results.append({"commanded": v, **f})
    if not results:
        raise SystemExit("нет данных: видит ли PAcmaCS мяч (tcp 4242)?")
    decel = float(np.median([r["decel"] for r in results]))
    ratio = float(np.median([r["v0"] / r["commanded"] for r in results]))
    suggestion = {"ball_decel": round(decel, 0)}
    if args.mode == "kick":
        suggestion["slide_factor"] = round(ratio, 3)
    out = ROOT / "runs" / "calibration"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.mode}_{datetime.now():%Y%m%d-%H%M%S}.json"
    path.write_text(json.dumps({"mode": args.mode, "results": results, "suggestion": suggestion,
                                "v0_over_commanded_median": round(ratio, 3)}, ensure_ascii=False, indent=2))
    print(f"\nзамедление (медиана): {decel:.0f} мм/с^2; v0/заданная: {ratio:.3f}")
    print(f"предложение для common/passlib/pass_config.json: {json.dumps(suggestion)}")
    print(f"сохранено: {path}")


if __name__ == "__main__":
    main()
