#!/usr/bin/env python3
"""Синтетический прогон для проверки analyze.py (исходы СЛУЧАЙНЫЕ, к алгоритмам отношения не имеют).
  python3 tests/test_analyze_synthetic.py /tmp/synthetic_run && python3 experiments/analyze.py /tmp/synthetic_run
"""
import json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_events import make_frames

out = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/synthetic_run")
rng = random.Random(1)
for algo, p_ok in (("B0", 0.4), ("A1", 0.7), ("A2", 0.75), ("A3", 0.6)):
    d = out / "trials" / algo; d.mkdir(parents=True, exist_ok=True)
    dec = (out / f"decisions_{algo}.jsonl").open("w")
    for sc in ("S1_open", "S2_lane_blocked"):
        for seed in range(1, 21):
            ok = rng.random() < p_ok
            margin = rng.gauss(0.25 if ok else -0.05, 0.15)
            opp = (1500, -1000) if ok else (-250, 0)
            meta, fr = make_frames((-800, -600), (300, 600), opp)
            tid = f"{algo}_{sc}_s{seed:03d}"
            meta.update(trial_id=tid, algo=algo, variant=algo, scenario=sc, seed=seed)
            with (d / f"{tid}.jsonl").open("w") as f:
                f.write(json.dumps({"meta": meta}) + "\n")
                for x in fr: f.write(json.dumps(x) + "\n")
            for k in range(20):
                dec.write(json.dumps({"ev": "tick", "trial": tid, "t": fr[k]["t"], "near_ball": True, "has_pass": True,
                                      "target": [300 + 400 * (k % 7 == 0), 600], "compute_ms": rng.uniform(1, 15)}) + "\n")
            dec.write(json.dumps({"ev": "kick_detected", "trial": tid, "t": fr[30]["t"],
                                  "decision": {"target": [300, 600], "t_ball": 0.5, "margin": round(margin, 3),
                                               "label": "x", "voltage": 7, "kick_speed": 2800}}) + "\n")
print(out)
