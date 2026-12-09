#!/usr/bin/env python3
"""
Статический прогон алгоритмов выбора передачи БЕЗ симулятора.

Для каждой начальной расстановки сценария (и seed) вызывает B0, A1, A2, A3 и записывает:
выбранную точку, скорость удара, прогнозные t_b, t_r, Delta, метку (фаза/класс),
число допустимых кандидатов и время вычисления. Это проверка «что выбирает алгоритм
в одинаковой ситуации» и его вычислительной стоимости, НЕ результат игры:
исход передачи здесь не моделируется.

  python3 experiments/static_bench.py --seeds 0-9 --out runs/static
  python3 experiments/static_bench.py --plot       # картинки расстановок (нужен matplotlib)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
sys.path.insert(0, str(HERE))

import scenario_lib  # noqa: E402
from passlib import load_config, make_selector  # noqa: E402
from passlib.models import Snapshot  # noqa: E402

ALGOS = ["B0", "A1", "A2", "A3"]


def parse_seeds(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def snapshot_of(inst) -> Snapshot:
    return Snapshot.make(
        ball=inst["ball"],
        passer=inst["ally"][1],
        receiver=inst["ally"][2],
        opps=[inst["opp"][k] for k in sorted(inst["opp"])],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0-9")
    ap.add_argument("--scenarios", default="all")
    ap.add_argument("--config", default=None, help="pass_config.json (по умолчанию — значения DEFAULTS)")
    ap.add_argument("--repeat", type=int, default=5, help="повторов для оценки времени вычисления")
    ap.add_argument("--out", default=str(HERE.parent / "runs" / "static"))
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config or "")
    spec = scenario_lib.load()
    names = list(spec["scenarios"]) if args.scenarios == "all" else args.scenarios.split(",")
    seeds = parse_seeds(args.seeds)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for name in names:
        for seed in seeds:
            inst = scenario_lib.instance(spec, name, seed)
            snap = snapshot_of(inst)
            for algo in ALGOS:
                sel = make_selector(algo, cfg)
                times = []
                dec = None
                for _ in range(max(1, args.repeat)):
                    sel.reset()
                    dec = sel.select(snap)
                    times.append(dec.compute_ms)
                row = {"scenario": name, "seed": seed, **dec.to_log()}
                row["compute_ms"] = round(statistics.median(times), 2)
                row["target_x"], row["target_y"] = (row["target"] or [None, None])
                row.pop("target")
                rows.append(row)

    with open(out / "static_decisions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # сводка: доля расстановок с передачей, медианы Delta и времени, расхождение точек
    lines = ["# Статический прогон выбора передачи (без симулятора)", "",
             f"Сценариев: {len(names)}, seeds: {args.seeds}. Исход передачи НЕ моделируется.", "",
             "| Сценарий | Вариант | Передача, % | Медиана Delta, с | Медиана t_b, с | Метки | Время, мс (медиана / макс) |",
             "|---|---|---|---|---|---|---|"]
    for name in names:
        for algo in ALGOS:
            rs = [r for r in rows if r["scenario"] == name and r["algo"] == algo]
            passes = [r for r in rs if r["has_pass"]]
            margins = [r["margin"] for r in passes if r["margin"] is not None]
            tbs = [r["t_ball"] for r in passes]
            labels = {}
            for r in rs:
                labels[r["label"]] = labels.get(r["label"], 0) + 1
            ms = [r["compute_ms"] for r in rs]
            lines.append(
                f"| {name} | {algo} | {100 * len(passes) / len(rs):.0f} | "
                f"{statistics.median(margins):.2f} | {statistics.median(tbs):.2f} | "
                if margins else f"| {name} | {algo} | {100 * len(passes) / len(rs):.0f} | — | — | "
            )
            lines[-1] += f"{', '.join(f'{k}:{v}' for k, v in labels.items())} | {statistics.median(ms):.1f} / {max(ms):.1f} |"
    (out / "static_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    if args.plot:
        plot(names, spec, rows, out, cfg)


def plot(names, spec, rows, out, cfg):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib не установлен — картинки пропущены")
        return
    L, W = cfg["field_half_length"], cfg["field_half_width"]
    colors = {"B0": "#7f7f7f", "A1": "#d62728", "A2": "#1f77b4", "A3": "#2ca02c"}
    for name in names:
        inst = scenario_lib.instance(spec, name, 0)
        fig, ax = plt.subplots(figsize=(7.5, 5))
        ax.add_patch(plt.Rectangle((-L, -W), 2 * L, 2 * W, fill=False, color="k", lw=1))
        for sx in (-1, 1):
            ax.add_patch(plt.Rectangle((sx * L - (cfg["pen_depth"] if sx > 0 else 0), -cfg["pen_half_width"]),
                                       cfg["pen_depth"], 2 * cfg["pen_half_width"], fill=False, color="k", lw=0.6))
        for k, p in inst["ally"].items():
            ax.add_patch(plt.Circle(p, 90, color="#1f3c88"))
            ax.annotate(f"{k}", p, color="w", ha="center", va="center", fontsize=7)
        for k, p in inst["opp"].items():
            ax.add_patch(plt.Circle(p, 90, color="#e0b000"))
        ax.add_patch(plt.Circle(inst["ball"], 30, color="#ff7f0e"))
        for algo in ["B0", "A1", "A2", "A3"]:
            r = next(r for r in rows if r["scenario"] == name and r["seed"] == 0 and r["algo"] == algo)
            if r["target_x"] is None:
                continue
            style = "-" if r["has_pass"] else ":"
            ax.plot([inst["ball"][0], r["target_x"]], [inst["ball"][1], r["target_y"]], style, color=colors[algo],
                    lw=1.5, label=f"{algo} ({r['label']}, Δ={r['margin']})")
            ax.plot(r["target_x"], r["target_y"], "x", color=colors[algo], ms=9)
        ax.set_xlim(-L - 100, L + 100)
        ax.set_ylim(-W - 100, W + 100)
        ax.set_aspect("equal")
        ax.set_title(f"{name}: {inst['title']}", fontsize=9)
        ax.legend(fontsize=7, loc="lower left")
        fig.tight_layout()
        fig.savefig(out / f"{name}.png", dpi=130)
        plt.close(fig)
    print(f"картинки: {out}")


if __name__ == "__main__":
    main()
