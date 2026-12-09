#!/usr/bin/env python3
"""
Анализ сценарных опытов: показатели по каждому розыгрышу и сводки с доверительными интервалами.

  python3 experiments/analyze.py runs/20261203-101500            # одна или несколько папок
  python3 experiments/analyze.py runs/A runs/B --out results/cmp  # объединить прогоны

Выход (в <run>/analysis или --out):
  per_trial.csv            — все показатели каждого розыгрыша (events.py)
  summary_by_scenario.csv  — вариант x сценарий
  summary_overall.csv      — вариант (все сценарии)
  pairwise.csv             — сравнение долей точных передач: точный критерий Фишера + поправка Холма
  margin_bins.csv          — доля точных передач по интервалам прогнозного запаса Delta
  report.md                — сводный отчёт; *.png — графики (если есть matplotlib)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import events  # noqa: E402

ORDER = ["B0", "A1", "A2", "A3"]
MARGIN_BINS = [(-math.inf, -0.2), (-0.2, 0.0), (0.0, 0.2), (0.2, 0.5), (0.5, math.inf)]


# ----------------------------------------------------------------- статистика
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def fisher_exact(a: int, b: int, c: int, d: int) -> float:
    """Двусторонний точный критерий Фишера для таблицы [[a,b],[c,d]]."""
    r1, r2, c1, n = a + b, c + d, a + c, a + b + c + d
    if n == 0:
        return 1.0

    def p_of(x):
        return math.comb(r1, x) * math.comb(r2, c1 - x) / math.comb(n, c1)

    p_obs = p_of(a)
    lo, hi = max(0, c1 - r2), min(r1, c1)
    return min(1.0, sum(p_of(x) for x in range(lo, hi + 1) if p_of(x) <= p_obs * (1 + 1e-9)))


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[i]))
        adj[i] = run
    return adj


def auc(pos: list[float], neg: list[float]) -> float | None:
    """Вероятность, что у успешной передачи прогнозный запас больше, чем у неуспешной (Манн–Уитни)."""
    if not pos or not neg:
        return None
    s = 0.0
    for p in pos:
        for q in neg:
            s += 1.0 if p > q else 0.5 if p == q else 0.0
    return s / (len(pos) * len(neg))


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 3) if xs else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


# ----------------------------------------------------------------- загрузка
def load_run(run_dir: Path) -> list[dict]:
    decisions: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for f in run_dir.glob("decisions_*.jsonl"):
        var = f.stem.split("_", 1)[1]
        for line in f.open(encoding="utf-8"):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("trial") is not None:
                decisions[var][d["trial"]].append(d)
    rows = []
    for tf in sorted((run_dir / "trials").rglob("*.jsonl")):
        lines = tf.read_text(encoding="utf-8").splitlines()
        if not lines:
            continue
        meta = json.loads(lines[0])["meta"]
        frames = [json.loads(x) for x in lines[1:]]
        decs = decisions[meta["algo"]].get(meta["trial_id"], [])
        r = events.analyze_trial(meta, frames, decs)
        r["run"] = run_dir.name
        r["opp_mode"] = meta.get("opp_mode")
        r["placement_error_mm"] = meta.get("placement_error_mm")
        rows.append(r)
    return rows


# ----------------------------------------------------------------- сводки
def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    att = [r for r in rows if r.get("attempt")]
    k = sum(r.get("success", 0) for r in att)
    lo, hi = wilson(k, len(att))
    rec = [r for r in att if r.get("outcome") == "received"]

    def share(pred, base):
        return round(sum(1 for r in base if pred(r)) / len(base), 3) if base else None

    return {
        "trials": n,
        "attempts": len(att),
        "pass_rate": round(len(att) / n, 3) if n else None,
        "received": k,
        "success_rate": round(k / len(att), 3) if att else None,
        "ci95_lo": round(lo, 3) if att else None,
        "ci95_hi": round(hi, 3) if att else None,
        "success_per_trial": round(k / n, 3) if n else None,
        "intercepted": share(lambda r: r["outcome"] in ("intercepted", "stopped_opp"), att),
        "out": share(lambda r: r["outcome"] == "out", att),
        "stopped": share(lambda r: r["outcome"].startswith("stopped"), att),
        "controlled": share(lambda r: r.get("controlled") == 1, rec),
        "progressive": share(lambda r: r.get("progressive") == 1, att),
        "shot_after": share(lambda r: r.get("shot_after") == 1, rec),
        "goal_after": share(lambda r: r.get("goal_after") == 1, rec),
        "advance_med_mm": med([r.get("advance") for r in rec]),
        "recv_error_med_mm": med([r.get("recv_error_mm") for r in rec]),
        "time_error_med_s": med([abs(r["time_error_s"]) for r in rec if r.get("time_error_s") is not None]),
        "dir_error_med_deg": med([abs(r["dir_error_deg"]) for r in att if r.get("dir_error_deg") is not None]),
        "hold_time_med_s": med([r.get("hold_time") for r in att]),
        "switch_rate_med": med([r.get("switch_rate") for r in rows]),
        "compute_ms_mean": mean([r.get("compute_ms_mean") for r in rows]),
        "compute_ms_p95": med([r.get("compute_ms_p95") for r in rows]),
        "plan_margin_med": med([r.get("plan_margin") for r in att]),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def fmt(x, pct=False):
    if x is None:
        return "—"
    return f"{100 * x:.0f}" if pct else f"{x}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rows: list[dict] = []
    for r in args.runs:
        rows += load_run(Path(r))
    if not rows:
        raise SystemExit("нет розыгрышей")
    out = Path(args.out) if args.out else Path(args.runs[0]) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "per_trial.csv", rows)

    algos = [a for a in ORDER if any(r["algo"] == a for r in rows)]
    scen = sorted({r["scenario"] for r in rows})
    by_s, overall = [], []
    for s in scen:
        for a in algos:
            rs = [r for r in rows if r["algo"] == a and r["scenario"] == s]
            if rs:
                by_s.append({"scenario": s, "algo": a, **summarize(rs)})
    for a in algos:
        overall.append({"algo": a, **summarize([r for r in rows if r["algo"] == a])})
    write_csv(out / "summary_by_scenario.csv", by_s)
    write_csv(out / "summary_overall.csv", overall)

    # попарные сравнения доли точных передач (среди попыток)
    pair_rows = []
    for s in scen + ["ALL"]:
        tests = []
        for a, b in combinations(algos, 2):
            ra = [r for r in rows if r["algo"] == a and (s == "ALL" or r["scenario"] == s) and r.get("attempt")]
            rb = [r for r in rows if r["algo"] == b and (s == "ALL" or r["scenario"] == s) and r.get("attempt")]
            ka, kb = sum(r["success"] for r in ra), sum(r["success"] for r in rb)
            p = fisher_exact(ka, len(ra) - ka, kb, len(rb) - kb)
            tests.append({"scenario": s, "a": a, "b": b, "succ_a": f"{ka}/{len(ra)}", "succ_b": f"{kb}/{len(rb)}",
                          "p_fisher": round(p, 4)})
        for t, padj in zip(tests, holm([t["p_fisher"] for t in tests])):
            t["p_holm"] = round(padj, 4)
            t["significant_0.05"] = int(padj < 0.05)
        pair_rows += tests
    write_csv(out / "pairwise.csv", pair_rows)

    # прогнозный запас Delta против исхода
    mb = []
    disc = {}
    for a in algos + ["ALL"]:
        att = [r for r in rows if (a == "ALL" or r["algo"] == a) and r.get("attempt") and r.get("plan_margin") is not None]
        for lo, hi in MARGIN_BINS:
            rs = [r for r in att if lo <= r["plan_margin"] < hi]
            k = sum(r["success"] for r in rs)
            ci = wilson(k, len(rs))
            mb.append({"algo": a, "margin_from": lo, "margin_to": hi, "n": len(rs), "received": k,
                       "rate": round(k / len(rs), 3) if rs else None,
                       "ci95_lo": round(ci[0], 3) if rs else None, "ci95_hi": round(ci[1], 3) if rs else None})
        disc[a] = auc([r["plan_margin"] for r in att if r["success"]], [r["plan_margin"] for r in att if not r["success"]])
    write_csv(out / "margin_bins.csv", mb)

    # ----------------------------------------------------------------- отчёт
    L = ["# Результаты сценарных опытов с передачей", "",
         f"Прогоны: {', '.join(Path(r).name for r in args.runs)}. Розыгрышей: {len(rows)}. "
         "Исход определён по кадрам системы зрения (experiments/events.py), не по самооценке алгоритма.", "",
         "## Итог по вариантам (все сценарии)", "",
         "| Вариант | Розыгрыши | Передачи, % | Точные, % [95% ДИ] | Перехват, % | Аут, % | Под контроль, % | "
         "Прогрессивные, % | Удар после, % | Ошибка точки, мм | Решение, мс (ср./p95) | Смены точки, 1/с |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for o in overall:
        L.append(f"| {o['algo']} | {o['trials']} | {fmt(o['pass_rate'], 1)} | {fmt(o['success_rate'], 1)} "
                 f"[{fmt(o['ci95_lo'], 1)}–{fmt(o['ci95_hi'], 1)}] | {fmt(o['intercepted'], 1)} | {fmt(o['out'], 1)} | "
                 f"{fmt(o['controlled'], 1)} | {fmt(o['progressive'], 1)} | {fmt(o['shot_after'], 1)} | "
                 f"{fmt(o['recv_error_med_mm'])} | {fmt(o['compute_ms_mean'])}/{fmt(o['compute_ms_p95'])} | "
                 f"{fmt(o['switch_rate_med'])} |")
    L += ["", "## Доля точных передач по сценариям, % (попыток)", "",
          "| Сценарий | " + " | ".join(algos) + " |", "|---|" + "---|" * len(algos)]
    for s in scen:
        cells = []
        for a in algos:
            x = next((r for r in by_s if r["scenario"] == s and r["algo"] == a), None)
            cells.append("—" if x is None or x["success_rate"] is None else
                         f"{100 * x['success_rate']:.0f} ({x['received']}/{x['attempts']}; передач {100 * x['pass_rate']:.0f}%)")
        L.append(f"| {s} | " + " | ".join(cells) + " |")
    L += ["", "## Значимые различия (Фишер, поправка Холма внутри сценария, p<0,05)", ""]
    sig = [t for t in pair_rows if t["significant_0.05"]]
    L += [f"- {t['scenario']}: {t['a']} {t['succ_a']} vs {t['b']} {t['succ_b']}, p_Holm={t['p_holm']}" for t in sig] or \
         ["- нет (при таком числе розыгрышей различия не подтверждены)"]
    L += ["", "## Различает ли прогнозный запас Delta успешные и неуспешные передачи", "",
          "AUC = вероятность, что у точной передачи Delta больше, чем у неточной (0,5 — не различает). "
          "Delta — эвристическая оценка, не откалиброванная вероятность.", ""]
    L += [f"- {a}: AUC = {fmt(None if v is None else round(v, 3))}" for a, v in disc.items()]
    L += ["", "Подробные таблицы: summary_by_scenario.csv, pairwise.csv, margin_bins.csv, per_trial.csv."]
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    plots(out, by_s, mb, algos, scen)


def plots(out: Path, by_s, mb, algos, scen) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    colors = {"B0": "#7f7f7f", "A1": "#d62728", "A2": "#1f77b4", "A3": "#2ca02c"}
    fig, ax = plt.subplots(figsize=(max(7, 1.3 * len(scen)), 4))
    w = 0.8 / max(1, len(algos))
    for j, a in enumerate(algos):
        xs, ys, el, eh = [], [], [], []
        for i, s in enumerate(scen):
            x = next((r for r in by_s if r["scenario"] == s and r["algo"] == a), None)
            if x and x["success_rate"] is not None:
                xs.append(i + (j - (len(algos) - 1) / 2) * w)
                ys.append(x["success_rate"])
                el.append(x["success_rate"] - x["ci95_lo"])
                eh.append(x["ci95_hi"] - x["success_rate"])
        ax.bar(xs, ys, w, yerr=[el, eh], capsize=2, color=colors.get(a), label=a)
    ax.set_xticks(range(len(scen)))
    ax.set_xticklabels([s.split("_", 1)[0] for s in scen])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Доля точных передач (95% ДИ)")
    ax.legend(ncol=len(algos), fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "success_by_scenario.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.6))
    labels = ["<-0.2", "-0.2..0", "0..0.2", "0.2..0.5", ">0.5"]
    for a in algos + ["ALL"]:
        rs = [r for r in mb if r["algo"] == a]
        ys = [r["rate"] if r["rate"] is not None else float("nan") for r in rs]
        ax.plot(range(len(labels)), ys, "o-", color=colors.get(a, "k"), label=a, lw=2 if a == "ALL" else 1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_xlabel("Прогнозный запас Delta, с")
    ax.set_ylabel("Доля точных передач")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "success_vs_margin.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
