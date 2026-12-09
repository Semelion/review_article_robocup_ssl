#!/usr/bin/env python3
"""
Рисунки и таблица для статьи по результатам analyze.py.

  python3 experiments/make_figures.py runs/main --out ../../02_Статья_обзор_SSL/review_article_robocup_ssl/figures

Создаёт:
  res_success.png      — доля точных передач по сценариям с 95% ДИ (Уилсон);
  res_outcomes.png     — структура исходов по вариантам (все сценарии);
  res_margin.png       — доля точных передач по интервалам прогнозного запаса Delta;
  res_traj_<S>.png     — траектории мяча по кадрам зрения в сценарии S для каждого варианта;
  res_table.tex        — итоговая таблица (LaTeX, для \\input).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ORDER = ["B0", "A1", "A2", "A3"]
COLORS = {"B0": "#8c8c8c", "A1": "#c0392b", "A2": "#2471a3", "A3": "#229954"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.6})
SHORT = {"S1_open": "S1", "S2_lane_blocked": "S2", "S3_receiver_marked": "S3", "S4_pressed_passer": "S4",
         "S5_wing_buildup": "S5", "S6_final_third": "S6", "S7_central_screen": "S7", "S8_long_switch": "S8"}


def read_csv(p: Path) -> list[dict]:
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def fig_success(by_s, out):
    scen = sorted({r["scenario"] for r in by_s})
    algos = [a for a in ORDER if any(r["algo"] == a for r in by_s)]
    fig, ax = plt.subplots(figsize=(7.0, 2.3))
    w = 0.8 / len(algos)
    for j, a in enumerate(algos):
        xs, ys, lo, hi = [], [], [], []
        for i, s in enumerate(scen):
            r = next((r for r in by_s if r["scenario"] == s and r["algo"] == a), None)
            if r is None or num(r["success_rate"]) is None:
                continue
            y = num(r["success_rate"])
            xs.append(i + (j - (len(algos) - 1) / 2) * w)
            ys.append(100 * y)
            lo.append(100 * (y - num(r["ci95_lo"])))
            hi.append(100 * (num(r["ci95_hi"]) - y))
        ax.bar(xs, ys, w * 0.92, yerr=[lo, hi], capsize=1.5, error_kw={"lw": 0.6}, color=COLORS[a], label=a)
    ax.set_xticks(range(len(scen)))
    ax.set_xticklabels([SHORT.get(s, s) for s in scen])
    ax.set_ylabel("Точные передачи, %")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", lw=0.3, alpha=0.5)
    ax.legend(ncol=len(algos), fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "res_success.png", dpi=300)
    plt.close(fig)


def fig_outcomes(per_trial, out):
    cats = [("received", "точная", "#27ae60"), ("intercepted", "перехват", "#c0392b"),
            ("stopped", "остановка", "#f5b041"), ("out", "аут", "#7f8c8d"), ("ally_other", "свой вратарь", "#5dade2"),
            ("no_pass", "нет передачи", "#d5d8dc")]
    algos = [a for a in ORDER if any(r["algo"] == a for r in per_trial)]
    fig, ax = plt.subplots(figsize=(3.4, 1.45))
    for i, a in enumerate(algos):
        rs = [r for r in per_trial if r["algo"] == a]
        left = 0.0
        for key, label, col in cats:
            if key == "stopped":
                k = sum(1 for r in rs if r["outcome"].startswith("stopped"))
            elif key == "no_pass":
                k = sum(1 for r in rs if r["outcome"] in ("no_pass", "unresolved", "no_data"))
            else:
                k = sum(1 for r in rs if r["outcome"] == key or (key == "out" and r["outcome"] in ("goal_direct", "own_goal")))
            v = 100 * k / len(rs)
            ax.barh(i, v, left=left, color=col, height=0.62, label=label if i == 0 else None)
            if v >= 8:
                ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=6)
            left += v
    ax.set_yticks(range(len(algos)))
    ax.set_yticklabels(algos)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Доля розыгрышей, %")
    ax.legend(ncol=3, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.42), frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(out / "res_outcomes.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def fig_margin(mb, out):
    labels = ["<−0,2", "−0,2…0", "0…0,2", "0,2…0,5", ">0,5"]
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    for a in ORDER + ["ALL"]:
        rs = [r for r in mb if r["algo"] == a]
        if not rs:
            continue
        ys = [100 * num(r["rate"]) if num(r["rate"]) is not None and int(r["n"]) >= 3 else float("nan") for r in rs]
        ax.plot(range(len(labels)), ys, "o-" if a != "ALL" else "s--", ms=3 if a != "ALL" else 3.5,
                lw=0.9 if a != "ALL" else 1.4, color=COLORS.get(a, "k"), label="все" if a == "ALL" else a)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_xlabel("Прогнозный запас Δ на момент удара, с")
    ax.set_ylabel("Точные, %")
    ax.set_ylim(0, 105)
    ax.grid(lw=0.3, alpha=0.5)
    ax.legend(fontsize=6, ncol=5, loc="upper left", frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "res_margin.png", dpi=300)
    plt.close(fig)


def fig_traj(run_dirs, per_trial, scenario, out):
    """Траектории мяча от удара до первого касания (по кадрам зрения), цвет — исход."""
    L, W = 2250, 1500
    algos = [a for a in ORDER if any(r["algo"] == a for r in per_trial)]
    fig, axs = plt.subplots(1, len(algos), figsize=(7.0, 1.55))
    oc_col = {"received": "#1e8449", "intercepted": "#c0392b"}
    for ax, a in zip(axs, algos):
        ax.add_patch(plt.Rectangle((-L, -W), 2 * L, 2 * W, fc="#eef5ee", ec="k", lw=0.5))
        for sx in (-1, 1):
            ax.add_patch(plt.Rectangle((L - 500 if sx > 0 else -L, -675), 500, 1350, fill=False, ec="k", lw=0.3))
        ax.plot([0, 0], [-W, W], "k-", lw=0.3)
        rows = [r for r in per_trial if r["algo"] == a and r["scenario"] == scenario]
        n_ok = 0
        layout = None
        for r in rows:
            f = None
            for rd in run_dirs:
                cand = Path(rd) / "trials" / a / f"{r['trial']}.jsonl"
                if cand.exists():
                    f = cand
            if f is None or num(r.get("t_kick")) is None:
                continue
            lines = f.read_text(encoding="utf-8").splitlines()
            meta = json.loads(lines[0])["meta"]
            layout = layout or meta.get("layout")
            sg = meta["attack_sign"]
            t0 = meta["t_start"]
            tk = num(r["t_kick"])
            te = num(r.get("t_touch")) or tk + 3
            pts = []
            for ln in lines[1:]:
                fr = json.loads(ln)
                t = fr["t"] - t0
                if tk - 0.05 <= t <= te + 0.02 and fr.get("b"):
                    pts.append((fr["b"][0] * sg, fr["b"][1] * sg))
            if len(pts) < 2:
                continue
            xs, ys = zip(*pts)
            col = oc_col.get(r["outcome"], "#b9770e")
            ax.plot(xs, ys, "-", color=col, lw=0.6, alpha=0.8)
            ax.plot(xs[-1], ys[-1], "o", color=col, ms=1.6)
            n_ok += r["outcome"] == "received"
        if layout:
            for q in layout["ally"].values():
                ax.add_patch(plt.Circle(q, 90, fc="none", ec="#1f4e9c", lw=0.6))
            for q in layout["opp"].values():
                ax.add_patch(plt.Circle(q, 90, fc="none", ec="#d4ac0d", lw=0.6))
        ax.set_title(f"{a}: точных {n_ok} из {len(rows)}", fontsize=7, pad=2)
        ax.set_xlim(-L - 60, L + 60)
        ax.set_ylim(-W - 60, W + 60)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.tight_layout(pad=0.2)
    fig.savefig(out / f"res_traj_{SHORT.get(scenario, scenario)}.png", dpi=300)
    plt.close(fig)


def table_tex(overall, out):
    def pct(x):
        v = num(x)
        return "--" if v is None else f"{100 * v:.0f}"

    def val(x, nd=0):
        v = num(x)
        return "--" if v is None else (f"{v:.{nd}f}".replace(".", ","))

    lines = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
             r"Вариант & Перед., \% & Точн., \% [95\% ДИ] & Перехв., \% & Прогр., \% & Удар, \% & Ошибка, мм & Время, мс \\",
             r"\midrule"]
    for o in overall:
        lines.append(f"{o['algo']} & {pct(o['pass_rate'])} & {pct(o['success_rate'])} [{pct(o['ci95_lo'])}--{pct(o['ci95_hi'])}] & "
                     f"{pct(o['intercepted'])} & {pct(o['progressive'])} & {pct(o['shot_after'])} & "
                     f"{val(o['recv_error_med_mm'])} & {val(o['compute_ms_mean'], 1)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "res_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--analysis", default=None, help="папка analyze.py (по умолчанию <первый прогон>/analysis)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--traj", default="S2_lane_blocked,S7_central_screen")
    a = ap.parse_args()
    an = Path(a.analysis) if a.analysis else Path(a.runs[0]) / "analysis"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    per_trial = read_csv(an / "per_trial.csv")
    fig_success(read_csv(an / "summary_by_scenario.csv"), out)
    fig_outcomes(per_trial, out)
    fig_margin(read_csv(an / "margin_bins.csv"), out)
    for s in a.traj.split(","):
        fig_traj(a.runs, per_trial, s, out)
    table_tex(read_csv(an / "summary_overall.csv"), out)
    print("готово:", out)


if __name__ == "__main__":
    main()
