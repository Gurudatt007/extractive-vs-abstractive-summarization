"""Figures for the slides and report, from the results CSVs.

Usage (from the project root; re-run whenever the CSVs change):
    python src/plots.py

Writes to results/figures/:
    quality_by_system.png   ROUGE-1/2/Lsum and BERTScore per system (one panel per metric)
    summac_vs_rouge2.png    factual consistency (SummaC) vs ROUGE-2, for systems with both
    bilstm_k_sweep.png      validation ROUGE vs k for the BiLSTM, with summary length
"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = "results/figures"
ORDER = ["lead_k", "tfidf", "bilstm", "led", "oracle"]
LABEL = {"lead_k": "Lead-7", "tfidf": "TF-IDF", "bilstm": "BiLSTM", "led": "LED", "oracle": "Oracle"}

# Colour follows the system in every figure. The two models being compared get
# hues; the baselines are a recessive neutral; the oracle is an outline (upper bound).
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8a8a8a"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STYLE = {
    "lead_k": dict(color=GRAY),
    "tfidf": dict(color=GRAY),
    "bilstm": dict(color=BLUE),
    "led": dict(color=ORANGE),
    "oracle": dict(color="white", edgecolor=INK2, hatch="////", linewidth=1),
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 11,
    "text.color": INK,
    "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS,
    "axes.titlecolor": INK,
    "axes.titlesize": 12,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "hatch.color": "#b5b5b5",
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
})


def read_csv(path):
    if not os.path.exists(path):
        return {}
    with open(path, newline="") as f:
        return {r.get("system", r.get("k")): r for r in csv.DictReader(f)}


def quality_by_system(metrics):
    systems = [s for s in ORDER if s in metrics]
    panels = [("rouge1", "ROUGE-1"), ("rouge2", "ROUGE-2"), ("rougeLsum", "ROUGE-Lsum"),
              ("bertscore_f1", "BERTScore F1 (rescaled)")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, (col, title) in zip(axes, panels):
        vals = [float(metrics[s][col]) if metrics[s][col] else 0.0 for s in systems]
        bars = ax.bar(range(len(systems)), vals, width=0.72,
                      **{"color": [STYLE[s]["color"] for s in systems]})
        for b, s in zip(bars, systems):
            b.set_edgecolor(STYLE[s].get("edgecolor", "white"))
            b.set_linewidth(STYLE[s].get("linewidth", 2))   # 2px surface gap between bars
            if "hatch" in STYLE[s]:
                b.set_hatch(STYLE[s]["hatch"])
        for i, v in enumerate(vals):
            ax.text(i, v + max(vals) * 0.02, f"{v:.1f}", ha="center", va="bottom", fontsize=9.5, color=INK)
        ax.set_title(title, loc="left", pad=10)
        ax.set_xticks(range(len(systems)), [LABEL[s] for s in systems], rotation=0, fontsize=9.5)
        ax.set_ylim(0, max(vals) * 1.15)
        ax.tick_params(axis="x", length=0)
        ax.tick_params(axis="y", length=0, labelsize=9)
    fig.suptitle("Summary quality on the 500 shared PubMed test articles (F1 × 100)",
                 x=0.01, ha="left", fontsize=13, y=0.99)
    fig.text(0.01, -0.04, "Grey: baselines · Blue: extractive BiLSTM · Orange: abstractive LED · "
             "Hatched: greedy ROUGE oracle (extractive upper bound)", fontsize=9, color=INK2)
    fig.tight_layout(w_pad=2.5)
    path = os.path.join(OUT, "quality_by_system.png")
    fig.savefig(path)
    plt.close(fig)
    return path


LABEL_OFFSET = {"lead_k": (-4, 9)}   # above its point, clear of TF-IDF's label


def summac_vs_rouge2(metrics, summac):
    systems = [s for s in ORDER if s in metrics and s in summac]
    if len(systems) < 2:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for s in systems:
        x, y = float(metrics[s]["rouge2"]), float(summac[s]["summac_mean"])
        st = STYLE[s]
        ax.scatter(x, y, s=90, zorder=3, color=st["color"],
                   edgecolors=st.get("edgecolor", "white"), linewidths=2 if s != "oracle" else 1.5,
                   hatch=st.get("hatch"))
        ax.annotate(f"{LABEL[s]}\n{summac[s]['pct_flagged']}% flagged", (x, y), xytext=LABEL_OFFSET.get(s, (9, -4)),
                    textcoords="offset points", fontsize=9.5, color=INK,
                    va="bottom" if s == "lead_k" else "top")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_xlabel("ROUGE-2 F1 (500 test articles)")
    ax.set_ylabel("SummaC-ZS score (200 test articles)")
    ax.tick_params(length=0, labelsize=9)
    xs = [float(metrics[s]["rouge2"]) for s in systems]
    ax.set_xlim(min(xs) - 3, max(xs) + 7)
    ax.set_ylim(0.5, 1.0)
    missing = [LABEL[s] for s in ORDER if s in metrics and s not in summac]
    title = "Factual consistency vs. ROUGE-2"
    ax.set_title(title, loc="left", pad=12, fontsize=13)
    note = "Higher is better on both axes. Flagged = at least one summary sentence scores below 0."
    if missing:
        note += f"\nNot yet scored with SummaC: {', '.join(missing)}."
    fig.text(0.01, -0.06, note, fontsize=9, color=INK2, va="top")
    path = os.path.join(OUT, "summac_vs_rouge2.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def k_sweep(sweep, led_words=None):
    if not sweep:
        return None
    ks = sorted(int(k) for k in sweep)
    rows = [sweep[str(k)] for k in ks]
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    lines = [("rouge1", "ROUGE-1", BLUE), ("rougeLsum", "ROUGE-Lsum", "#00b894"), ("rouge2", "ROUGE-2", "#6a4ce2")]
    for col, name, color in lines:
        ys = [float(r[col]) for r in rows]
        ax.plot(ks, ys, color=color, linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", markeredgewidth=1.5, zorder=3)
        ax.text(ks[-1] + 0.15, ys[-1], name, color=INK, fontsize=9.5, va="center")
    best = max(rows, key=lambda r: float(r["mean"]))
    kb = int(best["k"])
    ax.axvline(kb, color=AXIS, linewidth=1, zorder=1)
    ax.text(kb + 0.08, 33, f"chosen k = {kb}\n(best mean ROUGE)", color=INK2, fontsize=9, va="center")
    ax.set_xticks(ks, [f"{k}\n{float(r['avg_words']):.0f} w" for k, r in zip(ks, rows)])
    ax.set_xlim(ks[0] - 0.4, ks[-1] + 1.6)
    ax.set_xlabel("k (sentences)  ·  average summary length in words")
    ax.set_ylabel("Validation F1 (500 articles)")
    ax.tick_params(length=0, labelsize=9)
    ax.set_title("BiLSTM: choosing k on validation", loc="left", pad=12, fontsize=13)
    if led_words:
        fig.text(0.01, -0.06, f"For reference, LED test summaries average {led_words:.0f} words "
                 "(closest: k = 5).", fontsize=9, color=INK2, va="top")
    path = os.path.join(OUT, "bilstm_k_sweep.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    os.makedirs(OUT, exist_ok=True)
    metrics = read_csv("results/metrics.csv")
    summac = read_csv("results/summac.csv")
    sweep = read_csv("results/bilstm_k_sweep.csv")
    led_words = float(metrics["led"]["avg_words"]) if "led" in metrics else None
    for path in [quality_by_system(metrics), summac_vs_rouge2(metrics, summac), k_sweep(sweep, led_words)]:
        if path:
            print(f"Wrote {path}")


if __name__ == "__main__":
    main()
