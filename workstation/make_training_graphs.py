"""Training-stat graphs for the AgriEYE 360 models (cotton bolls + leaves).

Reads each run's Ultralytics results.csv and writes one PNG per model, plus an overview, to
agrieye_output/training_graphs/.  Run:  python make_training_graphs.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "agrieye_output" / "training_graphs"
MODELS = ROOT / "disease_autolabel" / "models"

# (file stem, title, results.csv, loss pairs [(label, train col, val col)], metric cols [(label, col)])
RUNS = [
    ("1_bolls_y11", "Cotton bolls - YOLO11n detector y11 (in use)",
     ROOT / "agrieye_output" / "boll_detector" / "data_native" / "runs" / "y11" / "results.csv",
     [("box", "train/box_loss", "val/box_loss"), ("class", "train/cls_loss", "val/cls_loss")],
     [("precision", "metrics/precision(B)"), ("recall", "metrics/recall(B)"),
      ("mAP50", "metrics/mAP50(B)"), ("mAP50-95", "metrics/mAP50-95(B)")]),
    ("2_leaves_leaf_seg", "Leaves - leaf_seg outline model (in use)",
     MODELS / "leaf_seg" / "results.csv",
     [("box", "train/box_loss", "val/box_loss"), ("outline", "train/seg_loss", "val/seg_loss")],
     [("precision", "metrics/precision(M)"), ("recall", "metrics/recall(M)"),
      ("mAP50", "metrics/mAP50(M)"), ("mAP50-95", "metrics/mAP50-95(M)")]),
    ("3_leaves_disease_v2", "Leaf disease - classifier v2 (in use, 2 classes)",
     MODELS / "disease_cls" / "results.csv",
     [("loss", "train/loss", "val/loss")],
     [("accuracy", "metrics/accuracy_top1")]),
    ("4_leaves_disease_field3", "Leaf disease - field3 (new, 3 classes, not in use)",
     MODELS / "disease_cls_field3" / "results.csv",
     [("loss", "train/loss", "val/loss")],
     [("accuracy", "metrics/accuracy_top1")]),
]

COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]   # Okabe-Ito: colour-blind safe

# Boll retrains of 14 Dec 2026 (RTX 5060): own graph each + one comparison of all boll runs, epoch by epoch
NATIVE = ROOT / "agrieye_output" / "boll_detector" / "data_native" / "runs"
BOLL_LOSS = [("box", "train/box_loss", "val/box_loss"), ("class", "train/cls_loss", "val/cls_loss")]
BOLL_MET = [("precision", "metrics/precision(B)"), ("recall", "metrics/recall(B)"),
            ("mAP50", "metrics/mAP50(B)"), ("mAP50-95", "metrics/mAP50-95(B)")]
BOLL_RUNS = [
    ("y11", "y11 (in use) - YOLO11n, 80 ep, batch 4, CPU, labels before 13 Dec cleaning"),
    ("y11_clean30", "y11_clean30 - YOLO11n, 30 ep, batch 8, GPU, cleaned labels"),
    ("y11_clean80", "y11_clean80 - YOLO11n, 80 ep, batch 8, GPU, cleaned labels"),
    ("y26m_clean80", "y26m_clean80 - YOLO26m, 80 ep, batch 8, GPU, cleaned labels"),
    ("y11_oldlabels80", "y11_oldlabels80 - YOLO11n, 80 ep, batch 4, GPU, labels before cleaning (validated on old valid labels)"),
]
BOLL_COLORS = ["#222222", "#0072B2", "#E69F00", "#009E73", "#CC79A7"]   # y11 dark; others Okabe-Ito
INK, MUTED, GRID = "#222222", "#666666", "#e6e6e6"


def read(path):
    with open(path, newline="") as f:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    return rows


def col(rows, name):
    return [float(r[name]) for r in rows]


def style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel("epoch", color=MUTED); ax.set_ylabel(ylabel, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED)


def best_epoch(rows, metrics):
    key = metrics[-1][1] if len(metrics) > 1 else metrics[0][1]   # Ultralytics picks best by mAP50-95 / top1
    vals = col(rows, key)
    i = max(range(len(vals)), key=vals.__getitem__)
    return i, key


def metric_panel(ax, rows, metrics, title):
    ep = col(rows, "epoch")
    for (lab, c), colr in zip(metrics, COLORS):
        y = col(rows, c)
        ax.plot(ep, y, color=colr, linewidth=2, label=lab)
        if len(metrics) == 1:                                   # several lines: the legend names them
            ax.annotate(f"{y[-1]:.0%}", (ep[-1], y[-1]), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK)
    ax.axhline(0.9, color=MUTED, linewidth=1, linestyle=":")
    ax.text(ep[0], 0.905, "90% goal", fontsize=8, color=MUTED, va="bottom")
    i, key = best_epoch(rows, metrics)
    ax.axvline(ep[i], color="#999999", linewidth=1, linestyle="--")
    ax.text(ep[i], 0.97, f"best epoch {int(ep[i])} ", fontsize=8, color=MUTED, ha="right", va="top")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_ylim(0, 1.0); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    style(ax, title, "validation score")
    if len(metrics) > 1:
        ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1.0))


def one(stem, title, path, losses, metrics):
    rows = read(path)
    ep = col(rows, "epoch")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
    for (lab, tr, va), colr in zip(losses, COLORS):
        a1.plot(ep, col(rows, tr), color=colr, linewidth=2, label=f"{lab} - train")
        a1.plot(ep, col(rows, va), color=colr, linewidth=2, linestyle="--", label=f"{lab} - validation")
    style(a1, "Loss (lower is better)", "loss")
    a1.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    a1.legend(frameon=False, fontsize=9)
    metric_panel(a2, rows, metrics, "Validation scores")
    i, key = best_epoch(rows, metrics)
    best = ", ".join(f"{lab} {float(rows[i][c]):.1%}" for lab, c in metrics)
    fig.suptitle(f"{title}\n{len(rows)} epochs   |   best epoch {int(ep[i])}: {best}",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / f"{stem}.png", dpi=150); plt.close(fig)
    return stem, title, rows, i, metrics


def boll_compare():
    """One graph per boll run (5_bolls_<name>.png) + all boll runs on one page (5_bolls_compare.png)."""
    runs, lines = [], []
    for name, title in BOLL_RUNS:
        p = NATIVE / name / "results.csv"
        if not p.exists():
            continue
        _, _, rows, i, _ = one(f"5_bolls_{name}", f"Cotton bolls - {title}", p, BOLL_LOSS, BOLL_MET)
        runs.append((name, rows))
        lines.append(f"bolls {name}: best epoch {int(float(rows[i]['epoch']))} - " +
                     ", ".join(f"{lab} {float(rows[i][c]):.1%}" for lab, c in BOLL_MET))
    panels = [("mAP50 (validation)", "metrics/mAP50(B)", True), ("Recall - share of bolls found (validation)", "metrics/recall(B)", True),
              ("Precision - share of boxes right (validation)", "metrics/precision(B)", True), ("Box loss (validation, lower is better)", "val/box_loss", False)]
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))
    for ax, (title, c, pct) in zip(axes.flat, panels):
        for (name, rows), colr in zip(runs, BOLL_COLORS):
            ep, y = col(rows, "epoch"), col(rows, c)
            ax.plot(ep, y, color=colr, linewidth=2.4 if name == "y11" else 1.6, label=name)
        style(ax, title, "score" if pct else "loss")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        if pct:
            ax.set_ylim(0, 1.0); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes.flat[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle("Cotton boll detectors - validation scores per epoch, all runs\n"
                 "Each run is checked on its own valid tiles during training (y11 and y11_oldlabels80: labels before "
                 "the 13 Dec cleaning; others: cleaned),\nso the curves compare training behaviour, not final quality "
                 "- see data_native\\near_bolls_chart.png for that.", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "5_bolls_compare.png", dpi=150); plt.close(fig)
    return lines


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    done = [one(*r) for r in RUNS]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    lines = []
    for ax, (stem, title, rows, i, metrics) in zip(axes.flat, done):
        metric_panel(ax, rows, metrics, title)
        lines.append(f"{title}: best epoch {int(float(rows[i]['epoch']))} - " +
                     ", ".join(f"{lab} {float(rows[i][c]):.1%}" for lab, c in metrics))
    fig.suptitle("AgriEYE 360 - training stats (validation scores per epoch)", x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / "0_overview.png", dpi=150); plt.close(fig)
    lines += [""] + boll_compare()
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines)); print("saved:", OUT)


if __name__ == "__main__":
    main()
