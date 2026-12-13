"""
Training curves of two boll-detector runs side by side + their score on the same cleaned test (thesis figure).

  python boll_training_compare.py          # tile80 (active) vs clean_w

Output: agrieye_output/boll_detector/training_compare_tile80_vs_clean_w.png
Valid scores per epoch come from Ultralytics (results.csv, valid TILES, 2 classes). The two runs used different
valid labels (clean_w: cleaned, hidden bolls greyed), so the TEST panel - same 28 pictures, same labels - decides.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import rescore_boll_detector as R
import train_visit as T

H = T.HOME
RUNS = [("tile80 (active)", H / "boll_det", H / "data_photo_split" / "runs" / "tile80" / "pred_test.json", "#2a6fdb"),
        ("clean_w (cleaned labels + class weights)", H / "data_clean" / "runs" / "clean_w",
         H / "data_clean" / "runs" / "clean_w" / "pred_test.json", "#e8833a")]
OUT = H / "training_compare_tile80_vs_clean_w.png"
PANELS = [("metrics/mAP50(B)", "Valid mAP50", True), ("metrics/mAP50-95(B)", "Valid mAP50-95", True),
          ("metrics/recall(B)", "Valid recall", True), ("metrics/precision(B)", "Valid precision", True),
          ("train/box_loss", "Train box loss (lower = better)", False), ("train/cls_loss", "Train class loss (lower = better)", False)]
INK, MUTED, GRID = "#222222", "#666666", "#e6e6e6"


def load(d):
    return [{k.strip(): float(v) for k, v in x.items()} for x in csv.DictReader(open(d / "results.csv"))]


def main():
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(15, 9.5))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 1.05], hspace=0.55, wspace=0.28)
    data = [(n, load(d), p, c) for n, d, p, c in RUNS]
    for i, (key, title, pct) in enumerate(PANELS):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        for n, r, _, c in data:
            x = [v["epoch"] for v in r]; y = [v[key] * (100 if pct else 1) for v in r]
            ax.plot(x, y, color=c, lw=2, label=n)
            if key == "metrics/mAP50(B)":
                b = max(r, key=lambda v: v[key])
                ax.plot(b["epoch"], b[key] * 100, "o", ms=8, color=c, mec="white", mew=2, zorder=5)
                ax.annotate(f"best ep {b['epoch']:.0f}: {100 * b[key]:.1f}%", (b["epoch"], 100 * b[key]),
                            textcoords="offset points", xytext=(4, 6 if c == RUNS[1][3] else -14), fontsize=9, color=INK)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("epoch"); ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
        if pct:
            ax.set_ylabel("%")
        if i == 0:
            ax.legend(frameon=False, loc="lower right", fontsize=9)
    # same cleaned test, same labels
    g = T.gts(H / "data_clean" / "test" / "images")
    rows = []
    for n, _, pf, c in data:
        p = {k: [(cl, s, tuple(b)) for cl, s, b in v] for k, v in json.loads(pf.read_text()).items()}
        a5 = R.score(p, g, False, 24, 0.5); o5 = R.score(p, g, True, 24, 0.5); o3 = R.score(p, g, True, 24, 0.3)
        rows.append((n, c, [100 * o5["map50"], 100 * o3["map50"], 100 * a5["map50"],
                            100 * a5["per"]["open_boll"], 100 * a5["per"]["closed_boll"]]))
    ax = fig.add_subplot(gs[2, :])
    cats = ["1 class, strict (IoU 0.5)", "1 class, loose (IoU 0.3)", "open vs closed (IoU 0.5)", "open bolls", "closed bolls"]
    w = 0.36
    for j, (n, c, v) in enumerate(rows):
        xs = [k + (j - 0.5) * w for k in range(len(cats))]
        bars = ax.bar(xs, v, w - 0.03, color=c, label=n)
        for x, val in zip(xs, v):
            ax.text(x, val + 1, f"{val:.1f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(cats))); ax.set_xticklabels(cats); ax.set_ylim(0, 100); ax.set_ylabel("mAP50 %")
    ax.set_title("TEST - same 28 cleaned pictures from 7 photos neither model saw (bolls >= 24 px, hidden bolls ignored)",
                 loc="left", fontsize=11, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.legend(frameon=False, loc="upper right", fontsize=9)
    fig.suptitle("Boll detector training: tile80 (kept) vs clean_w - YOLO11n, 2x2 tiles of 800 px, 80 epochs",
                 x=0.07, ha="left", fontsize=13, color=INK, y=0.98)
    fig.text(0.07, 0.935, "Valid curves use each run's own valid labels (clean_w: cleaned, easier) - compare models on the TEST panel.",
             fontsize=9.5, color=MUTED)
    fig.savefig(OUT, dpi=150, bbox_inches="tight", facecolor="white")
    print(f"Saved: {OUT}")


if __name__ == "__main__":
    main()
