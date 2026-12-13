"""
Roboflow-style "Training Graphs" for a local boll-detector run: Model Performance (mAP, mAP@50:95 per epoch)
on top, Box / Class / third loss below - the same layout as Roboflow's training page.

  python boll_training_graphs_rf.py                      # active model (boll_det) + clean_w
  python boll_training_graphs_rf.py <run folder> ...      # any Ultralytics run folder(s) with results.csv

YOLO11 has no "object loss" (Roboflow's older models had one); its third loss is the DFL (box-edge) loss.
mAP = Ultralytics validation mAP50 on the run's valid set (tiles), both classes. Output: <run>/training_graphs_rf.png
"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

H = Path(__file__).resolve().parent / "agrieye_output" / "boll_detector"
DARK, LIGHT, GRID, INK, MUTED = "#8b5cf6", "#d9cffb", "#ececec", "#333333", "#777777"


def load(d):
    return [{k.strip(): float(v) for k, v in x.items()} for x in csv.DictReader(open(d / "results.csv"))]


def style(ax):
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.set_xlabel("Epochs", fontsize=9, color=INK, fontweight="bold")


def draw(run, title):
    r = load(run); ep = [x["epoch"] for x in r]
    fig = plt.figure(figsize=(15, 8.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1], hspace=0.42, wspace=0.22)
    ax = fig.add_subplot(gs[0, :])
    m50 = [100 * x["metrics/mAP50(B)"] for x in r]; m95 = [100 * x["metrics/mAP50-95(B)"] for x in r]
    ax.plot(ep, m50, color=DARK, lw=2, label="mAP"); ax.plot(ep, m95, color=LIGHT, lw=2, label="mAP@50:95")
    b = max(range(len(r)), key=lambda i: m50[i])
    ax.plot(ep[b], m50[b], "o", color=DARK, ms=7, mec="white", mew=2, zorder=5)
    ax.annotate(f"best epoch {ep[b]:.0f}: mAP {m50[b]:.1f}%  mAP@50:95 {m95[b]:.1f}%", (ep[b], m50[b]),
                textcoords="offset points", xytext=(0, 9), fontsize=9, color=INK,
                ha="right" if ep[b] > 0.8 * ep[-1] else "left" if ep[b] < 0.2 * ep[-1] else "center")
    ax.set_ylim(0, 90); ax.yaxis.set_major_formatter(PercentFormatter(decimals=1))
    ax.set_xlim(0, ep[-1]); ax.set_xticks(range(0, int(ep[-1]) + 1, 5)); ax.tick_params(axis="x", rotation=60)
    style(ax)
    ax.set_title("Model Performance", loc="left", fontsize=13, color="#555555", fontweight="bold", pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1, 1.13), ncol=2, frameon=False, fontsize=9, handlelength=2.5, handleheight=1)
    third = ("train/dfl_loss", "DFL Loss") if "train/dfl_loss" in r[0] else ("train/l1_loss", "L1 Loss")
    for i, (key, name) in enumerate([("train/box_loss", "Box Loss"), ("train/cls_loss", "Class Loss"), third]):
        a = fig.add_subplot(gs[1, i])
        a.plot(ep, [x[key] for x in r], color=DARK, lw=1.8, label=name)
        a.set_xlim(0, ep[-1]); a.set_ylim(bottom=0); style(a)
        a.set_title(name, loc="left", fontsize=12, color="#555555", fontweight="bold", pad=14)
        a.legend(loc="upper right", bbox_to_anchor=(1, 1.16), frameon=False, fontsize=8.5)
    fig.suptitle(f"Training Graphs - {title}", x=0.06, ha="left", y=0.995, fontsize=11, color=INK)
    note = ("YOLO11 has no Object Loss (Roboflow's older models had one); its third loss is DFL (how sharply the box edges are placed)."
            if third[0] == "train/dfl_loss" else
            "YOLO26 has no Object Loss or DFL; its third loss is L1 (distance between predicted and true box edges).")
    fig.text(0.06, 0.005, note + " Losses = training set; mAP = validation set.", fontsize=8.5, color=MUTED)
    out = run / "training_graphs_rf.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white"); plt.close(fig)
    print(f"Saved: {out}")


def main():
    runs = [Path(p) for p in sys.argv[1:]] or [H / "boll_det", H / "data_clean" / "runs" / "clean_w"]
    for run in runs:
        name = {"boll_det": "tile80 (ACTIVE boll detector) - YOLO11n, 2x2 tiles of 800 px",
                "clean_w": "clean_w (cleaned labels + class weights) - YOLO11n, 2x2 tiles of 800 px",
                "y26": "y26 - YOLO26n, full-size views, 3x3 tiles",
                "y11": "y11 - YOLO11n, full-size views, 3x3 tiles",
                "y26p2": "y26p2 - YOLO26n-P2, full-size views, 3x3 tiles"}.get(run.name, run.name)
        draw(run, f"{name}; mAP = validation mAP50, both classes")


if __name__ == "__main__":
    main()
