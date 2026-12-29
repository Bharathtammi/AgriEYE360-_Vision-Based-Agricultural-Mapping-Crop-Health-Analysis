r"""
Charts of the near-boll scores (scores_near_bolls.txt, 14 Dec 2026) for every boll detector in data_native\runs.

  C:\AgriEYE\.venv\Scripts\python.exe C:\AgriEYE\plot_near_bolls.py

Output: C:\AgriEYE\agrieye_output\boll_detector\data_native\near_bolls_chart.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = r"C:\AgriEYE\agrieye_output\boll_detector\data_native\near_bolls_chart.png"
MODELS = ["y11\n(active)", "y11\nclean30", "y11\nclean80", "y26m\nclean80", "y11\noldlabels80"]
FOUND = {"Test fair 12": [91, 81, 78, 75, 72], "Test all 16": [94, 87, 85, 83, 81], "Valid 28": [99, 92, 92, 86, 88]}
OPEN = [11, 10, 9, 9, 8]                                  # of 12, test fair 12
RIGHT = {"Test fair 12": [74, 65, 76, 80, 79], "Valid 28": [86, 85, 82, 95, 86]}
COL = {"Test fair 12": "#257de0", "Test all 16": "#f47230", "Valid 28": "#00b894"}   # palette slots 1-3
INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})


def style(ax, title, ylabel, top=100):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", color=INK, pad=12)
    ax.set_ylim(0, top); ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(BASE)
    ax.tick_params(axis="both", length=0)
    ax.set_xticks(range(len(MODELS))); ax.set_xticklabels(MODELS, fontsize=9)
    ax.get_xticklabels()[0].set_fontweight("bold")
    ax.axvspan(-0.5, 0.5, color="#f2f2f2", zorder=0)     # active model band


def grouped(ax, data, fmt="{}%"):
    k = len(data); w = 0.8 / k
    for i, (name, vals) in enumerate(data.items()):
        x = np.arange(len(MODELS)) + (i - (k - 1) / 2) * w
        bars = ax.bar(x, vals, w, color=COL[name], edgecolor="white", linewidth=2, label=name, zorder=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, fmt.format(v), ha="center", va="bottom", fontsize=7.5, color=INK)


fig, axs = plt.subplots(1, 3, figsize=(18, 6.2), gridspec_kw={"width_ratios": [1.5, 1, 1.2]})
fig.patch.set_facecolor("white")

style(axs[0], "Near bolls found", "% of near hand-labelled bolls counted")
grouped(axs[0], FOUND)
axs[0].legend(loc="lower left", frameon=False, ncol=3, bbox_to_anchor=(0, -0.22), fontsize=9)

style(axs[1], "Open bolls found (test fair 12)", "open bolls found, of 12", top=12)
bars = axs[1].bar(range(len(MODELS)), OPEN, 0.55, color=COL["Test fair 12"], edgecolor="white", linewidth=2, zorder=2)
for b, v in zip(bars, OPEN):
    axs[1].text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v}/12", ha="center", va="bottom", fontsize=9, color=INK)
axs[1].set_yticks(range(0, 13, 2))

style(axs[2], "Boxes right", "% of counted boxes that are a real boll")
grouped(axs[2], RIGHT)
axs[2].legend(loc="lower left", frameon=False, ncol=2, bbox_to_anchor=(0, -0.22), fontsize=9)

fig.suptitle("Boll detectors - near-boll scores (pipeline counting rule)", x=0.01, ha="left", fontsize=15, fontweight="bold", y=1.0)
fig.text(0.01, 0.94, "Bolls >= 90 px, cut-off 0.10, box centre inside a hand-labelled boll of the same class. "
         "Shaded = active detector. Fair 12 = test without P01 31 Jul. Scored 14 Dec 2026.", fontsize=9.5, color=INK2)
fig.tight_layout(rect=(0, 0.02, 1, 0.93))
fig.savefig(OUT, dpi=150, bbox_inches="tight")
print("Saved:", OUT)
