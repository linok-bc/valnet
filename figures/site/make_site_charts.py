"""Charts for the project website: segmentation IoU by range, estimator error by range."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COLORS = {"DeepLabV3+": "#2a78d6", "YOLOv8-seg": "#eb6834", "VALNet": "#1baf7a"}
plt.rcParams.update({"font.size": 14, "axes.titlesize": 16, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200, "figure.facecolor": "white"})

# 1. segmentation: mean IoU vs the labels, by distance (full test split, 49,792 frames)
bins = ["1500-3000", "1000-1500", "600-1000", "300-600", "150-300", "0-150", "past threshold"]
names = ["1.5-3 km", "1-1.5 km", "600 m-1 km", "300-600 m", "150-300 m", "0-150 m", "past\nthreshold"]
fig, ax = plt.subplots(figsize=(12, 5.5))
x = np.arange(len(bins))
for label, f in [("DeepLabV3+", "deeplab"), ("YOLOv8-seg", "yolo_widened"), ("VALNet", "valnet")]:
    d = json.loads((ROOT / f"results/xp12_combined/iou_{f}.json").read_text())
    v = [d["by_range"][b]["mean_iou"] for b in bins]
    ax.plot(x, v, color=COLORS[label], lw=2.5, marker="o", ms=8,
            label=f"{label} (all frames {d['overall']['mean_iou']:.3f})")
ax.set_xticks(x, names)
ax.set_xlabel("Distance to the runway threshold")
ax.set_ylabel("Mean IoU with the labels")
ax.set_title("Runway segmentation on the test airports")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "segmentation_iou_by_range.png", bbox_inches="tight"); plt.close(fig)

# 2. estimator: 88 test flights (README results)
seg = ["1-1.5 km\nout", "600 m-1 km\nout", "300-600 m\nout", "150-300 m\nout",
       "0-200 m\npast", "200 m past\nto touchdown", "touchdown\nto end"]
xt = [0.78, 0.51, 0.33, 0.28, 0.51, 1.15, 3.25]
yaw = [0.048, 0.045, 0.041, 0.059, 0.12, 0.50, 1.73]
fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
for ax, v, title, fmt in [(axes[0], xt, "Cross-track error (mean abs, m)", "{:.2f}"),
                          (axes[1], yaw, "Yaw error (mean abs, °)", "{:.2f}")]:
    x = np.arange(len(seg))
    ax.bar(x, v, 0.7, color="#2a78d6")
    for xi, vi in zip(x, v):
        ax.text(xi, vi, fmt.format(vi) if vi >= 0.1 else f"{vi:.3f}", ha="center", va="bottom", fontsize=12, color=INK)
    ax.axvline(3.5, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.text(3.55, 1.0, "threshold", transform=ax.get_xaxis_transform(), va="top", fontsize=12, color=INK2)
    ax.set_xticks(x, seg, fontsize=12.5)
    ax.tick_params(labelbottom=True)
    ax.set_title(title); ax.grid(axis="x", visible=False); ax.margins(y=0.12)
fig.suptitle("88 test flights at airports unseen in training (0-150 m before the threshold not shown)",
             x=0.01, ha="left", fontsize=13, color=INK2)
fig.tight_layout()
fig.savefig(OUT / "error_by_range.png", bbox_inches="tight"); plt.close(fig)
print("ok")
