"""Slide figures for the past-threshold / touchdown work."""
import subprocess
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fig_data import S, load, SEGMENTS, ends

OUT = "/home/linok/Downloads/valnet/figures/touchdown"
NOW, BEFORE, TRUTH = "#2a78d6", "#eb6834", "#0b0b0b"
INK2, GRID = "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 15, "axes.titlesize": 17, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200, "figure.facecolor": "white"})
LBL_B, LBL_N = "Before (fixed height)", "Now (tracked height)"

def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight")
    plt.close(fig)

base, final = load("base"), load("final")

# 1. error by segment, before vs now
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
x = np.arange(len(SEGMENTS)); w = 0.38
for ax, col, unit, title in [(axes[0], "lat_err", "m", "Cross-track error (mean abs, m)"),
                             (axes[1], "yaw_err", "°", "Yaw error (mean abs, °)")]:
    for off, d, c, lab in [(-w / 2, base, BEFORE, LBL_B), (w / 2, final, NOW, LBL_N)]:
        v = [d[m(d)][col].abs().mean() for _, m in SEGMENTS]
        ax.bar(x + off, v, w * 0.94, color=c, label=lab)
        for xi, vi in zip(x + off, v):
            ax.text(xi, vi, f"{vi:.2f}" if vi < 10 else f"{vi:.1f}", ha="center", va="bottom", fontsize=12, color=TRUTH)
    ax.set_xticks(x, [s for s, _ in SEGMENTS], fontsize=12.5)
    ax.set_title(title); ax.grid(axis="x", visible=False)
    ax.margins(y=0.12)
axes[0].legend(loc="upper left", fontsize=13)
fig.suptitle("88 test flights, DeepLabV3+ masks: the approach is unchanged; touchdown and rollout now track",
             x=0.01, ha="left", fontsize=14, color=INK2, y=0.995)
fig.tight_layout()
save(fig, "1_error_by_segment")

# 2/3. one flight, ESIB 19, through touchdown
now = pd.read_csv(f"{S}/td_runs/weather_000185/frames.csv")
bef = pd.read_csv(f"{S}/td_runs/before_185/frames.csv")
td = float(ends[(ends.ds == "weather") & (ends.seq == "000185")].td.iloc[0])
for d in (now, bef):
    d["past"] = -d.range_m
X0 = -400
def marks(ax, label=True):
    for xv, t in [(0, "threshold"), (td, "touchdown")]:
        ax.axvline(xv, color=INK2, lw=1, ls=(0, (4, 3)))
        if label:
            ax.text(xv + 6, 1.0, t, transform=ax.get_xaxis_transform(), va="top", fontsize=12, color=INK2)
    ax.set_xlim(X0, now.past.max() + 5)

fig, axes = plt.subplots(2, 1, figsize=(14, 7.5), sharex=True)
for ax, gt, est, title in [(axes[0], "xt_gt", "xt_est", "Cross-track (m, + right of centreline)"),
                           (axes[1], "yaw_gt", "yaw_est", "Yaw relative to the runway (°)")]:
    n, b = now[now.past >= X0], bef[bef.past >= X0]
    ax.plot(b.past, b[est], color=BEFORE, lw=2, label=LBL_B)
    ax.plot(n.past, n[est], color=NOW, lw=2, label=LBL_N)
    ax.plot(n.past, n[gt], color=TRUTH, lw=2, ls=(0, (1, 1.5)), label="Truth")
    ax.set_title(title); marks(ax, ax is axes[0])
axes[0].legend(loc="lower left", fontsize=13, ncol=3)
axes[1].set_xlabel("Distance past the runway threshold (m)")
fig.suptitle("ESIB 19 (clear): the de-crab at touchdown swings yaw ~15° and the aircraft drifts ~10 m off the centreline",
             x=0.01, ha="left", fontsize=14, color=INK2, y=0.995)
fig.tight_layout()
save(fig, "2_esib19_through_touchdown")

fig, ax = plt.subplots(figsize=(14, 5))
n = now[now.past >= X0]
ax.plot(n.past, n.height_m, color=BEFORE, lw=2, label="INS height, above the threshold's elevation (before)")
ax.plot(n.past, n.height_m + n.height_corr_m, color=NOW, lw=2, label="Fitted height (now)")
ax.set_ylim(bottom=0)
ax.set_title("Camera height (m)"); marks(ax)
ax.legend(loc="lower left", fontsize=13)
ax.set_xlabel("Distance past the runway threshold (m)")
fig.suptitle("ESIB 19: after touchdown the logged height reads ~0 m, but the image shows the camera ~4.5 m above the pavement",
             x=0.01, ha="left", fontsize=14, color=INK2, y=1.0)
fig.tight_layout()
save(fig, "3_esib19_height")

# 4. per-flight error after touchdown
fig, ax = plt.subplots(figsize=(12, 6))
for d, c, lab in [(base, BEFORE, LBL_B), (final, NOW, LBL_N)]:
    a = np.sort(d[d.since_td >= 0].groupby("flight").lat_err.apply(lambda s: s.abs().mean()).values)
    ax.step(a, np.arange(1, len(a) + 1) / len(a) * 100, where="post", color=c, lw=2.5,
            label=f"{lab}: median {np.median(a):.1f} m")
for xv in (2, 5):
    ax.axvline(xv, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.text(xv * 1.04, 3, f"{xv} m", fontsize=12, color=INK2)
ax.set_xscale("log")
ax.set_xticks([0.3, 1, 2, 5, 10, 30, 100], ["0.3", "1", "2", "5", "10", "30", "100"])
ax.set_xlabel("Per-flight mean cross-track error, touchdown to end of rollout (m, log scale)")
ax.set_ylabel("Flights at or below (%)")
ax.set_ylim(0, 102)
ax.set_title("Share of flights by cross-track error after touchdown")
ax.legend(loc="upper left", fontsize=13)
fig.tight_layout()
save(fig, "4_per_flight_after_touchdown")

# 5. replay frames, before vs now (camera area of the 1920x1080 replay)
def grab(video, k, out):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vf", f"select=eq(n\\,{k}),crop=1280:720:0:0",
                    "-frames:v", "1", out], check=True)
from PIL import Image
rows = []
for target in (340, 450):
    k = int((now.past - target).abs().idxmin())
    grab(f"{S}/td_runs/before_185/replay.mp4", k, f"{S}/_b.png"); grab(f"{S}/td_runs/weather_000185/replay.mp4", k, f"{S}/_n.png")
    rows.append((target, k, Image.open(f"{S}/_b.png").copy(), Image.open(f"{S}/_n.png").copy()))
fig, axes = plt.subplots(len(rows), 2, figsize=(14, 4.3 * len(rows)))
for r, (target, k, b, n) in enumerate(rows):
    for c, (img, lab, col, d) in enumerate([(b, "Before", BEFORE, bef), (n, "Now", NOW, now)]):
        ax = axes[r, c]; ax.imshow(img); ax.axis("off")
        e = d.loc[k]
        ax.set_title(f"{lab}: {e.past:.0f} m past the threshold, error {abs(e.xt_err):.1f} m / {abs(e.yaw_err):.1f}°",
                     fontsize=14, color=col)
fig.suptitle("ESIB 19 replay. Teal: DeepLab mask. White: label. Amber: runway drawn from the estimate",
             x=0.01, ha="left", fontsize=14, color=INK2)
fig.tight_layout()
save(fig, "5_esib19_frames_before_after")
print("done")
