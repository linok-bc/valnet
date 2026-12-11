"""Figures for the project website: pipeline strip, render-and-compare, weather grid.
Run in the e2e-runway-dof env (needs the DeepLab weights and the local datasets/)."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

from e2e_runway_dof_estimation import assets
from e2e_runway_dof_estimation.data import load_flight, load_runways
from e2e_runway_dof_estimation.estimate import Estimator, runway_calibration
from e2e_runway_dof_estimation.segment import Segmenter

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
# ESIB 19 per-frame results, from:
#   python -m e2e_runway_dof_estimation.demo --flight datasets/xp12_dataset_weather/000185 --out figures/site/esib19_run --no-video
RUN = OUT / "esib19_run"
NOW, BEFORE, INK, INK2 = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 14, "savefig.dpi": 200, "figure.facecolor": "white"})

seg = Segmenter()
est = Estimator()
runways = load_runways(assets.runways_dat())


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def frame_near(flight, target, **kw):
    idx = flight.frames(min_range=-1e9, max_range=3000, **kw)
    return min(idx, key=lambda i: abs(flight.range_m(i) - target))


# --- ESIB 19, one frame ~400 m out
flight = load_flight(ROOT / "datasets/xp12_dataset_weather/000185")
cal = runway_calibration(flight, runways)
rows = pd.read_csv(RUN / "frames.csv")
i = int(rows.iloc[(rows.range_m - 400).abs().argmin()].frame)
r = rows[rows.frame == i].iloc[0]
img = flight.image(i)
prob = seg([img])[0]
mask = prob > 0.5
quad = est.outline(flight, cal, i, r.yaw_est, -r.xt_est)
ys, xs = np.nonzero(mask)
pad = 45
y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, img.shape[0])
cx = int(xs.mean()); half = int((y1 - y0) * 16 / 9 / 2)
x0, x1 = max(cx - half, 0), min(cx + half, img.shape[1])


def crop(a):
    return a[y0:y1, x0:x1]


def with_outline(base, q, color, thick=3):
    out = base.copy()
    if q is not None:
        cv2.polylines(out, [q.reshape(-1, 1, 2)], True, color, thick, cv2.LINE_AA)
    return out


# 1. pipeline strip
mask_rgb = np.where(mask[..., None], np.array([255, 255, 255], np.uint8), np.array([24, 24, 24], np.uint8))
overlay = rgb(img).copy()
overlay[mask] = (0.55 * overlay[mask] + 0.45 * np.array([27, 175, 122])).astype(np.uint8)
fit = with_outline(overlay, quad, (235, 161, 0))
fig, axes = plt.subplots(1, 4, figsize=(18, 3.9), gridspec_kw={"width_ratios": [1, 1, 1, 1.15]})
panels = [(crop(rgb(img)), "1. Camera frame"), (crop(mask_rgb), "2. DeepLabV3+ runway mask"),
          (crop(fit), "3. Fit the runway outline")]
for ax, (im, t) in zip(axes, panels):
    ax.imshow(im); ax.set_title(t, loc="left", fontweight="bold"); ax.axis("off")
ax = axes[3]
a = rows[(rows.range_m <= 1500) & (rows.range_m >= 150)]
ax.plot(a.range_m, a.xt_gt, color=INK, lw=2, ls=(0, (1, 1.5)), label="truth")
ax.plot(a.range_m, a.xt_est, color=NOW, lw=2, label="estimate")
ax.invert_xaxis(); ax.set_xlabel("distance to threshold (m)", color=INK2); ax.set_ylabel("cross-track (m)", color=INK2)
ax.set_title("4. Filter over time (crab EKF)", loc="left", fontweight="bold")
ax.spines[["top", "right"]].set_visible(False); ax.grid(color="#e4e3df"); ax.legend(frameon=False, fontsize=12)
fig.tight_layout(w_pad=4)
fig.canvas.draw()
inv = fig.transFigure.inverted()
for k in range(3):
    left = inv.transform(axes[k].get_tightbbox().corners()[-1])[0]
    right = inv.transform(axes[k + 1].get_tightbbox().corners()[0])[0]
    b = axes[0].get_position(); ym = (b.y0 + b.y1) / 2
    xm = (left + right) / 2
    fig.patches.append(FancyArrowPatch((xm - 0.009, ym), (xm + 0.009, ym), transform=fig.transFigure,
                                       arrowstyle="-|>", mutation_scale=22, color=INK2))
fig.savefig(OUT / "pipeline.png", bbox_inches="tight"); plt.close(fig)

# 2. render-and-compare: a wrong guess vs the fitted pose
wrong = est.outline(flight, cal, i, r.yaw_est + 1.2, -r.xt_est - 12)


def compare(q, color):
    poly = np.zeros(mask.shape, np.uint8)
    cv2.fillPoly(poly, [q.reshape(-1, 1, 2)], 1)
    poly = poly.astype(bool)
    out = np.full(mask.shape + (3,), 245, np.uint8)
    out[mask & poly] = (205, 225, 245)
    out[mask & ~poly] = (235, 104, 52)       # in the mask, not in the drawn runway
    out[~mask & poly] = (120, 80, 200)       # drawn, not in the mask
    return with_outline(out, q, color, 3), int((mask ^ poly).sum())


bad, nbad = compare(wrong, (40, 40, 40))
good, ngood = compare(quad, (40, 40, 40))
fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
for ax, im, t in [(axes[0], crop(mask_rgb), "Observed mask\n(DeepLabV3+)"),
                  (axes[1], crop(bad), f"Wrong guess: yaw +1.2°, 12 m off\n{nbad:,} pixels disagree"),
                  (axes[2], crop(good), f"Best fit\n{ngood:,} pixels disagree")]:
    ax.imshow(im); ax.set_title(t, loc="left", fontsize=13, fontweight="bold"); ax.axis("off")
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=np.array(c) / 255, label=l) for c, l in
                    [((205, 225, 245), "both"), ((235, 104, 52), "mask only"), ((120, 80, 200), "drawn runway only")]],
           loc="lower center", ncol=3, frameon=False, fontsize=13, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(OUT / "render_and_compare.png", bbox_inches="tight"); plt.close(fig)

# 3. weather grid
cases = [("easy_000126", "Clear (easy set)"), ("weather_000185", "Clear, strong crosswind"),
         ("weather_000270", "Haze"), ("weather_000494", "Mist"), ("weather_000410", "Fog"),
         ("weather_000125", "Light rain"), ("weather_000325", "Moderate rain"), ("weather_000331", "Heavy rain")]
fig, axes = plt.subplots(2, 4, figsize=(18, 5.6))
for ax, (name, label) in zip(axes.flat, cases):
    ds, seq = name.split("_")
    f = load_flight(ROOT / f"datasets/xp12_dataset_{ds}/{seq}")
    k = frame_near(f, 700)
    ax.imshow(rgb(f.image(k))); ax.axis("off")
    ax.set_title(f"{label}: {f.airport} {f.runway}, {f.range_m(k):.0f} m out", loc="left", fontsize=12)
fig.tight_layout()
fig.savefig(OUT / "weather_grid.jpg", bbox_inches="tight", pil_kwargs={"quality": 88}); plt.close(fig)
print("frame", i, "range", round(float(r.range_m)), "wrote", sorted(p.name for p in OUT.glob("*.*g")))
