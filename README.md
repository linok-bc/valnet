# e2e_runway_dof_estimation

Runway yaw and cross-track from a forward-looking camera, end to end, on X-Plane 12 approaches.

```
camera frame ──► DeepLabV3+ ──► runway mask ──► mask-fit estimator ──► crab-angle EKF ──► yaw, cross-track
                 (segment.py)                    (Samuel Moyal's, capstone-dof-estimation submodule)
```

The along-track distance, height, pitch and roll are taken as known (from the INS); the runway's
width and length come from the runway database. The estimator fits the runway's projected
outline to each mask, and the EKF tracks yaw, yaw rate, cross-track and the crab angle, the
angle between the nose and the ground track that a crosswind sets up. Past the threshold,
where the runway's near end is behind the camera, the outline is the part of the runway still
ahead of the aircraft, and the camera's height above the runway is fitted along with yaw and
cross-track (see Past the threshold and through touchdown).

## Results

On the 88 test flights at airports the models never saw in training (20,832 frames,
150–1500 m before the threshold, easy and weather conditions; weather/000209 is left out
because its logged height is about 165 m too high):

| Range to threshold | Yaw MAE | Cross-track MAE |
|---|---|---|
| 150–300 m | 0.059° | 0.28 m |
| 300–600 m | 0.041° | 0.33 m |
| 600–1000 m | 0.045° | 0.51 m |
| 1000–1500 m | 0.048° | 0.78 m |
| **All** | **0.047°** | **0.53 m** (95th percentile 1.70 m) |

DeepLabV3+'s runway masks average 0.891 IoU against the labels over every frame of the test
split (49,792 frames from 89 flights, including frames past the threshold and beyond 1.5 km).
Two design choices are measured in the `exp/` branches:
- **Crab-angle EKF.** The original 3-state filter averaged 2.17 m of cross-track error, because
  it drifts sideways in a crosswind (`exp/crab-ekf`).
- **Runway geometry from the database.** Using the database instead of fitting each flight's
  runway to its labels costs 0.03 m of cross-track.

### Past the threshold and through touchdown

Every recorded flight lands. The wheels touch down typically about 340 m past the threshold,
and the recording stops about 190 m into the rollout (the capture plugin ends it 200 m after
touchdown). On the same 88 flights:

| Past the threshold | Frames | Yaw MAE | Cross-track MAE (95th percentile) |
|---|---|---|---|
| 0–200 m (flare) | 3,688 | 0.12° | 0.51 m (1.34 m) |
| 200 m to touchdown | 2,840 | 0.50° | 1.15 m (4.5 m) |
| Touchdown to the end | 4,162 | 1.73° | 3.25 m (10.9 m) |

Four changes in the estimator make this work:
- **Clipping.** Projecting the whole runway rectangle fails once its threshold corners are
  behind the camera, so the rectangle is first clipped to the part in front of the camera
  (`project_runway_polygon_local`).
- **Height correction.** The INS height is referenced to the threshold elevation, and on the
  runway the camera's real height above the pavement can differ from it by several metres
  (on ESIB 19 the logged height is 0.2 m while the image shows the camera about 4.5 m above the
  pavement). Each frame therefore also fits a height correction (the known runway width ties
  the edges' slopes to height), searched ±3 m around the previous frame's correction so it can
  follow a large offset.
- **Fitting only the informative rows.** On the ground the mask fills the bottom of the image
  from side to side and only a thin strip below the horizon shows the edges; the fit drops the
  rows below it.
- **Filter.** Past the threshold the filter allows faster turns, for the flare, the de-crab at
  touchdown and the steering on the rollout.

Before these (clipping and an untracked ±3 m height search) the first 200 m scored 0.78 m and
0.18°, and after touchdown 20.6 m and 12.9°. After touchdown the median flight is now at 2.6 m,
but about a fifth of flights are above 5 m: the fit locks onto a wrong combination of yaw,
cross-track and height that matches the thin strip of runway edge.

## Quick start

```bash
git clone --recurse-submodules git@github.com:linok-bc/valnet.git
cd valnet
conda env create -f environment.yml && conda activate e2e-runway-dof
pip install -e . --no-deps
hf auth login        # the assets repo is private
```

Run one flight from the command line, from 1.5 km out through touchdown to the end of the
recording; this writes `replay.mp4`, `frames.csv` and `summary.json` (`--min-range 150` stops
150 m before the threshold instead, as in the 88-flight results):

```bash
python -m e2e_runway_dof_estimation.demo --flight weather_000185
```

Or open the web app at http://127.0.0.1:7860:

```bash
python -m e2e_runway_dof_estimation.app
```

To share the app, `--share` adds a public `gradio.live` link (valid about a week) that anyone
with the URL can open. Add a login with `--auth user:password`. While shared, the "run a flight
folder" box is hidden, because it would let visitors run the pipeline on any path on this
machine; `--allow-folder-runs` brings it back.

```bash
python -m e2e_runway_dof_estimation.app --share --auth demo:<password>
```

The app explains the problem and the metrics, then shows a **preloaded run**: its results
table next to its replay video. A preloaded run is a saved result, so switching between the
four computes nothing and needs no GPU. To process a new flight folder, enter its path and
press Run (needs a GPU); the app runs the pipeline and renders the replay.

The preloaded runs are a showcase, picked from the 88 test flights for low cross-track error.
Over all 88 the average is 0.047° yaw and 0.53 m cross-track (see Results).

Each run spans 1.5 km out to the end of the recording, through touchdown. The first columns are
the whole run; the last two split out the approach (150–1500 m, as in Results) and the part of
the runway more than 200 m past the threshold, where errors are largest.

| Preloaded run | Flight | Frames | Yaw MAE | Cross-track MAE | 150–1500 m | 200+ m past |
|---|---|---|---|---|---|---|
| `weather_000185` | ESIB 19, clear, 7.3 m/s crosswind | 374 | 0.212° | 0.46 m | 0.029° / 0.19 m | 0.89° / 1.37 m |
| `weather_000331` | UMBB 29, heavy rain, 5.9 m/s crosswind | 394 | 0.326° | 0.57 m | 0.023° / 0.30 m | 1.36° / 1.44 m |
| `weather_000270` | EETU 26, haze | 362 | 0.123° | 0.26 m | 0.012° / 0.20 m | 0.55° / 0.47 m |
| `easy_000126` | USNN 21, clear | 412 | 0.129° | 0.33 m | 0.011° / 0.17 m | 0.46° / 0.62 m |

From Python:

```python
from e2e_runway_dof_estimation import pipeline
result = pipeline.run("weather_000270")    # a sample name, or a flight folder
print(result.summary())
saved = pipeline.load_preloaded("weather_000185")   # a preloaded run, no computation
```

`--flight` takes one of the four sample names above, downloaded on first use, or any flight
folder in the layout described under Data and assets.

Check an install with `python tests/test_smoke.py`. It loads every preloaded run and checks
its saved summary, then runs two samples through the full pipeline against reference numbers,
one of them also through touchdown (a few minutes on a GPU).

## Data and assets

- **Dataset:** 145 easy and 468 weather approaches in seven conditions, recorded in
  X-Plane 12, with airport-grouped train/val/test splits. It is not distributed with this
  repository; the four sample flights below are what ships.
- **Assets:** the private model repo `linok-bc/e2e-runway-dof-estimation` holds the DeepLabV3+
  weights, the runway database (`runways.dat`), four sample flights and their preloaded runs
  (rebuild with `python -m tools.precompute_runs`). They are cached
  under `~/.cache/huggingface` and `~/.cache/e2e_runway_dof_estimation`.

A flight folder holds `images/`, `pose/` (yaw pitch roll), `position/` (along height right,
along < 0 before the threshold), `labels/` (runway polygons, used for IoU and by the
estimator's loader) and `meta.txt`. By default the demo runs on frames from 1500 m before the
threshold to the end of the recording, and skips frames beyond half the visibility, where the camera can
barely see the runway.

## Repository layout

| Path | What |
|---|---|
| `e2e_runway_dof_estimation/` | The package: `data` (flights, runway database), `segment` (DeepLabV3+), `estimate` (wrapper around the submodule), `pipeline`, `viz`, `demo` (command line), `app` (Gradio), `assets` |
| `capstone-dof-estimation/` | Submodule: fork of [samuelmoyal/Restart](https://github.com/samuelmoyal/Restart), branch `main`: Samuel's code plus the crab-angle EKF state, which is the default filter |
| `tools/` | Reproduce the model (needs the full dataset under `datasets/`): `python -m tools.filter_visibility`, `python -m tools.subsample_split`, then `python -m tools.deeplab.train` and `python -m tools.deeplab.eval`; `python -m tools.precompute_runs` rebuilds the preloaded runs |
| `tests/` | The smoke test |

## Experiments

Each finished experiment is a frozen branch that holds its code and a README with its results.
These branches are not kept in sync with `main`.

| Branch | Experiment |
|---|---|
| `exp/seg-comparison` | YOLOv8-seg vs VALNet vs DeepLabV3+ on the easy + weather data, and the 960-px box-cap fix |
| `exp/crab-ekf` | Samuel's estimator on the test split; the crosswind (crab-angle) EKF fix |
| `exp/joint-demo` | Samuel's heading with our edge-line cross-track, and their fusion |
| `exp/edge-lines` | Cross-track from the runway's edge lines; the logged-axis rotation fix |
| `exp/bev-ryu` | Bird's-eye-view rectification and Ryu et al.'s lateral estimator |
| `exp/valnet-vs-yolo` | VALNet vs YOLOv8-seg on the original dataset |
| `exp/legacy-datasets` | Early data tools: RLD, BARS, YouTube footage |

Tag `pre-restructure` is the repository as it was before this split.

## Limitations

- Processing a flight needs a CUDA GPU (preloaded runs do not). DeepLabV3+'s network takes about 16 ms per 1280×720 frame on an
  RTX 3090 Ti; `--device cpu` works but is slow.
- The known quantities (along-track, height, pitch, roll) come from the simulator's logs,
  standing in for an INS.
- The estimator's loader reads the label files, so a flight folder needs `labels/`.
- Yaw is smoothed more than it needs to be: the EKF assumes 0.15° of yaw measurement noise
  where the per-frame estimate is good to about 0.04°.
- The runway model is flat, so a sloped runway (for example ZMUB 14) fits less well.
- After touchdown errors are several times larger than on the approach (3.3 m and 1.7° on
  average), and about a fifth of flights lock onto a wrong solution on the runway.
- On the runway the label masks match the image less well (they assume a flat runway at the
  threshold's elevation), so mask IoU there understates the segmentation.

## Credits

The yaw/cross-track estimator is Samuel Moyal's
([samuelmoyal/Restart](https://github.com/samuelmoyal/Restart)); the crab-angle EKF state is
on this project's fork. DeepLabV3+: Chen et al., ECCV 2018, on torchvision's COCO weights.
