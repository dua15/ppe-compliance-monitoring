# Real-time PPE compliance monitoring (AIC-304 CCP)

This system reads live or recorded site video and finds every worker in view. It checks whether each worker is wearing a **helmet** and a **hi-vis vest**, follows each worker from frame to frame, and raises **one alert per worker per violation** if the violation lasts more than 3 seconds inside a marked danger zone. Everything runs on a laptop with OpenVINO, on the CPU or the Intel integrated GPU. ONNX Runtime is supported as an alternative. No video leaves the machine, and stored snapshots have faces blurred.

**Team:** Dua Nasir (01-136232-010), Momeena Azhar (01-136232-030), BSAI-7A.

```
video ─► decode ─► YOLOv8 (OpenVINO) ─► tall-box filter ─► PPE→person association ─► ByteTrack
                                                                                     │
          dashboard ◄─ SQLite + blurred snapshot ◄─ alert (one per event) ◄─ EMA smoothing + zone + 3 s timer
```

## Repository layout

| Path | What it is |
|---|---|
| `ppemon/detector.py` | YOLOv8 detector for OpenVINO IR (CPU or iGPU) and ONNX Runtime. Does its own letterbox and NMS, so deployment needs no torch. Also wraps Ultralytics `.pt` files for comparison. |
| `ppemon/association.py` | Assigns helmets and vests to people by box overlap: head and torso regions, intersection over the PPE box's own area, and a Hungarian one-to-one assignment. Also applies the tall no_helmet filter from D1. |
| `ppemon/pose.py` | Second association method (bonus): YOLOv8n-pose keypoints place the head and torso regions (`association.method: pose`) |
| `ppemon/tracker.py` | ByteTrack: Kalman filter plus two-stage IoU matching, written in numpy |
| `ppemon/violations.py` | Per-track EMA smoothing with hysteresis, danger-zone polygon, 3 s timer, one alert per event, re-arm after compliance |
| `ppemon/privacy.py` | Face blur: head regions plus a Haar face detector |
| `ppemon/store.py` | SQLite alert store, snapshot writer, retention purge |
| `ppemon/pipeline.py` | End-to-end loop with per-stage timing, peak memory and CPU use |
| `ppemon/metrics.py` | mAP@0.5, mAP@0.5:0.95 and per-class P/R for any backend |
| `configs/default.yaml` | Every runtime setting, including the danger-zone polygon for the site camera |
| `scripts/class_balance.py` | Class balance per split (`results/class_balance.md`, `figures/class_balance.png`) |
| `scripts/prepare_data.py` | Resamples rare classes; can also merge a folder of extra labelled frames |
| `scripts/train_weighted.py` | Retrains YOLOv8s with class-weighted loss (imbalance experiment), all other settings copied from the 50-epoch run |
| `scripts/blur_figures.py` | Blurs heads and faces in every photo figure (PPE, COCO-person and pose detectors plus a face detector) |
| `scripts/eval_association.py` | Compares box-overlap and pose-keypoint association on the labelled test boxes |
| `scripts/train.py`, `scripts/train_rtdetr.py` | Fine-tune YOLOv8s, and RT-DETR-L with the YOLO run's settings copied over (detector comparison) |
| `scripts/make_colab_bundle.py`, `colab/rtdetr_colab.ipynb` | Train RT-DETR on a free Colab GPU and time both detectors on that GPU |
| `scripts/export_models.py` | Exports `.pt` to OpenVINO FP32, FP16, 480 px, NNCF INT8 and INT8 at 480 px (or the same set as ONNX) |
| `scripts/eval_models.py` | Accuracy and speed of each variant, plus the no_helmet recall drop |
| `scripts/make_clean_test.py` | Builds a test subset with no source frame shared with train or valid |
| `scripts/error_analysis.py` | Every missed and false box on the test set, sorted by cause, with example crops and a fix per cause |
| `scripts/robustness.py` | Low light, motion blur and noise stress test, with a fix for the weakest condition |
| `scripts/benchmark.py` | Per-stage latency, FPS, RAM and CPU at 1080p; 1, 2 and 4 stream scaling |
| `scripts/run.py` | Deployment entry point: video file, webcam or RTSP in; alerts, snapshots and annotated video out |
| `scripts/make_demo.py` | Builds the ~2-minute multi-camera demo video (`outputs/demo_2min.mp4`) |
| `scripts/draw_zone.py` | Click to draw the danger-zone polygon for a camera |
| `scripts/export_mot_prelabels.py` | Cuts a 10 s clip and writes tracker pre-labels for correcting in CVAT |
| `scripts/mot_eval.py` | MOTA, IDF1 and ID switches against a CVAT MOT 1.1 ground-truth file |
| `scripts/false_alarms.py` | False alarms per hour, from the dashboard reviews or a CSV of real events |
| `scripts/make_figures.py`, `scripts/svg_to_png.py` | Report charts in `figures/`, and PNG copies of Ultralytics' SVG plots |
| `dashboard/app.py` | Streamlit dashboard: overview, alert review (snapshot, time, zone, track ID; Confirm / False alarm), YOLO vs RT-DETR, robustness, failure cases and datasets pages, all read from `results/` |
| `runs/yolov8s_ppe_50ep/` | Training log and plots of the deployed model (not in git: large) |
| `docs/` | Setup guide, privacy and retention policy, ethics and impact note |
| `tests/test_logic.py` | Tests for association, tracking and alert logic that need no model |

## Quick start (Windows, laptop CPU)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q tests
python scripts/run.py --source videos/site_video_project.mp4 --out outputs/demo.mp4
streamlit run dashboard/app.py --server.address 127.0.0.1
```

The deployed model `weights/yolov8s_ppe_50ep_ov_int8_480/` is in the repository. To rebuild all variants from the trained weights, run `python scripts/export_models.py --pt weights/yolov8s_ppe_50ep.pt`. For the full technician install, see [docs/setup_guide.md](docs/setup_guide.md).

## Reproducing the numbers

```powershell
$W = "weights/yolov8s_ppe_50ep_ov"
$M = "${W}_fp32_640","${W}_fp16_640","${W}_int8_640","${W}_fp32_480","${W}_int8_480"
python scripts/class_balance.py
python scripts/make_clean_test.py
python scripts/eval_models.py --data datasets/data.yaml --skip-tall-gt --out results/optimisation_test_d1protocol --models $M
python scripts/eval_models.py --data datasets/test_clean/data.yaml --skip-tall-gt --out results/optimisation_test_clean --models $M
python scripts/benchmark.py --models $M --streams 1 --out results/speed_variants
python scripts/benchmark.py --models "${W}_int8_640" "${W}_int8_480" --streams 1 2 4
python scripts/benchmark.py --device GPU --models "${W}_int8_640" "${W}_fp16_640" --streams 1 2 4 --out results/benchmark_gpu
python scripts/robustness.py
python scripts/error_analysis.py
python scripts/make_demo.py
python scripts/make_figures.py
```

Results are written to `results/*.json` and `results/*.md`, charts to `figures/`. Seeds are fixed (`seed=0` for training, corruption and calibration sampling). Every results file records the hardware it ran on. **Run speed tests on mains power**: on battery, Windows throttles the CPU and timings roughly double.

## Design decisions

### Association and overlapping workers

- **IoA instead of IoU.** A helmet box is tiny compared with a person box, so IoU between them is always small. We use IoA instead: intersection divided by the PPE box's own area. A helmet is a candidate for a person when at least 40 % of it lies in that person's head region (the top 30 % of the box). Vests are matched the same way against the torso region (15–70 % of the box height).
- **Overlapping workers.** When two people overlap, both head regions can contain the same helmet. Greedy matching would give that helmet to both. Instead, all candidate pairs are scored by IoA plus a small bonus for horizontal centre alignment, and solved as a one-to-one Hungarian assignment. Each helmet goes to one person only. The other person gets "unknown" (`?`), not "compliant".
- **Unknown is not a violation.** It never raises an alert, because an occluded head is not evidence of a violation.

### Second method: pose keypoints (bonus; `ppemon/pose.py`, `scripts/eval_association.py`)

- **How it works.** A YOLOv8n-pose model (COCO keypoints, OpenVINO FP32 at 480 px, `weights/yolov8n-pose_ov_480`) finds each skeleton. Each detected person is matched to a skeleton by IoU (≥ 0.3, Hungarian). The head region is rebuilt around the nose, eyes and ears, and the torso region around the shoulders and hips (padding from our Deliverable 1 `pose_ppe.py`). People without a usable skeleton fall back to the box slices. The same IoA gate and one-to-one assignment follow, so the two methods differ only in where the regions are.
- **Use it:** `python scripts/run.py --source <video> --association pose` (or `association.method: pose` in the config). `figures/pose_association_frame.jpg` shows it on the site video.
- **Measured on the 68 test images, using the labelled boxes** (so detector errors don't mix in). There is no "this helmet belongs to that worker" label, so the comparison counts how much labelled PPE each method can attach to a worker:

| Method | Labelled PPE boxes assigned | Helmet state decided | Vest state decided | Overlapping workers (n=362): helmet / vest decided |
|---|---|---|---|---|
| **Box overlap (deployed)** | 1250/1796 (69.6%) | **86.7%** | **94.5%** | **91.7% / 95.9%** |
| Pose keypoints, head + torso | 1061/1796 (59.1%) | 84.6% | 69.1% | 88.7% / 69.1% |
| Pose keypoints, head only | 1236/1796 (68.8%) | 84.6% | 94.5% | 88.7% / 95.9% |

- **Result: the box rule stays the default.** Pose found a usable skeleton for 73% of workers. Its head regions sit well on the head (`figures/association_disagreements.png`), but:
  - **Vests:** our `no_vest` labels cover the whole body, while a shoulder-to-hip region is narrow, so the full pose method loses the vest state for many workers who clearly have none. Using pose for the head only removes that loss.
  - **Helmets:** even head-only, pose decides slightly fewer helmet states (small, distant or turned workers give low-confidence head keypoints, and a wrong skeleton match in a crowd moves the region to a neighbour).
  - **Speed:** the pose model is a second network per frame; see the timing note in section 4.
  - **What would change this:** a pose model fine-tuned on site footage, or PPE labels drawn on the item only (helmet, vest), not the whole body.

### Tracker

We use ByteTrack because it needs no re-ID CNN, so it adds less than 1 ms per frame on CPU. Its second matching pass uses low-confidence boxes, which keeps IDs through partial occlusion.

### Alert logic

- **Smoothing.** Per track, an EMA (α = 0.3) of "missing helmet" and "missing vest", with hysteresis (enter at 0.6, leave at 0.4). This removes the flicker that causes duplicate alerts.
- **Timer.** The 3 s timer runs on video time and only while the worker's foot point is inside the zone polygon.
- **One alert per event.** Once a track has alerted, it can alert again only after 5 s of compliance.

## Measured results

All results come from our own runs on an Intel Core i7-1185G7 laptop (4 cores / 8 threads, 16 GB RAM, Iris Xe iGPU, **on mains power**) with Windows 11, Python 3.14.10 and OpenVINO 2026.5.1. Calibration and corruption seed is 0, and timings use 1920×1080 frames.

- **Model:** YOLOv8s fine-tuned for **50 epochs** from COCO weights (`weights/yolov8s_ppe_50ep.pt`, seed 0, batch 4, 640 px; training log in `runs/yolov8s_ppe_50ep/`). Validation: mAP@0.5 0.926, mAP@0.5:0.95 0.673 (`figures/training_curves.png`).
- **Operating confidence:** 0.10.
- **Charts:** every figure is listed in [Figures](#figures) at the end.

### 1. Dataset and class balance (`results/class_balance.md`, `figures/class_balance.png`)

| Split | Images | helmet | no_helmet | no_vest | person | vest |
|---|---|---|---|---|---|---|
| train | 75 | 814 (29.3 %) | 183 (6.6 %) | 941 (33.8 %) | 768 (27.6 %) | 76 (2.7 %) |
| valid | 35 | 357 | 83 | 410 | 359 | 33 |
| test | 68 | 705 | 171 | 853 | 690 | 67 |

- **Rare classes:** `vest` (2.7 %) and `no_helmet` (6.6 %); the largest-to-smallest ratio is 12:1. The scene has only one or two hi-vis wearers, so `vest` is rare by nature.
- **Effect measured:** the rarest class is not the weak one. Vest recall is 0.955 on the full test set and 1.0 on the leak-free subset. The weak class is no_helmet, because bare heads look like caps, hoods and hair (see the error analysis).
- **Mitigation, tried and measured.** Repeating frames that hold a rare class (`scripts/prepare_data.py`) cannot change the balance here: every frame comes from one video, so vest is in 73 of 75 training frames and no_helmet in 74, and duplicating them doubles every class equally. Instead `scripts/train_weighted.py` retrained YOLOv8s with class-weighted loss (inverse frequency, square-root damped: `cls_pw 0.5`; vest ×1.96, no_helmet ×1.26, common classes ×0.6), everything else identical (`results/class_weighting_test*.md`):

| Model (FP32 640) | Test set | mAP50 | R person | R no_helmet | R vest |
|---|---|---|---|---|---|
| No weighting (deployed) | full | **0.912** | 0.971 | 0.865 | 0.955 |
| Class-weighted | full | 0.892 | **0.984** | **0.878** | 0.955 |
| No weighting (deployed) | leak-free | **0.867** | 0.954 | 0.846 | 1.000 |
| Class-weighted | leak-free | 0.846 | **0.982** | 0.846 | 1.000 |

  Weighting raises person recall and, on the full set, no_helmet recall by 1.3 points, but costs 2 points of mAP50 and gives no no_helmet gain on the leak-free subset. **The unweighted model stays deployed**: the rare class we weighted most (vest) was never the weak one, and the weak class (no_helmet) fails on look-alikes, which weighting does not fix. Augmentation (mosaic, HSV, flip) is used in every run.
- **Images:** Roboflow exported the frames stretched to 512×512, so workers look narrower in training than in the 16:9 video. Re-exporting with letterbox ("fit") instead of stretch removes this mismatch.

### 2. Detector comparison (one-stage CNN vs transformer)

RT-DETR-L (`scripts/train_rtdetr.py`) is trained with every setting copied from the YOLOv8s run (data, 50 epochs, 640 px, batch 4, seed 0, augmentation). Two changes were needed, both documented in the script: PyTorch's deterministic mode is off (with it on, this PyTorch build returns NaN losses for the transformer on CPU), and the optimiser is AdamW at lr 1e-4, as the RT-DETR authors recommend.

**Where it was trained.** On this laptop's CPU the run was unstable (the weights broke at epoch 10) and slow (4–5 min per epoch). The 50-epoch run was therefore done on a free Google Colab **Tesla T4** GPU (`colab/rtdetr_colab.ipynb`, packed by `scripts/make_colab_bundle.py`; PyTorch 2.14.1, Ultralytics 8.4.242). It ran all 50 epochs with **0 skipped steps**. Weights: `runs/rtdetr_l_ppe_50ep/weights/best.pt`.

**Accuracy**: both models scored by our own evaluation code with the same rules (conf 0.10, D1 protocol), `results/detector_comparison_test*.md`:

| Model | Params | Size MB | mAP50 | mAP50-95 | R person | R helmet | R no_helmet | R vest | R no_vest |
|---|---|---|---|---|---|---|---|---|---|
| **YOLOv8s** (one-stage CNN) | 11.1 M | 21.5 | **0.912** | **0.646** | 0.971 | **0.939** | **0.865** | **0.955** | 0.941 |
| RT-DETR-L (transformer) | 32.8 M | 63.2 | 0.454 | 0.357 | **0.991** | 0.877 | 0.588 | 0.895 | 0.941 |
| *leak-free subset:* YOLOv8s | | | 0.867 | 0.561 | 0.954 | 0.851 | 0.846 | 1.000 | 0.904 |
| *leak-free subset:* RT-DETR-L | | | 0.424 | 0.316 | 0.991 | 0.818 | 0.538 | 1.000 | 0.922 |

**Speed** (PyTorch, batch 1, 640 px; `results/gpu_comparison.json` and the tables above):

| Model | Tesla T4 GPU | Laptop CPU (i7-1185G7) |
|---|---|---|
| YOLOv8s | **12.1 ms (83 fps)** | **199 ms** |
| RT-DETR-L | 40.9 ms (24 fps) | 1225 ms |

**Choice: YOLOv8s.**
- **Accuracy:** RT-DETR finds people slightly better (recall 0.99), but it is far weaker on the classes that matter for alerts. no_helmet recall is 0.59 against 0.87, and mAP50 is half (0.45 against 0.91). Its precision–recall ranking on the rare classes is poor: at the end of training its validation recall for no_helmet and vest at the default threshold was 0. Transformers need far more than 75 training images to learn small, rare classes.
- **Speed and memory:** RT-DETR is 3.4× slower on the GPU and 6× slower on the CPU, with 3× the parameters. On the laptop CPU it could not reach the 10 fps target even before optimisation.
- **Stability:** it could not be trained reliably on the deployment hardware at all.

`figures/detector_comparison.png` shows the trade-off.

### 3. Optimisation of the 50-epoch model

Accuracy on the test split (D1 protocol: body-shaped no_helmet labels skipped). Detection time from the dedicated speed run (`results/speed_variants.md`, one 1080p stream, CPU).

| Variant | Size MB | mAP50 | mAP50-95 | R person | R no_helmet | no_helmet drop (pts) | Detect ms | E2E FPS |
|---|---|---|---|---|---|---|---|---|
| FP32 640 (baseline) | 42.8 | 0.912 | 0.646 | 0.971 | 0.865 | 0.0 | 172.8 | 5.4 |
| FP16 640 | 21.6 | 0.912 | 0.646 | 0.971 | 0.865 | 0.0 | 125.1 | 7.4 |
| INT8 640 (NNCF PTQ) | 11.3 | 0.908 | 0.598 | 0.974 | 0.858 | 0.7 | 46.2 | 18.0 |
| FP32 480 | 42.7 | 0.900 | 0.635 | 0.988 | 0.892 | −2.7 (gain) | 62.3 | 13.9 |
| **INT8 480 (deployed)** | **11.2** | **0.887** | **0.586** | **0.987** | **0.865** | **0.0** | **26.1** | **28.5** |

- **Trade-off:** INT8 at 480 px is 6.6× faster at detection than FP32 at 640 and 4× smaller, for 2.5 points of mAP50 and no loss of no_helmet recall.
- **Test-set leakage (important).** In the Roboflow export, 46 of the 57 source frames in `test` also appear in `train`, under a different file hash. `scripts/make_clean_test.py` builds `datasets/test_clean`: 22 images from 11 frames that appear in neither train nor valid. On it (`results/optimisation_test_clean.md`):

| Model | mAP50 | R person | R no_helmet | no_helmet drop (pts) |
|---|---|---|---|---|
| FP32 640 | 0.867 | 0.954 | 0.846 | – |
| FP32 480 | 0.879 | 0.991 | 0.885 | −3.8 (gain) |
| INT8 480 (deployed) | 0.850 | 0.991 | 0.808 | 3.8 |

The subset has only 54 no_helmet labels, so one box moves recall by about 2 points. Treat these numbers as indicative.

### 4. Deployment: end-to-end on one 1080p stream (`results/benchmark*.md`, `figures/latency_breakdown.png`)

| Device / model | decode | detect | track+assoc | logic | E2E ms | FPS | Peak RAM | CPU |
|---|---|---|---|---|---|---|---|---|
| CPU, INT8 640 | 8.5 | 43.7 | 0.5 | 0.03 | 52.7 | 19.0 | 282 MB | 41 % |
| **CPU, INT8 480 (deployed)** | 8.3 | 25.7 | 0.5 | 0.03 | 34.5 | **29.0** | 281 MB | 38 % |
| iGPU, INT8 640 | 7.6 | 18.3 | 0.5 | 0.03 | 26.3 | 37.9 | 388 MB | 17 % |
| iGPU, FP16 640 | 8.7 | 25.7 | 0.5 | 0.03 | 35.0 | 28.6 | 393 MB | 16 % |

- **Target met:** 29 fps on the laptop CPU, against a target of ≥10 fps. Peak RAM stays under 0.5 GB, well under the 4 GB limit.
- **iGPU option:** INT8 at 640 px on the Iris Xe gives 38 fps at full input size and leaves the CPU 83 % free, for sites that need the extra accuracy at 640 px.
- **Battery:** on battery the same CPU run drops to about 11 fps, so the site PC should stay plugged in.

### 5. Scaling (bonus): one process, one shared model, N cameras (`figures/scaling.png`)

| Streams | CPU INT8 480, total FPS | Per camera | iGPU INT8 640, total FPS | Per camera | Peak RAM |
|---|---|---|---|---|---|
| 1 | 29.0 | 29.0 | 37.9 | 37.9 | 281–388 MB |
| 2 | 32.3 | 16.1 | 37.3 | 18.6 | 348–464 MB |
| 4 | 29.3 | 7.3 | 36.2 | 9.1 | 477–589 MB |

- **Capacity:** total throughput stays near 30 fps on the CPU and 37 fps on the iGPU whatever the number of streams, so one laptop serves **3 cameras at ≥10 fps each on the CPU, or 3 on the iGPU with headroom**. At 5 fps per camera, which is enough for a 3-second persistence rule, it serves about 6 (CPU) or 7 (iGPU).
- **Memory:** each extra stream adds about 50–70 MB.

### 6. Robustness (deployed model, 68 test images, corruptions generated in code, seed 0; `figures/robustness.png`)

| Condition | mAP50 | R person | R helmet | R no_helmet | R vest | R no_vest |
|---|---|---|---|---|---|---|
| clean | 0.887 | 0.987 | 0.928 | 0.865 | 0.955 | 0.940 |
| low light | 0.842 | 0.938 | 0.906 | 0.757 | 0.955 | 0.871 |
| motion blur (15 px) | **0.741** | 0.693 | 0.790 | 0.486 | 0.895 | 0.558 |
| noise (σ = 25) | 0.885 | 0.978 | 0.898 | 0.858 | 0.955 | 0.916 |
| blur + unsharp mask | 0.766 | 0.778 | 0.780 | 0.534 | 0.940 | 0.654 |
| blur + flip TTA | 0.776 | 0.791 | 0.827 | 0.581 | 0.910 | 0.676 |
| clean + unsharp mask | 0.903 | 0.984 | 0.926 | 0.865 | 0.955 | 0.945 |

- **Weakest condition:** motion blur.
- **Fixes:**
  - **Flip TTA** lifts mAP50 by 3.5 points and no_helmet recall by 9.5 points, but doubles detection time.
  - **Unsharp masking** lifts mAP50 by 2.5 points and no_helmet recall by 4.8 points. It costs about 1 ms and does not hurt clean frames (mAP50 0.887 → 0.903, no_helmet unchanged), so it can stay on permanently.
- **Stronger fix (not done):** fine-tune with blur augmentation.

### 7. Error analysis (`results/error_analysis_test.md`, `figures/error_cases.png`)

`scripts/error_analysis.py` matches every prediction to the labels (IoU 0.5) and sorts each miss and false box by cause. The 10 example cases cover all four causes the brief names plus three more:

| Cause | Example | Proposed fix |
|---|---|---|
| Small object | helmet 18 px tall (3.4 % of frame) missed | higher input size or tiling on the far half of the frame; lower or zoomed camera |
| Occlusion | helmet between two overlapping workers; worker 33 % hidden | keep the last PPE state through short occlusions (tracker + EMA), pose-keypoint association, crowded training frames |
| Look-alike item | grey cap and red hood confused with helmet / no_helmet | hard-negative mining (label caps and hoods), add a `cap` class |
| Lighting | no_helmet found on the clean frame, lost in low light; **recovered by low-light enhancement** | CLAHE/gamma before detection, brightness augmentation, camera exposure |
| Motion blur | no_helmet lost under blur; **recovered by unsharp masking** | shorter shutter, unsharp masking (on by default), blur augmentation |
| Localisation | right class, box offset (IoU 0.49) | tighter labelling rules; alerts use IoA association, so this rarely matters |
| Background | weak person box on rebar | below the tracker's 0.50 new-track threshold, so it rarely reaches an alert |

- **Labelling gaps:** 53 confident detections (score ≥ 0.5) land where nothing is labelled, mostly real helmets and workers the labeller skipped. Measured precision is therefore lower than the model's real precision.
- **Generalisation:** on clips from other sites (the 2-minute demo) the model raises some `no_vest` alerts on workers who do wear hi-vis vests. It was trained on one scene only; adding frames from more sites is the main fix.

### 8. Danger zone, alerts and the demo

- **Zone:** `configs/default.yaml` holds a polygon over the fresh-concrete pour strip of the site camera (`pour_slab`). Workers standing behind it, near the rebar on the right, are outside the zone and never alert.
- **Site video:** 14 alerts in 22.4 s (`outputs/demo_site_d2.mp4`). Most are genuine `no_vest` events: only one worker in the scene wears hi-vis.
- **Demo:** `outputs/demo_2min.mp4` (1 min 50 s) joins the site video and four other site clips, each run through the deployed pipeline with its own zone. Track IDs, PPE state and alerts are drawn on every frame. All 44 alerts and their face-blurred snapshots are in `outputs/alerts.db`, so the dashboard shows a multi-camera log. The demo was built while another model was training, so its on-screen fps is lower than the benchmark above.

### 9. Still needs the team's labels

- **False alarms per hour.** In the dashboard, mark every alert **Confirm** or **False alarm**, then run `python scripts/false_alarms.py --from-reviews`. The demo footage is under 2 minutes, so a single false alarm already equals about 33 per hour: to show fewer than 2 per hour the rate must be measured on at least 30–60 minutes of footage.
- **MOTA, IDF1, ID switches.** `labels/clip01/` holds a 10 s clip and the tracker's pre-labels. Load both into CVAT, correct every box and ID, export "MOT 1.1", and run the two commands in `scripts/export_mot_prelabels.py`. Check every ID change carefully: pre-labels make it easy to accept the tracker's own mistakes.
- **Consent line** in `docs/impact_note.md`.

## Figures

**Privacy:** every figure that shows workers has heads and faces blurred (`scripts/blur_figures.py`; our own figure scripts blur each photo before drawing on it). No unblurred frame, video or the dataset itself is in this repository.

| File | What it shows |
|---|---|
| `figures/class_balance.png` | Labelled boxes per class and split |
| `figures/detector_comparison.png` | YOLOv8s vs RT-DETR-L: accuracy per class and speed on GPU and CPU |
| `figures/training_curves.png` | Validation mAP and box loss over 50 epochs |
| `figures/per_class_recall.png` | Recall per class, full vs leak-free test, with the spec minimums |
| `figures/test/`, `figures/test_clean/` | Confusion matrices, PR / P / R / F1 curves and example predictions of the deployed model |
| `figures/training/` | The same plots on the validation set, from training |
| `figures/optimisation_tradeoff.png` | Detection time and no_helmet recall per model version |
| `figures/latency_breakdown.png` | Time per stage: decode, detect, track, logic |
| `figures/scaling.png` | Throughput and memory for 1, 2 and 4 cameras |
| `figures/robustness.png` | Recall under low light, motion blur and noise, and the fixes |
| `figures/error_cases.png`, `figures/error_analysis/` | The 10 error-analysis cases |
| `figures/pose_association_frame.jpg` | Pose-keypoint association on the site video (skeletons, track IDs, PPE states) |
| `figures/association_disagreements.png` | Workers where box and pose association disagree; orange = box regions, blue = pose regions |

## Known limitations

- Trained on 75 frames of one site; it generalises poorly to other sites (see the demo).
- The test set overlaps training; only 22 leak-free images exist, so accuracy claims are uncertain.
- The public datasets named in the brief (Hard Hat Workers, SH17) were not merged into training; `scripts/prepare_data.py --local` supports it.
