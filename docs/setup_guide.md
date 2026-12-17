# Setup guide for site technicians

This guide installs the PPE monitor on one Windows 10/11 PC at the site. No programming knowledge is needed. Follow the steps in order. Each step ends with a check: do not move on until the check passes.

**Minimum hardware:** 4-core Intel/AMD CPU from 2018 or later, 8 GB RAM, 5 GB free disk. A GPU is not needed.
**Tested on:** Intel Core i7-1185G7 laptop, 16 GB RAM, Windows 11, CPU only.

---

## 1. Install Python

1. Download Python 3.14 (64-bit) from python.org.
2. Run the installer and tick **"Add python.exe to PATH"**.
3. Open **PowerShell** and type:
   ```powershell
   python --version
   ```
   **Check:** it prints `Python 3.14.x`.

## 2. Copy the software

Copy the `ppe_monitoring` folder (from the USB stick, or `git clone`) to `C:\ppe_monitoring`. Then:

```powershell
cd C:\ppe_monitoring
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**Check:** the last line says `Successfully installed ...` with no red `ERROR`.

> **No internet at the site?** On any PC with internet, run `pip download -r requirements.txt -d wheels`. Copy the `wheels` folder over with the software, then install with `pip install --no-index --find-links wheels -r requirements.txt`.

## 3. Confirm the model file

The folder `weights\` must contain the folder `yolov8s_ppe_50ep_ov_int8_480` (the deployed INT8 OpenVINO model). If you only have the `.pt` file, run:

```powershell
python scripts/export_models.py --pt weights/yolov8s_ppe_50ep.pt
```

**Check:**

```powershell
python -m pytest -q tests
```

All tests should show as passed.

## 4. Connect the camera

You need the RTSP address from the camera's admin page, for example `rtsp://<camera-ip>:554/stream1`. Store the camera password only in the camera's own configuration, not in these files. Test the connection:

```powershell
python scripts/run.py --source "rtsp://<camera-ip>:554/stream1" --show --no-store --max-frames 100
```

**Check:** a window shows the live view with coloured boxes. Green means compliant, amber means missing PPE, red means an alert. Press **Esc** to close it.

## 5. Mark the danger zone

```powershell
python scripts/draw_zone.py --source "rtsp://<camera-ip>:554/stream1" --name cam01 --zone-name scaffold_east
```

1. Left-click the corners of the danger area on the ground. Right-click undoes the last point.
2. Press **Enter** to save.

This creates `configs\cam01.yaml`.

## 6. Run the monitor

```powershell
python scripts/run.py --source "rtsp://<camera-ip>:554/stream1" --cfg configs/cam01.yaml
```

To start it automatically when Windows boots:

1. Open **Task Scheduler** and choose **Create Task**.
2. Set the trigger to *At startup*.
3. Set the action to `C:\ppe_monitoring\.venv\Scripts\python.exe`, with arguments `scripts/run.py --source ... --cfg configs/cam01.yaml` and start-in folder `C:\ppe_monitoring`.

## 7. Open the dashboard (safety officer)

```powershell
streamlit run dashboard/app.py --server.address 127.0.0.1
```

Open `http://127.0.0.1:8501` in the browser. Each alert shows a blurred snapshot, the time, the zone and the track ID. Use **Confirm** or **False alarm** on each one. The dashboard can only be opened on this PC.

## Settings you may change (`configs/<camera>.yaml`)

| Setting | Default | Meaning |
|---|---|---|
| `violation.min_seconds` | 3.0 | How long a violation must last before an alert |
| `model.conf` | 0.10 | Detector confidence. Lower means fewer missed workers but more false alarms. |
| `model.device` | CPU | `GPU` uses the Intel integrated GPU through OpenVINO (faster on Intel laptops) |
| `storage.retention_days` | 30 | Alerts and snapshots older than this are deleted automatically |
| `privacy.blur_faces` | true | **Must stay true** (privacy policy) |
| `association.method` | box | `pose` places head/torso regions from body keypoints. It needs the pose model (see below) and is several times slower; leave it on `box` unless asked. |

**Pose model (only for `association.method: pose`).** Copy the Ultralytics `yolov8n-pose.pt` into `weights\` and convert it once:

```powershell
python -c "from ultralytics import YOLO; YOLO('weights/yolov8n-pose.pt').export(format='openvino', imgsz=480)"
Rename-Item weights\yolov8n-pose_openvino_model yolov8n-pose_ov_480
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `cannot read source` | Check the RTSP address and password in VLC first (Media, then Open Network Stream) |
| Low FPS | If the PC has an Intel GPU, set `model.device: GPU` in the config. The deployed INT8-480 model already runs at about 29 fps on a laptop CPU on mains power. Close other programs and plug in the charger (battery mode slows the CPU). |
| Too many alerts at night | Check that the zone light works. Raise `violation.min_seconds` to 4. |
| Dashboard empty | It only shows alerts. Check that `outputs\alerts.db` exists and that `run.py` is running. |
