"""Deployment benchmark: per-stage latency, FPS, peak memory, CPU use, and
multi-stream scaling (D2 tasks 2 and 6).

Each frame is up-scaled to 1920x1080 before entering the pipeline, so numbers
represent the contractor's 1080p CCTV even when the test clip is smaller
(the resize is counted inside 'decode').

N streams are served by ONE process with ONE shared ONNX Runtime session,
round-robin (frame from cam 1, cam 2, ... cam N), each stream with its own tracker
and violation engine -- the way a single site PC would serve several cameras.

  python scripts/benchmark.py --video videos/site.mp4 --models weights/yolov8n_ppe_best.onnx weights/yolov8n_ppe_best_int8.onnx --streams 1 2 4
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ppemon import load_cfg  # noqa: E402
from ppemon.detector import build_detector  # noqa: E402
from ppemon.pipeline import Pipeline  # noqa: E402


def bench(cfg, model, video, n_streams, frames, wh, threads):
    over = {"threads": threads} if threads else {}
    imgsz = 480 if "_480" in Path(model).stem else 640
    det = build_detector(cfg, model, imgsz=imgsz, **over)
    caps = [cv2.VideoCapture(str(video)) for _ in range(n_streams)]
    fps_src = caps[0].get(cv2.CAP_PROP_FPS) or 25
    pipes = [Pipeline(cfg, source_name=f"cam{i}", store=False, fps=fps_src, frame_wh=wh, detector=det,
                      reset_ids=(i == 0)) for i in range(n_streams)]
    proc = psutil.Process()
    # warm-up
    ok, f = caps[0].read()
    for _ in range(5):
        det(cv2.resize(f, wh))
    caps[0].set(cv2.CAP_PROP_POS_FRAMES, 0)
    psutil.cpu_percent(None)
    proc.cpu_percent(None)
    peak = proc.memory_info().rss
    dec = []
    t0 = time.perf_counter()
    for k in range(frames):
        for i, (cap, p) in enumerate(zip(caps, pipes)):
            s = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
            frame = cv2.resize(frame, wh)
            dec.append((time.perf_counter() - s) * 1000)
            p.step(frame, k / fps_src)
        if k % 10 == 0:
            peak = max(peak, proc.memory_info().rss)
    wall = time.perf_counter() - t0
    peak = max(peak, proc.memory_info().rss)
    lat = {"decode": float(np.mean(dec))}
    for st in ("detect", "track", "logic", "alert"):
        lat[st] = float(np.mean([x for p in pipes for x in p.times[st]]))
    total = n_streams * frames
    return dict(model=Path(model).name, streams=n_streams, frames_per_stream=frames,
                latency_ms={k: round(v, 2) for k, v in lat.items()},
                end_to_end_ms=round(sum(lat.values()), 2),
                aggregate_fps=round(total / wall, 2), per_stream_fps=round(total / wall / n_streams, 2),
                peak_rss_mb=round(peak / 2**20, 1),
                process_cpu_percent=round(proc.cpu_percent(None) / psutil.cpu_count(), 1),
                system_cpu_percent=round(psutil.cpu_percent(None), 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="videos/site_video_project.mp4")
    ap.add_argument("--models", nargs="+", default=["weights/yolov8n_ppe_best.onnx"])
    ap.add_argument("--streams", nargs="+", type=int, default=[1])
    ap.add_argument("--frames", type=int, default=150, help="frames per stream")
    ap.add_argument("--res", default="1920x1080")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--cfg", default=None)
    ap.add_argument("--device", default=None, help="OpenVINO device: CPU or GPU")
    ap.add_argument("--out", default="results/benchmark")
    a = ap.parse_args()
    cfg = load_cfg(a.cfg)
    if a.device:
        cfg["model"]["device"] = a.device
    wh = tuple(int(v) for v in a.res.split("x"))
    rows = []
    for m in a.models:
        for n in a.streams:
            r = bench(cfg, m, a.video, n, a.frames, wh, a.threads)
            print(json.dumps(r))
            rows.append(r)
    import openvino as ov
    meta = dict(cpu=platform.processor(), cores_logical=psutil.cpu_count(),
                cores_physical=psutil.cpu_count(logical=False),
                ram_gb=round(psutil.virtual_memory().total / 2**30, 1), os=platform.platform(),
                python=platform.python_version(), openvino=ov.__version__,
                openvino_device=cfg["model"].get("device", "CPU"), input_res=a.res, video=a.video)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out + ".json").write_text(json.dumps(dict(meta=meta, rows=rows), indent=2))
    lines = [f"Hardware: {meta['cpu']} ({meta['cores_physical']}C/{meta['cores_logical']}T, {meta['ram_gb']} GB), "
             f"OpenVINO device {meta['openvino_device']}, input {a.res}\n",
             "| Model | Streams | decode | detect | track+assoc | logic | alert | E2E ms | FPS/stream | Total FPS | Peak RAM MB | CPU % |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L = r["latency_ms"]
        lines.append(f"| {r['model']} | {r['streams']} | {L['decode']} | {L['detect']} | {L['track']} | {L['logic']} | "
                     f"{L['alert']} | {r['end_to_end_ms']} | {r['per_stream_fps']} | {r['aggregate_fps']} | "
                     f"{r['peak_rss_mb']} | {r['process_cpu_percent']} |")
    Path(a.out + ".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
