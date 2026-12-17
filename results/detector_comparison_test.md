Data datasets/data.yaml (test): 68 images, operating conf 0.1, skip_tall_gt=True, timing on Intel64 Family 6 Model 140 Stepping 1, GenuineIntel at 1080p input, OpenVINO device CPU

| Model | Size MB | Input | mAP50 | mAP50-95 | R helmet | R no_helmet | R no_vest | R person | R vest | Det ms | Det FPS | no_helmet drop (pts) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yolov8s_ppe_50ep.pt | 21.48 | 640 | 0.912 | 0.646 | 0.939 | 0.865 | 0.941 | 0.971 | 0.955 | 198.51 | 5.0 | 0.0 |
| best.pt | 63.17 | 640 | 0.454 | 0.357 | 0.877 | 0.588 | 0.941 | 0.991 | 0.895 | 1224.6 | 0.8 | 27.71 |
