Data datasets/data.yaml (test): 68 images, operating conf 0.1, skip_tall_gt=True, timing on Intel64 Family 6 Model 140 Stepping 1, GenuineIntel at 1080p input, OpenVINO device CPU

| Model | Size MB | Input | mAP50 | mAP50-95 | R helmet | R no_helmet | R no_vest | R person | R vest | Det ms | Det FPS | no_helmet drop (pts) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yolov8s_ppe_50ep.pt | 21.48 | 640 | 0.912 | 0.646 | 0.939 | 0.865 | 0.941 | 0.971 | 0.955 | 181.35 | 5.5 | 0.0 |
| yolov8s_ppe_50ep_clsw.pt | 21.48 | 640 | 0.892 | 0.642 | 0.938 | 0.878 | 0.932 | 0.984 | 0.955 | 160.5 | 6.2 | -1.35 |
