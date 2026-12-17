Data datasets/test_clean/data.yaml (test): 22 images, operating conf 0.1, skip_tall_gt=True, timing on Intel64 Family 6 Model 140 Stepping 1, GenuineIntel at 1080p input, OpenVINO device CPU

| Model | Size MB | Input | mAP50 | mAP50-95 | R helmet | R no_helmet | R no_vest | R person | R vest | Det ms | Det FPS | no_helmet drop (pts) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yolov8s_ppe_50ep_ov_fp32_640 | 42.77 | 640 | 0.867 | 0.561 | 0.851 | 0.846 | 0.904 | 0.954 | 1.000 | 469.68 | 2.1 | 0.0 |
| yolov8s_ppe_50ep_ov_fp16_640 | 21.58 | 640 | 0.866 | 0.561 | 0.851 | 0.846 | 0.904 | 0.954 | 1.000 | 340.14 | 2.9 | 0.0 |
| yolov8s_ppe_50ep_ov_int8_640 | 11.25 | 640 | 0.863 | 0.518 | 0.851 | 0.846 | 0.889 | 0.977 | 1.000 | 119.08 | 8.4 | 0.0 |
| yolov8s_ppe_50ep_ov_fp32_480 | 42.73 | 480 | 0.879 | 0.560 | 0.846 | 0.885 | 0.896 | 0.991 | 1.000 | 228.82 | 4.4 | -3.84 |
| yolov8s_ppe_50ep_ov_int8_480 | 11.2 | 480 | 0.850 | 0.511 | 0.832 | 0.808 | 0.896 | 0.991 | 1.000 | 90.37 | 11.1 | 3.85 |
