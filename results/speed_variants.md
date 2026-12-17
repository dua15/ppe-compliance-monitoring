Hardware: Intel64 Family 6 Model 140 Stepping 1, GenuineIntel (4C/8T, 15.7 GB), OpenVINO device CPU, input 1920x1080

| Model | Streams | decode | detect | track+assoc | logic | alert | E2E ms | FPS/stream | Total FPS | Peak RAM MB | CPU % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| yolov8s_ppe_50ep_ov_fp32_640 | 1 | 10.55 | 172.78 | 0.67 | 0.04 | 0.0 | 184.03 | 5.43 | 5.43 | 331.1 | 32.9 |
| yolov8s_ppe_50ep_ov_fp16_640 | 1 | 9.1 | 125.06 | 0.6 | 0.03 | 0.0 | 134.8 | 7.42 | 7.42 | 313.5 | 43.5 |
| yolov8s_ppe_50ep_ov_int8_640 | 1 | 8.86 | 46.23 | 0.55 | 0.03 | 0.0 | 55.68 | 17.95 | 17.95 | 284.1 | 39.9 |
| yolov8s_ppe_50ep_ov_fp32_480 | 1 | 9.09 | 62.25 | 0.57 | 0.04 | 0.0 | 71.94 | 13.89 | 13.89 | 324.7 | 43.0 |
| yolov8s_ppe_50ep_ov_int8_480 | 1 | 8.41 | 26.1 | 0.54 | 0.03 | 0.0 | 35.08 | 28.47 | 28.47 | 279.6 | 37.8 |
