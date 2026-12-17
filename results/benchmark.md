Hardware: Intel64 Family 6 Model 140 Stepping 1, GenuineIntel (4C/8T, 15.7 GB), OpenVINO device CPU, input 1920x1080

| Model | Streams | decode | detect | track+assoc | logic | alert | E2E ms | FPS/stream | Total FPS | Peak RAM MB | CPU % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| yolov8s_ppe_50ep_ov_int8_640 | 1 | 8.5 | 43.66 | 0.54 | 0.03 | 0.0 | 52.73 | 18.95 | 18.95 | 281.8 | 40.8 |
| yolov8s_ppe_50ep_ov_int8_640 | 2 | 8.79 | 48.04 | 0.55 | 0.03 | 0.0 | 57.41 | 8.7 | 17.41 | 350.6 | 38.3 |
| yolov8s_ppe_50ep_ov_int8_640 | 4 | 8.83 | 46.92 | 0.55 | 0.03 | 0.0 | 56.33 | 4.44 | 17.74 | 482.5 | 39.4 |
| yolov8s_ppe_50ep_ov_int8_480 | 1 | 8.26 | 25.68 | 0.5 | 0.03 | 0.0 | 34.47 | 28.98 | 28.98 | 281.3 | 38.4 |
| yolov8s_ppe_50ep_ov_int8_480 | 2 | 8.51 | 21.92 | 0.48 | 0.03 | 0.0 | 30.94 | 16.14 | 32.28 | 348.3 | 39.0 |
| yolov8s_ppe_50ep_ov_int8_480 | 4 | 8.33 | 25.21 | 0.52 | 0.03 | 0.0 | 34.09 | 7.33 | 29.31 | 477.4 | 38.8 |
