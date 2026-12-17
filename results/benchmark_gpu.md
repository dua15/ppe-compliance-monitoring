Hardware: Intel64 Family 6 Model 140 Stepping 1, GenuineIntel (4C/8T, 15.7 GB), OpenVINO device GPU, input 1920x1080

| Model | Streams | decode | detect | track+assoc | logic | alert | E2E ms | FPS/stream | Total FPS | Peak RAM MB | CPU % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| yolov8s_ppe_50ep_ov_int8_640 | 1 | 7.56 | 18.27 | 0.47 | 0.03 | 0.0 | 26.33 | 37.92 | 37.92 | 388.3 | 17.0 |
| yolov8s_ppe_50ep_ov_int8_640 | 2 | 7.89 | 18.44 | 0.43 | 0.03 | 0.0 | 26.79 | 18.64 | 37.29 | 463.6 | 16.1 |
| yolov8s_ppe_50ep_ov_int8_640 | 4 | 8.26 | 18.83 | 0.46 | 0.03 | 0.0 | 27.57 | 9.06 | 36.23 | 589.3 | 16.8 |
| yolov8s_ppe_50ep_ov_fp16_640 | 1 | 8.7 | 25.71 | 0.51 | 0.03 | 0.0 | 34.95 | 28.58 | 28.58 | 393.3 | 15.8 |
| yolov8s_ppe_50ep_ov_fp16_640 | 2 | 9.3 | 25.79 | 0.54 | 0.03 | 0.0 | 35.66 | 14.01 | 28.01 | 455.3 | 16.2 |
| yolov8s_ppe_50ep_ov_fp16_640 | 4 | 9.49 | 25.78 | 0.53 | 0.03 | 0.0 | 35.84 | 6.97 | 27.88 | 588.6 | 16.4 |
