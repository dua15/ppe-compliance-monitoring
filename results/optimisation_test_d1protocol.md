Data datasets/data.yaml (test): 68 images, operating conf 0.1, skip_tall_gt=True, timing on Intel64 Family 6 Model 140 Stepping 1, GenuineIntel at 1080p input, OpenVINO device CPU

| Model | Size MB | Input | mAP50 | mAP50-95 | R helmet | R no_helmet | R no_vest | R person | R vest | Det ms | Det FPS | no_helmet drop (pts) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yolov8s_ppe_50ep_ov_fp32_640 | 42.77 | 640 | 0.912 | 0.646 | 0.939 | 0.865 | 0.941 | 0.971 | 0.955 | 381.39 | 2.6 | 0.0 |
| yolov8s_ppe_50ep_ov_fp16_640 | 21.58 | 640 | 0.912 | 0.646 | 0.939 | 0.865 | 0.941 | 0.971 | 0.955 | 435.35 | 2.3 | 0.0 |
| yolov8s_ppe_50ep_ov_int8_640 | 11.25 | 640 | 0.908 | 0.598 | 0.939 | 0.858 | 0.939 | 0.974 | 0.955 | 170.35 | 5.9 | 0.68 |
| yolov8s_ppe_50ep_ov_fp32_480 | 42.73 | 480 | 0.900 | 0.635 | 0.933 | 0.892 | 0.940 | 0.988 | 0.955 | 198.8 | 5.0 | -2.7 |
| yolov8s_ppe_50ep_ov_int8_480 | 11.2 | 480 | 0.887 | 0.586 | 0.928 | 0.865 | 0.940 | 0.987 | 0.955 | 57.38 | 17.4 | 0.0 |
