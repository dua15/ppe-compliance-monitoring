Model yolov8s_ppe_50ep_ov_int8_480, 68 test images, conf 0.1, seed 0

| Condition | mAP50 | R helmet | R no_helmet | R no_vest | R person | R vest |
|---|---|---|---|---|---|---|
| clean | 0.887 | 0.928 | 0.865 | 0.940 | 0.987 | 0.955 |
| low_light | 0.842 | 0.906 | 0.757 | 0.871 | 0.938 | 0.955 |
| motion_blur | 0.741 | 0.790 | 0.486 | 0.558 | 0.693 | 0.895 |
| noise | 0.885 | 0.898 | 0.858 | 0.916 | 0.978 | 0.955 |
| motion_blur+unsharp | 0.766 | 0.780 | 0.534 | 0.654 | 0.778 | 0.940 |
| motion_blur+TTA_flip | 0.776 | 0.827 | 0.581 | 0.676 | 0.791 | 0.910 |
| clean+unsharp | 0.903 | 0.926 | 0.865 | 0.945 | 0.984 | 0.955 |
