# Error analysis: yolov8s_ppe_50ep_ov_int8_480 on `test` (68 images, conf 0.1, false boxes counted from score 0.25)

Green: labels. Red: predictions. Orange: the error. Body-shaped no_helmet labels are ignored (D1 protocol).

| cause | errors | breakdown | proposed fix |
|---|---|---|---|
| small object | 6 | FN helmet 3, FP helmet 3 | Far workers' helmets are only a few pixels tall at 480 px input. Run the far half of the frame at a higher input size (tiling / SAHI-style slicing) or mount the camera lower or zoomed; add far-away workers to training. |
| occlusion | 26 | FP person 14, FP no_helmet 4, FN helmet 2, FN person 2, FP helmet 2, FN no_vest 1, FN vest 1 | Overlapping workers hide heads and torsos. Keep the last known PPE state through short occlusions (the tracker + EMA smoothing already do this for up to 1 s), use pose keypoints to place the head region (association method: pose, ppemon/pose.py), and add crowded frames to training. |
| look alike | 8 | FN helmet 5, FN vest 1, FP no_vest 1, FP no_helmet 1 | Caps, hoods, hair and orange or yellow clothes look like helmets or vests. Hard-negative mining: label these objects in more training frames (or add a 'cap' class), and require the vest's reflective stripes (a colour + texture check) before accepting a vest. |
| localisation | 286 | FP no_vest 70, FP person 58, FN no_vest 45, FN helmet 41, FP helmet 39, FP no_helmet 19, FN no_helmet 9, FN person 5 | The object is found but the box is offset or the wrong size, usually a cut-off or bent-over worker. Tighter labelling rules, more epochs, and judging PPE by the association rule (IoA) rather than exact box overlap make this harmless for alerts. |
| background | 66 | FP person 50, FP no_helmet 6, FP no_vest 6, FP helmet 4 | Rebar, planks and bags trigger weak boxes. They stay below the tracker's new-track threshold (0.50) and the 3 s timer, so they rarely reach an alert; hard-negative frames of empty site would cut them. |
| other | 19 | FN no_helmet 11, FN no_vest 5, FN person 2, FN vest 1 | Inspect individually; usually label noise or an unusual pose. Re-check the label, then add similar frames to training. |
| missed label | 53 | FP helmet 25, FP no_helmet 10, FP person 9, FP no_vest 5, FP vest 4 | Not a model error: a real helmet/vest/person the labeller skipped. Re-check the labels; these make measured precision look worse than it is. |

## Example cases

| # | image | error | cause | detail | leak-free frame |
|---|---|---|---|---|---|
| 1 | [frame_0019_idx000114_jpg…](figures/error_analysis/case_01_small_object.jpg) | FN helmet | small object | box 18 px tall (3.4% of frame) | yes |
| 2 | [frame_0051_idx000306_jpg…](figures/error_analysis/case_02_occlusion.jpg) | FP helmet | occlusion | inside two overlapping workers (score 0.83) | yes |
| 3 | [frame_0018_idx000108_jpg…](figures/error_analysis/case_03_occlusion.jpg) | FP person | occlusion | 33% covered by another worker (score 0.50) | yes |
| 4 | [frame_0053_idx000318_jpg…](figures/error_analysis/case_04_look_alike.jpg) | FP no_helmet | look alike | predicted no_helmet on a labelled helmet (score 0.45) | no |
| 5 | [frame_0025_idx000150_jpg…](figures/error_analysis/case_05_look_alike.jpg) | FN helmet | look alike | labelled helmet, predicted no_helmet | no |
| 6 | [frame_0054_idx000324_jpg…](figures/error_analysis/case_06_localisation.jpg) | FP no_helmet | localisation | no_helmet found but IoU only 0.49 (score 0.58) | yes |
| 7 | [frame_0021_idx000126_jpg…](figures/error_analysis/case_07_background.jpg) | FP person | background | person predicted on background clutter (score 0.40) | yes |
| 8 | [frame_0059_idx000354_jpg…](figures/error_analysis/case_08_other.jpg) | FN no_helmet | other | no box of any class produced | yes |
| 9 | [frame_0059_idx000354_jpg…](figures/error_analysis/case_09_lighting.jpg) | FN no_helmet | lighting | found on clean frame, lost after low light; recovered by enhance low light | yes |
| 10 | [frame_0052_idx000312_jpg…](figures/error_analysis/case_10_motion_blur.jpg) | FN no_helmet | motion blur | found on clean frame, lost after motion blur; recovered by unsharp | yes |
