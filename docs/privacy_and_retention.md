# Privacy, data retention and access policy

Applies to every installation of the PPE compliance monitor.

## What is stored

| Data | Stored? | Where | Kept for |
|---|---|---|---|
| Raw camera video | **No.** Frames are processed in memory and discarded. | — | — |
| Alert record (time, camera, zone, track ID, violation type, duration) | Yes | `outputs/alerts.db` on the site PC | 30 days (`storage.retention_days`) |
| Alert snapshot (one JPEG per alert) | Yes, **faces blurred before writing** | `outputs/snapshots/` on the site PC | 30 days, deleted together with its record |
| Annotated demo video | Only when `--out` is passed, for testing and the course demo. It must not be used in production. | local only | deleted after the demo |

Track IDs are temporary numbers that reset each run. They are not linked to names, badges or HR records.

## How faces are protected

`ppemon/privacy.py` blurs two kinds of region on the copy of the frame that is saved:

1. The head area of every detected person. This works from behind and at a distance.
2. Any frontal face found by OpenCV's Haar detector. This catches people the PPE model missed.

Blurring is pixelate-then-Gaussian, so it cannot be reversed. No unblurred image is written to disk at any point.

## Retention

- Records and snapshots older than `retention_days` (default 30) are deleted automatically. This happens on each `scripts/run.py` start and each dashboard load (`AlertStore.purge`).
- 30 days covers a monthly safety review and the reporting window for a site incident. Keeping data longer adds surveillance risk without improving safety.
- If an alert is part of an injury investigation, the safety officer exports that one snapshot to the incident file. It then falls under the contractor's incident-records policy, not this system.

## Who can see what

| Role | Access |
|---|---|
| Site safety officer | Dashboard on the site PC (localhost only); can confirm or reject alerts |
| Site manager | Weekly aggregate counts only (alerts per zone per day), no snapshots |
| Workers / worker representative | Can see the aggregate counts and this policy; can ask to see snapshots of themselves |
| HR / management off-site | **No access.** Alerts are not used for pay, discipline or performance reviews. |
| Students / developers | Test data only (recreated campus scenes with consent) |

- The dashboard binds to `127.0.0.1`, so it is not reachable from the network.
- The site PC uses a separate Windows account for the safety officer.
- The site's internet link is never used. Nothing is uploaded.

## Model training off site

The deployed system never sends footage anywhere. Training is a separate, one-off step:

- **What left the laptop:** to train the second detector (RT-DETR) on a free Google Colab GPU, the team uploaded `colab/colab_bundle.zip`. It holds the labelled training, validation and test frames (still images from the site video, faces not blurred), their label files and the YOLOv8s weights. No video and no alert data were uploaded.
- **Why:** RT-DETR training is unstable on this laptop's CPU and would take about 5 hours; on a Colab GPU it takes under an hour.
- **Clean-up:** the Colab session is deleted after training (Runtime > Disconnect and delete runtime), which removes the uploaded files from Google's machine.
- **On a real site:** this step needs the contractor's written approval, or training on a department GPU instead, because the frames show identifiable workers.
