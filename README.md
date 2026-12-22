# Robotic Fish: Vision-Based Obstacle Tracking and Avoidance

A student robotics project: a host computer receives camera frames from an
ESP32-CAM, detects objects with a YOLOv8n model, turns the detections into a
steering angle with an artificial potential field (APF) rule, adds an
MPU6050 heading correction (PD control), and sends the angle over Wi-Fi to
an ESP32 that drives an MG995 servo (the fish tail).

Please read the limitations before using this: the live controller and the
paper describe different pipelines (see "What is actually in the code").

## What is actually in the code

- `robo2.py` — the live controller. It fetches frames from the camera's
  `/capture` URL, runs YOLO (`models/best.pt`, image size 320, confidence
  0.35, detection every 7th frame), computes the APF steering force,
  combines it with the IMU yaw correction, smooths the angle
  (alpha = 0.35, clamped to 60–120°), and sends it to the servo ESP32.
  It also logs `experiment_log.csv` and `experiment_output.mp4`.
  **It does not include the HPNN image-enhancement step.**
- `firmware/hardware/hardware.ino` — ESP32 sketch for the servo + MPU6050
  side: it serves `/servo?angle=...` and streams yaw over UDP port 5005.
  There is no ESP32-CAM camera firmware in this repo; the camera is assumed
  to already serve frames at the capture URL.
- `notebooks/Robotics.ipynb` — the Colab notebook used for YOLO training and
  experiments. The HPNN-guided adaptive image enhancement (AIE) exists only
  here, in the last two cells, as a video-file pipeline. It needs trained
  HPNN weights (`hpnn_yolo_guided.pth`) that are **not in this repo**, and
  its file paths point to the author's Google Drive / Colab folders, so it
  will not run as-is.

Control parameters in `robo2.py`: Kp = 0.6, Kd = 0.25 (derivative is the
per-loop error change, not divided by time), base steering gain 45,
repulsion gain 8, area threshold 0.12, servo update interval 0.12 s.
Duplicate detections whose centers are under 50 px apart horizontally are
dropped.

## Detection model and dataset

YOLOv8n trained for 7 classes: fish, jellyfish, penguin, puffin, shark,
starfish, stingray (`configs/data.yaml`). The bundled dataset has 638
labelled images: 448 train / 127 validation / 63 test (about 70/20/10),
with mixed image sizes (mostly 768×1024). Training settings are in
`results/args.yaml` (200 epochs, image size 1024×768, batch 8, seed 42).

Verified numbers from the saved artifacts:

| Source | Precision | Recall | mAP@50 | mAP@50–95 |
| --- | ---: | ---: | ---: | ---: |
| `results/results.csv`, epoch 200 (validation) | 0.779 | 0.673 | 0.744 | 0.449 |
| Notebook test-set evaluation (63 images) | 0.798 | 0.681 | 0.764 | 0.507 |

The paper in `docs/robotics_paper.pdf` reports different numbers
(mAP@50 0.733, mAP@50–95 0.456, recall about 0.71, about 5 FPS,
380–500 ms latency). Those could not be reproduced from the artifacts in
this repo, and no experiment log is included, so treat the runtime and
obstacle-avoidance figures as paper-reported only.

## Run the controller

```sh
python -m pip install -r requirements.txt
python robo2.py
```

Set your own device addresses first — the defaults are the author's old
local-network addresses. Example (PowerShell):

```powershell
$env:ESP32_IP = "192.168.1.50"                          # servo/IMU ESP32
$env:ESP32_CAPTURE_URL = "http://192.168.1.51/capture"  # ESP32-CAM
# Optional: $env:YOLO_WEIGHTS = "path\to\custom.pt"
python robo2.py
```

Before flashing `firmware/hardware/hardware.ino`, copy
`firmware/hardware/secrets.example.h` to `firmware/hardware/secrets.h`
(user-supplied, git-ignored) and fill in your own Wi-Fi name, Wi-Fi
password, and laptop IP there — never commit real credentials. The sketch
also needs the MPU6050_light and ESP32Servo Arduino libraries.

Configuration tests (no hardware or model loading):

```sh
python -m unittest discover -s tests -v
```

## Repository structure

```text
.
├── robo2.py                    # live controller (camera → YOLO → APF + IMU → servo)
├── firmware/hardware/hardware.ino  # ESP32 servo + MPU6050 sketch
├── firmware/hardware/secrets.example.h  # template; copy to secrets.h (git-ignored)
├── notebooks/Robotics.ipynb    # training + HPNN/AIE experiments (Colab paths)
├── configs/data.yaml           # YOLO dataset config (7 classes)
├── dataset/                    # 638 images + YOLO labels (train/valid/test)
├── models/best.pt              # trained YOLOv8n weights used by robo2.py
├── models/last.pt              # final-epoch weights, kept alongside best.pt
├── results/                    # training curves, confusion matrices, results.csv
├── docs/robotics_paper.pdf     # project paper
├── tests/test_config.py        # controller configuration tests
└── requirements.txt
```

Note: `dataset/` (about 70 MB of images) and `models/best.pt` are committed
directly to Git. Consider Git LFS or a release asset if the repo keeps
growing.

## Limitations

- HPNN/AIE enhancement is not in the live controller, and its trained
  weights are not included, so the paper's full pipeline cannot be run from
  this repo alone.
- No ESP32-CAM firmware is included.
- Paper runtime/avoidance results have no supporting logs in the repo;
  experiments were indoor tests with artificial barriers.
- The detector is trained on 7 sea-animal classes, not on generic
  obstacles; anything outside those classes is invisible to the steering.
- Requirements are unpinned, and the notebook also needs pandas, seaborn,
  and matplotlib, which are not in `requirements.txt`.
- No license file yet — ask the authors before reusing.

## Authors

Abdul Azhar Jamesh, Deepak Prabhu, Pranesh M, Sandhiya D, Akhil VM —
Amrita School of Artificial Intelligence, Amrita Vishwa Vidyapeetham.
(As listed in the paper in `docs/robotics_paper.pdf`.)
