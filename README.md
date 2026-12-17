# Dashcam Risk Localization

A CPS 843 project comparing centreline and motion-based ranking for finding cut-in vehicles in dashcam footage. On six held-out clips, tracked motion increased correct selections from 90 to 136 out of 288 labelled frames. The project also includes an automatic lane-crossing warning.

## Setup

From the repository root, run these commands with Python 3.12 and your own dashcam video.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python lane_warning.py path/to/dashcam.mp4 --output results/annotated.mp4
```

Try the included image with `python baseline.py evaluate --labels sample/labels.json`. YOLO weights download on first use.

[Evaluation and data setup](reproduction/README.md)
