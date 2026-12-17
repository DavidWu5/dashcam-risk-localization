# Dashcam Risk Localization

CPS843 Group 113 (Arthur Zeng and David Wu).

A computer vision project inspired by [DRAMA](https://arxiv.org/abs/2209.10767v2). The current baseline uses pretrained YOLO11n to select the vehicle closest to the image centreline and scores its box against a manual label.

## Run the baseline

From the repo folder, set up Python 3.12 and install the dependencies.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data/frames
```

## Try the included sample

```sh
python baseline.py evaluate --labels sample/labels.json
```

The sample is a cropped and resized road photo by Etha with a manually labeled vehicle. [Photo source and CC0 license](https://commons.wikimedia.org/wiki/File:Car_driving_along_a_road_surrounded_by_trees.jpg)

## Use your own footage

Save a dashcam still as `data/frames/frame.jpg`. If you have the shared MKV and FFmpeg, you can extract a frame using the command below.

```sh
ffmpeg -ss 8 -i data/test_footage.mkv -frames:v 1 data/frames/frame.jpg
```

Run the label command, draw a box around the target vehicle, and press Enter. Then run evaluation.

```sh
python baseline.py label data/frames/frame.jpg
python baseline.py evaluate
```

YOLO weights download on the first evaluation if needed. The annotated image and `metrics.json` appear in `results/`.

## Compare motion-based risk localisation

Use a video and a JSON label file with one box per annotated frame. Use a zero-based frame number at the end of each label's image name, such as `clip_005.jpg`. A single run processes one clip and uses the same YOLO detections for both methods.

```sh
python compare_risk.py --video data/clip.mp4 --labels data/clip-labels.json
```

Open the master dashboard at `results/dashboard.html`. The localisation evaluators refresh that page. Use the run, clip, and frame selectors to explore results. Rerun with the same output directory to update the existing entry. The metrics JSON and annotated images stay in each run’s output directory.

For a development or test split, create a manifest with one object per clip. Paths are relative to the manifest. Use a zero-based lane-entry frame or `null` when timing is unavailable.

```json
{
  "clips": [
    {"id": "clip-a", "video": "clip-a.mp4", "labels": "clip-a.json", "split": "development", "lane_entry_frame": 42},
    {"id": "clip-b", "video": "clip-b.mp4", "labels": "clip-b.json", "split": "test", "lane_entry_frame": 51}
  ]
}
```

```sh
python evaluate_rol.py --manifest data/manifest.json --split development --output results/development
python evaluate_rol.py --manifest data/manifest.json --split test --output results/test --hood-filter
```

The split summary distinguishes YOLO misses, ranking errors, and cases where the optional shared hood filter removed the last matching candidate. Record any filter settings using development clips before running the test split.

### Held-out ROL comparison

The frozen test screened 169 ROL Validation clips and retained six distinct same-direction cut-ins with positive publisher tracks, excluding a duplicate of `131_M`. [reproduction/heldout-six-clip.json](reproduction/heldout-six-clip.json) records the verified event IDs, publisher Drive IDs and SHA-256 hashes, target track IDs, visual lane-entry ranges, and evaluation windows. Publisher videos, feature files, and box arrays stay with the [ROL dataset download](https://github.com/monjurulkarim/ROL_Dataset#download).

| Clip | ROL internal ID | Target track | Lane entry (range) | Evaluation window | Labels |
| --- | --- | ---: | ---: | ---: | ---: |
| `GN_0012_0016` | `GN_0012_0016` | 14 | 49 (42-57) | 9-69 | 54 |
| `WNm_0017_0025` | `WNm_0017_0025` | 8 | 32 (27-38) | 0-52 | 43 |
| `G_55` | `G_55` | 47 | 56 (50-63) | 16-76 | 30 |
| `GN_0553_0557` | `GN_0553_0557` | 1 | 60 (54-65) | 20-80 | 61 |
| `mmk_134` | `0RJPQ_97dcs_002296` | 44 | 74 (68-80) | 34-94 | 39 |
| `monjurul5866` | `monjurul5866` | 3 | 49 (42-56) | 9-69 | 61 |

All six clips are 20 fps at 1080x720. Download the corresponding Validation `.mp4` and `.npz` files, verify the SHA-256 hashes, and save them under `data/heldout-six-clip/sources/` with the clip ID as the filename. Copy `reproduction/heldout-six-clip.json` to `data/heldout-six-clip/manifest.json`.

The label files map `{clip_id}_{frame:03d}.jpg` to native-pixel `[x1, y1, x2, y2]` boxes. Build them from the publisher ROL feature files with this script, using the zero-based `detection` axis and the target track row.

```sh
python - <<'PY'
import json
from pathlib import Path

import numpy as np

root = Path("data/heldout-six-clip")
manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
for clip in manifest["clips"]:
    detections = np.load(root / clip["rol_features"])["detection"]
    start, stop = clip["evaluation_window"]
    track_id = clip["source_track_ids"][0]
    labels = {}
    for frame in range(start, stop + 1):
        matches = detections[frame][detections[frame][:, 0] == track_id]
        if len(matches):
            labels[f"{clip['id']}_{frame:03d}.jpg"] = matches[0, 1:5].tolist()
    path = root / clip["labels"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(labels, indent=2) + "\n", encoding="utf-8")
PY
```

Run the held-out split with the frozen CPU settings.

```sh
python evaluate_rol.py \
  --manifest data/heldout-six-clip/manifest.json \
  --split test \
  --output results/expanded-heldout-filtered \
  --hood-filter \
  --weights yolo11n.pt \
  --device cpu \
  --confidence 0.25
```

The reference run scores 288 labelled frames and reports centreline `90/288` correct frames with mean IoU `0.309`, and motion `136/288` with mean IoU `0.452`. These results cover a retrospective, hand-screened positive subset with visually estimated lane entry. Use the development split for any change to filter settings or ranking parameters before rerunning this test.

## Evaluate lane-crossing warnings

The lane-crossing pilot uses one manually marked divider per clip. Mark two native-image pixel points on the divider from far to near, and set `outside` to the side away from the dashcam lane. Use an inclusive zero-based frame range for scoring. For a cut-in, provide the target box labels, an estimated lane-entry frame, and a visual uncertainty bracket. For an adjacent-lane control, use `null` for both entry fields and omit the labels.

```json
{
  "clips": [
    {
      "id": "clip-a",
      "split": "test",
      "video": "clip-a.mp4",
      "labels": "clip-a.json",
      "scored_frames": [22, 52],
      "entry_frame": 42,
      "entry_range": [39, 45],
      "divider": {"far": [570, 290], "near": [870, 610], "outside": "right"}
    }
  ]
}
```

```sh
python evaluate_crossing.py data/crossing-manifest.json results/crossing-test.json --weights yolo11n.pt --split test
```

The evaluator compares the current motion ranking, a version that only alerts when its chosen outside vehicle moves inward, and the lane-crossing score. Both alert rules require the same track to qualify continuously for 0.10 s. The JSON records the first correct match, signed lead time, the entry uncertainty range, and episode counts and total alert display time on adjacent-lane controls. It also compares the immediate crossing alert with a 0.75 s hold after its last confirmed frame. During a hold, a box is shown only for a current detection of the confirmed track. The lane-crossing score uses a fixed image-space divider and assumes the track's recent motion continues. Run this pilot separately from the localisation dashboard.

## Run automatic lane warnings on a video

```sh
.venv/bin/python lane_warning.py data/dashcam.mp4 \
  --output results/automatic-lane-warning.mp4 \
  --metrics results/automatic-lane-warning.json --pace
```

This mode estimates both sides of the dashcam vehicle's lane from road-marking evidence. It checks both boundaries at multiple heights before accepting large changes and smooths the overlay over time. A brief held estimate can keep the overlay visible when evidence drops out. A warning requires fresh lane observations and a vehicle within half the estimated lane width outside either boundary. Both forecasts must predict entry within one second, using either each frame's boundary or the current boundary held fixed. A confirmed warning follows its original track while the warning is visible, including for up to 0.75 s after its last confirmation.

Use `--preview` to show the paced replay in a desktop window. Press Q or Escape to finish the recording early. Without `--pace` or `--preview`, the program processes the clip as fast as available and saves the MP4 at the source frame rate. The optional JSON records availability, warnings, and timing. The MP4 contains annotated frames without source audio.

This prototype assumes a forward-facing dashcam with enough visible painted lane to fit two boundaries. Closely spaced markings, junctions, tight curves, and road edges can produce poor estimates. The existing manually marked evaluation mode provides repeatable comparisons with fixed geometry.
