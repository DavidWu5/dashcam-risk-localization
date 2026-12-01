# Dashcam Risk Localization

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
