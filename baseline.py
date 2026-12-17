"""Run a single-frame risk-object localization baseline for the DRAMA pilot."""

import argparse
import json
import math
from os.path import relpath
from pathlib import Path
from statistics import mean

from results_dashboard import register_result


VEHICLE_CLASSES = {"car", "bus", "truck", "motorcycle"}


def read_labels(path):
    labels = json.loads(path.read_text())
    if not isinstance(labels, dict):
        raise ValueError(f"{path} must map image paths to [x1, y1, x2, y2] boxes.")
    return labels


def read_image(path):
    import cv2

    if not path.is_file():
        raise ValueError(f"Image not found: {path}")
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"OpenCV could not read {path}")
    return image


def validate_box(box, image, name):
    height, width = image.shape[:2]
    if (
        not isinstance(box, list)
        or len(box) != 4
        or not all(type(value) in (int, float) and math.isfinite(value) for value in box)
        or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)
    ):
        raise ValueError(f"Invalid [x1, y1, x2, y2] label for {name} ({width}×{height}).")


def label(args):
    import cv2

    labels = read_labels(args.labels) if args.labels.exists() else {}
    args.labels.parent.mkdir(parents=True, exist_ok=True)
    for path in args.images:
        image = read_image(path)
        scale = min(1.0, 1100 / image.shape[1], 750 / image.shape[0])
        preview = cv2.resize(image, None, fx=scale, fy=scale)
        window = f"Label risk object: {path.name}"
        try:
            x, y, width, height = cv2.selectROI(window, preview, showCrosshair=True, fromCenter=False)
        finally:
            cv2.destroyAllWindows()
        if not width or not height:
            print(f"Skipped {path}")
            continue
        scale_x = image.shape[1] / preview.shape[1]
        scale_y = image.shape[0] / preview.shape[0]
        box = [
            round(x * scale_x), round(y * scale_y),
            round((x + width) * scale_x), round((y + height) * scale_y),
        ]
        validate_box(box, image, path.name)
        key = relpath(path.resolve(), args.labels.parent.resolve())
        labels[key] = box
        args.labels.write_text(json.dumps(labels, indent=2) + "\n")
        print(f"Saved {key}: {box}")


def intersection_over_union(prediction, target):
    if prediction is None:
        return 0.0
    px1, py1, px2, py2 = prediction
    tx1, ty1, tx2, ty2 = target
    overlap_width = max(0, min(px2, tx2) - max(px1, tx1))
    overlap_height = max(0, min(py2, ty2) - max(py1, ty1))
    intersection = overlap_width * overlap_height
    union = (px2 - px1) * (py2 - py1) + (tx2 - tx1) * (ty2 - ty1) - intersection
    return intersection / union


def vehicle_candidates(result):
    candidates = []
    for x1, y1, x2, y2, confidence, class_id in result.boxes.data.cpu().tolist():
        name = result.names[int(class_id)]
        if name in VEHICLE_CLASSES and x1 < x2 and y1 < y2:
            candidates.append({"box": [x1, y1, x2, y2], "confidence": confidence, "class": name})
    return candidates


def centreline_vehicle(candidates, image_width):
    return min(
        candidates,
        key=lambda candidate: (
            abs((candidate["box"][0] + candidate["box"][2]) / 2 - image_width / 2),
            -candidate["confidence"],
        ),
        default=None,
    )


def choose_vehicle(result, image_width):
    return centreline_vehicle(vehicle_candidates(result), image_width)


def draw_box(image, box, caption, color, *, ground_truth=False):
    import cv2

    x1, y1, x2, y2 = map(round, box)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 1 if ground_truth else 3)
    caption_y = max(17, y1 - 6) if ground_truth else min(image.shape[0] - 4, y2 + 18)
    cv2.putText(image, caption, (x1, caption_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def evaluate(args):
    import cv2
    from ultralytics import YOLO

    labels = read_labels(args.labels)
    if not labels:
        raise ValueError(f"Add at least one labeled frame to {args.labels}.")
    if not 0 < args.confidence <= 1:
        raise ValueError("--confidence must be greater than 0 and at most 1.")

    model = YOLO(args.weights)
    args.output.mkdir(parents=True, exist_ok=True)
    frames = []
    for index, (name, target) in enumerate(sorted(labels.items()), start=1):
        path = args.labels.parent / name
        image = read_image(path)
        validate_box(target, image, name)
        result = model.predict(image, conf=args.confidence, device=args.device, verbose=False)[0]
        prediction = choose_vehicle(result, image.shape[1])
        iou = intersection_over_union(prediction["box"] if prediction else None, target)
        if prediction:
            draw_box(image, prediction["box"], f"Prediction: {prediction['class']}", (0, 115, 255))
        draw_box(image, target, "Ground truth", (40, 220, 40), ground_truth=True)
        cv2.putText(image, f"IoU: {iou:.3f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        overlay = args.output / f"{index:03d}-{path.stem}.jpg"
        if not cv2.imwrite(str(overlay), image):
            raise ValueError(f"Could not save {overlay}")
        frames.append({
            "image": name, "ground_truth": target, "prediction": prediction,
            "iou": iou, "overlay": overlay.name,
        })
        print(f"{name}: IoU {iou:.3f}" + ("" if prediction else " (no vehicle detected)"))
    summary = {
        "weights": args.weights,
        "confidence_threshold": args.confidence,
        "device": args.device,
        "frame_count": len(frames),
        "mean_iou": mean(frame["iou"] for frame in frames),
        "accuracy_iou_gt_0_5": mean(frame["iou"] > 0.5 for frame in frames),
        "frames": frames,
    }
    output = args.output / "metrics.json"
    output.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Mean IoU: {summary['mean_iou']:.3f}")
    print(f"Accuracy (IoU > 0.5): {summary['accuracy_iou_gt_0_5']:.1%}")
    print(f"Saved metrics to {output}")
    dashboard = register_result(output)
    print(f"Dashboard: {dashboard}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)

    label_command = commands.add_parser("label", help="Draw one ground-truth box per image")
    label_command.add_argument("images", nargs="+", type=Path)
    label_command.add_argument("--labels", type=Path, default=Path("data/labels.json"))
    label_command.set_defaults(run=label)

    eval_command = commands.add_parser("evaluate", help="Write labeled previews and IoU metrics")
    eval_command.add_argument("--labels", type=Path, default=Path("data/labels.json"))
    eval_command.add_argument("--output", type=Path, default=Path("results"))
    eval_command.add_argument("--weights", default="yolo11n.pt")
    eval_command.add_argument("--device", default="cpu")
    eval_command.add_argument("--confidence", type=float, default=0.25)
    eval_command.set_defaults(run=evaluate)

    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
