"""Compare centreline and motion-based vehicle selection on one labelled clip."""

import argparse
import json
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean

from baseline import (
    centreline_vehicle,
    draw_box,
    intersection_over_union,
    read_labels,
    validate_box,
    vehicle_candidates,
)
from results_dashboard import register_result


MATCH_IOU = 0.25
MAX_GAP_SECONDS = 0.25
HISTORY_SECONDS = 0.5
MIN_MOTION_SECONDS = 0.2
INWARD_WEIGHT = 2.0
GROWTH_WEIGHT = 0.5
CORRECT_IOU = 0.5
HOOD_MIN_WIDTH = 0.60
HOOD_MIN_TOP = 0.60
HOOD_MIN_BOTTOM = 0.95
METHODS = ("centreline", "motion")


@dataclass
class VehicleTrack:
    id: int
    observations: deque = field(default_factory=deque)

    def observe(self, frame_index, box, history_frames):
        self.observations.append((frame_index, box))
        while self.observations[0][0] < frame_index - history_frames:
            self.observations.popleft()

    def cues(self, image_width, fps):
        first_frame, first_box = self.observations[0]
        last_frame, last_box = self.observations[-1]
        distance = centre_distance(last_box, image_width)
        proximity = 1 - 2 * distance
        seconds = (last_frame - first_frame) / fps
        inward = growth = 0.0
        if seconds >= MIN_MOTION_SECONDS:
            inward = (centre_distance(first_box, image_width) - distance) / seconds
            previous_height = first_box[3] - first_box[1]
            height = last_box[3] - last_box[1]
            growth = math.log(height / previous_height) / seconds
        return {
            "proximity": proximity,
            "inward": min(1.0, max(0.0, inward)),
            "growth": min(1.0, max(0.0, growth)),
        }


def centre_distance(box, image_width):
    return abs((box[0] + box[2]) / 2 / image_width - 0.5)


class VehicleTracker:
    def __init__(self, fps):
        self.fps = fps
        self.max_gap_frames = max(1, round(MAX_GAP_SECONDS * fps))
        self.history_frames = max(1, round(HISTORY_SECONDS * fps))
        self.tracks = {}
        self.next_id = 1

    def update(self, detections, frame_index):
        self.tracks = {
            track_id: track
            for track_id, track in self.tracks.items()
            if frame_index - track.observations[-1][0] <= self.max_gap_frames
        }
        matches = []
        for track_id, track in self.tracks.items():
            previous_box = track.observations[-1][1]
            for index, detection in enumerate(detections):
                iou = intersection_over_union(detection["box"], previous_box)
                if iou >= MATCH_IOU:
                    matches.append((-iou, track_id, index))

        assigned_tracks = set()
        assignment = {}
        for _, track_id, index in sorted(matches):
            if track_id not in assigned_tracks and index not in assignment:
                assignment[index] = self.tracks[track_id]
                assigned_tracks.add(track_id)

        current_tracks = []
        for index, detection in enumerate(detections):
            track = assignment.get(index)
            if track is None:
                track = VehicleTrack(self.next_id)
                self.tracks[track.id] = track
                self.next_id += 1
            track.observe(frame_index, detection["box"], self.history_frames)
            current_tracks.append(track)
        return current_tracks

    def choose_vehicle(self, detections, frame_index, image_width):
        tracks = self.update(detections, frame_index)
        ranked = []
        for detection, track in zip(detections, tracks):
            cues = track.cues(image_width, self.fps)
            score = cues["proximity"] + INWARD_WEIGHT * cues["inward"] + GROWTH_WEIGHT * cues["growth"]
            ranked.append({**detection, "track_id": track.id, "score": score, "cues": cues})
        return max(ranked, key=lambda item: (item["score"], item["confidence"]), default=None)


def read_video_labels(path):
    frames = {}
    for image, box in read_labels(path).items():
        index = Path(image).stem.rsplit("_", 1)[-1]
        if not index.isascii() or not index.isdecimal():
            raise ValueError(f"Label name must end in a zero-based frame number: {image}")
        frame_index = int(index)
        if frame_index in frames:
            raise ValueError(f"Multiple labels use frame {frame_index}. Pass labels from one clip.")
        frames[frame_index] = (image, box)
    if not frames:
        raise ValueError("Add at least one labelled frame.")
    return frames


def hood_like(detection, image_width, image_height):
    x1, y1, x2, y2 = detection["box"]
    return (
        x2 - x1 >= HOOD_MIN_WIDTH * image_width
        and y1 >= HOOD_MIN_TOP * image_height
        and y2 >= HOOD_MIN_BOTTOM * image_height
    )


def best_candidate_iou(detections, target):
    return max(
        (intersection_over_union(candidate["box"], target) for candidate in detections),
        default=0.0,
    )


def score_frame(frame, frame_index, target, method, prediction, output):
    import cv2

    preview = frame.copy()
    if prediction is not None:
        caption = f"Prediction: {prediction['class']}"
        if method == "motion":
            caption += f" #{prediction['track_id']}"
        draw_box(preview, prediction["box"], caption, (0, 115, 255))
    draw_box(preview, target, "Ground truth", (40, 220, 40), ground_truth=True)
    overlay = f"overlays/{frame_index:06d}-{method}.jpg"
    if not cv2.imwrite(str(output / overlay), preview):
        raise OSError(f"Could not write {overlay}.")
    iou = intersection_over_union(prediction["box"] if prediction else None, target)
    return {"iou": iou, "prediction": prediction, "overlay": overlay}


def summarize(frames, method):
    correct = [frame for frame in frames if frame[method]["iou"] > CORRECT_IOU]
    return {
        "mean_iou": mean(frame[method]["iou"] for frame in frames),
        "accuracy_iou_gt_0_5": len(correct) / len(frames),
        "correct_count": len(correct),
        "first_correct_frame": correct[0]["frame_index"] if correct else None,
        "first_correct_seconds": correct[0]["time_seconds"] if correct else None,
    }


def compare(args):
    import cv2
    from ultralytics import YOLO

    if not 0 < args.confidence <= 1:
        raise ValueError("--confidence must be greater than 0 and at most 1.")
    labels = read_video_labels(args.labels)
    model = YOLO(args.weights)
    video = cv2.VideoCapture(str(args.video))
    frames = []
    try:
        if not video.isOpened():
            raise ValueError(f"Could not open video: {args.video}")
        fps = video.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("The video must have a valid frame rate.")
        (args.output / "overlays").mkdir(parents=True, exist_ok=True)
        tracker = VehicleTracker(fps)
        frame_index = 0
        while True:
            ok, frame = video.read()
            if not ok:
                break
            result = model.predict(frame, conf=args.confidence, device=args.device, verbose=False)[0]
            image_height, image_width = frame.shape[:2]
            raw_detections = vehicle_candidates(result)
            hood_candidates = [
                hood_like(detection, image_width, image_height)
                for detection in raw_detections
            ]
            detections = raw_detections
            if args.hood_filter:
                detections = [
                    detection
                    for detection, is_hood in zip(raw_detections, hood_candidates)
                    if not is_hood
                ]
            motion = tracker.choose_vehicle(detections, frame_index, image_width)
            if frame_index in labels:
                image, target = labels[frame_index]
                validate_box(target, frame, image)
                centreline = centreline_vehicle(detections, image_width)
                scores = {}
                for method, prediction in (("centreline", centreline), ("motion", motion)):
                    scored = score_frame(frame, frame_index, target, method, prediction, args.output)
                    scored["hood_like_selection"] = (
                        prediction is not None and hood_like(prediction, image_width, image_height)
                    )
                    scores[method] = scored
                frames.append({
                    "frame_index": frame_index,
                    "time_seconds": frame_index / fps,
                    "ground_truth": target,
                    "raw_best_candidate_iou": best_candidate_iou(raw_detections, target),
                    "best_candidate_iou": best_candidate_iou(detections, target),
                    "hood_like_candidate_count": sum(hood_candidates),
                    **scores,
                })
            frame_index += 1
        missing = sorted(index for index in labels if index >= frame_index)
        if missing:
            raise ValueError(f"Video stopped before labelled frames: {missing}")
    finally:
        video.release()

    report = {
        "clip": args.video.stem,
        "fps": fps,
        "video_frame_count": frame_index,
        "settings": {
            "weights": args.weights,
            "confidence_threshold": args.confidence,
            "device": args.device,
            "match_iou": MATCH_IOU,
            "max_gap_seconds": MAX_GAP_SECONDS,
            "history_seconds": HISTORY_SECONDS,
            "min_motion_seconds": MIN_MOTION_SECONDS,
            "inward_weight": INWARD_WEIGHT,
            "growth_weight": GROWTH_WEIGHT,
            "hood_filter": args.hood_filter,
            "hood_min_width_fraction": HOOD_MIN_WIDTH,
            "hood_min_top_fraction": HOOD_MIN_TOP,
            "hood_min_bottom_fraction": HOOD_MIN_BOTTOM,
        },
        "summary": {method: summarize(frames, method) for method in METHODS},
        "frames": frames,
    }
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for method, metrics in report["summary"].items():
        print(f"{method}: mean IoU {metrics['mean_iou']:.3f}, "
              f"{metrics['correct_count']}/{len(frames)} above {CORRECT_IOU:.2f}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path, help="One box per labelled frame, using zero-based filenames")
    parser.add_argument("--output", type=Path, default=Path("results/comparison"))
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--hood-filter", action="store_true", help="Apply the same near-bottom, wide-box filter to both methods")
    args = parser.parse_args()
    try:
        compare(args)
        dashboard = register_result(args.output / "metrics.json")
        print(f"Dashboard: {dashboard}")
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
