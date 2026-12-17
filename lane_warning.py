"""Estimate and display the dashcam lane and crossing warnings on a saved video."""

import argparse
import json
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import cv2
import numpy as np

from auto_lanes import LaneEstimator
from baseline import vehicle_candidates
from compare_risk import VehicleTracker, hood_like
from evaluate_crossing import Confirmation, Divider, Selection, WarningHold, predict_crossing


ADJACENT_LANE_FRACTION = 0.5


class AutomaticWarning:
    """Score each box against the boundary estimated for its own frame."""

    def __init__(self, fps):
        self.fps = fps
        self.tracker = VehicleTracker(fps)
        self.confirmation = Confirmation(fps)
        self.hold = WarningHold(fps)
        self.histories = {"left": {}, "right": {}}
        self.displayed = None

    def update(self, candidates, lane, index, width):
        tracks = self.tracker.update(candidates, index)
        expired = index - self.tracker.history_frames - 1
        dividers = {}
        for side, history in self.histories.items():
            history.pop(expired, None)
            if lane is None or not lane.observed:
                history.clear()
            else:
                far, near = getattr(lane, side)
                divider = Divider(far, near, side)
                dividers[side] = history[index] = divider
        choices = self.crossing_choices(tracks, dividers, width) if dividers else []
        best = min(choices, key=lambda choice: (choice.crossing_seconds, choice.track_id), default=None)
        confirmed = self.confirmation.update(best)
        self.displayed = self.hold.update(confirmed, self.tracker.tracks, index)
        return self.displayed

    def crossing_choices(self, tracks, dividers, width):
        """Check that apparent inward motion persists on the current divider."""
        for track in tracks:
            if self.displayed is not None and track.id != self.displayed.track_id:
                continue
            box = track.observations[-1][1]
            left = dividers["left"].distance(box, width)
            right = dividers["right"].distance(box, width)
            if left is None or right is None:
                continue
            lane_width = -(left + right)
            side, outside = ("left", left) if left > right else ("right", right)
            if not 0 < outside <= ADJACENT_LANE_FRACTION * lane_width:
                continue
            divider = dividers[side]
            forecast = predict_crossing(
                track, divider, width, self.fps, divider_history=self.histories[side],
            )
            if forecast is not None and predict_crossing(track, divider, width, self.fps) is not None:
                yield Selection(track.id, tuple(box), forecast)


def annotate(frame, lane, warning):
    height, width = frame.shape[:2]
    if lane is None:
        lane_status = "Lane unavailable"
    else:
        lane_status = "Lane estimated" if lane.observed else "Lane estimate held"
        left = np.rint(lane.left).astype(np.int32)
        right = np.rint(lane.right).astype(np.int32)
        colour = (218, 205, 100) if lane.observed else (176, 166, 150)
        area = np.array([left[0], left[1], right[1], right[0]])
        painted = frame.copy()
        cv2.fillConvexPoly(painted, area, colour, cv2.LINE_AA)
        cv2.addWeighted(painted, 0.22, frame, 0.78, 0, dst=frame)
        for boundary in (left, right):
            cv2.line(frame, tuple(boundary[0]), tuple(boundary[1]), colour, 2, cv2.LINE_AA)

    accent = (55, 202, 255)
    warning_text = "No warning" if lane is not None and lane.observed else "Waiting for lane evidence"
    if warning is not None:
        warning_text = "Warning held" if warning.held else "Lane-crossing warning"
        if warning.box is not None:
            x1, y1, x2, y2 = map(round, warning.box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), accent, 3, cv2.LINE_AA)
        else:
            warning_text += " | track hidden"

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = min(width / 850, height / 480)
    scale = min(scale, 1.35)
    pad = max(4, round(scale * 13))
    panel_height = min(height, max(28, round(62 * scale)))
    panel_width = min(width, max(125, round(380 * scale)))
    cv2.rectangle(frame, (0, 0), (panel_width, panel_height), (25, 23, 20), cv2.FILLED)
    cv2.putText(frame, lane_status, (pad, round(panel_height * 0.39)),
                font, 0.60 * scale, (242, 241, 235), max(1, round(scale)), cv2.LINE_AA)
    cv2.putText(frame, warning_text, (pad, round(panel_height * 0.80)),
                font, 0.63 * scale, accent if warning is not None else (211, 212, 206),
                max(1, round(scale)), cv2.LINE_AA)


def check_paths(video, output, metrics):
    paths = [path.resolve() for path in (video, output, metrics) if path is not None]
    if len(set(paths)) != len(paths):
        raise ValueError("Input video, output video, and metrics must be distinct files.")
    if output.suffix.lower() != ".mp4":
        raise ValueError("Provide an .mp4 output path.")


def run(video, output, *, weights, device, pace, preview, metrics):
    from ultralytics import YOLO

    check_paths(video, output, metrics)
    output.parent.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video))
    counts = Counter()
    results = [] if metrics is not None else None
    lane_ms = total_ms = 0.0
    deadline_misses = 0
    max_ms = 0.0
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        ok, first = capture.read()
        if not ok or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot decode {video} at a valid source frame rate.")
        height, width = first.shape[:2]
        estimator = LaneEstimator(fps)
        warning_system = AutomaticWarning(fps)
        model = YOLO(weights)
        model.predict(first, conf=0.25, device=device, verbose=False)
        with TemporaryDirectory(prefix=".lane-warning-", dir=output.parent) as scratch:
            temporary_video = Path(scratch) / "video.mp4"
            writer = cv2.VideoWriter(
                str(temporary_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height),
            )
            if not writer.isOpened():
                writer.release()
                raise ValueError(f"Could not create the MP4 for {output}.")
            start = perf_counter()
            try:
                index = 0
                while True:
                    scheduled = start + index / fps
                    if (pace or preview) and (remaining := scheduled - perf_counter()) > 0:
                        sleep(remaining)
                    frame_start = perf_counter()
                    if index == 0:
                        frame = first
                    else:
                        ok, frame = capture.read()
                        if not ok:
                            break
                        if frame.shape != first.shape:
                            raise ValueError("Video dimensions changed during decoding.")
                    lane_start = perf_counter()
                    lane = estimator.update(frame)
                    lane_ms += (perf_counter() - lane_start) * 1000
                    detections = model.predict(frame, conf=0.25, device=device, verbose=False)[0]
                    candidates = [vehicle for vehicle in vehicle_candidates(detections)
                                  if not hood_like(vehicle, width, height)]
                    warning = warning_system.update(candidates, lane, index, width)
                    state = "unavailable" if lane is None else ("observed" if lane.observed else "held")
                    counts[state] += 1
                    counts["warning"] += warning is not None
                    if results is not None:
                        results.append({
                            "index": index,
                            "lane_state": state,
                            "left": lane.left if lane is not None else None,
                            "right": lane.right if lane is not None else None,
                            "warning": asdict(warning) if warning is not None else None,
                        })
                    annotate(frame, lane, warning)
                    writer.write(frame)
                    stop_preview = False
                    if preview:
                        cv2.imshow("Dashcam lane warning", frame)
                        stop_preview = (cv2.waitKey(1) & 0xFF) in (27, ord("q"))
                    frame_end = perf_counter()
                    elapsed_ms = (frame_end - frame_start) * 1000
                    total_ms += elapsed_ms
                    max_ms = max(max_ms, elapsed_ms)
                    if pace or preview:
                        deadline_misses += frame_end > scheduled + 1 / fps
                    index += 1
                    if stop_preview:
                        break
            finally:
                writer.release()
            temporary_video.replace(output)
    finally:
        capture.release()
        if preview:
            cv2.destroyAllWindows()

    frames = counts["observed"] + counts["held"] + counts["unavailable"]
    summary = {
        "frames": frames,
        "source_fps": fps,
        "lane_observed_frames": counts["observed"],
        "lane_held_frames": counts["held"],
        "lane_unavailable_frames": counts["unavailable"],
        "warning_frames": counts["warning"],
        "mean_lane_ms": round(lane_ms / frames, 2),
        "mean_processing_ms": round(total_ms / frames, 2),
        "max_processing_ms": round(max_ms, 2),
        "missed_frame_deadlines": deadline_misses if pace or preview else None,
    }
    if metrics is not None:
        metrics.parent.mkdir(parents=True, exist_ok=True)
        metrics.write_text(json.dumps({"summary": summary, "frames": results}, indent=2,
                                      allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pace", action="store_true", help="Feed frames at the source video rate.")
    parser.add_argument("--preview", action="store_true", help="Show the paced replay. Press Q to finish.")
    parser.add_argument("--metrics", type=Path, help="Save lane coverage, timings, and frame predictions.")
    args = parser.parse_args()
    try:
        run(args.video, args.output, weights=args.weights, device=args.device,
            pace=args.pace, preview=args.preview, metrics=args.metrics)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
