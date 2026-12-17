"""Compare image-centre motion ranking with a manually marked lane-crossing cue."""

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

from baseline import intersection_over_union, validate_box, vehicle_candidates
from compare_risk import CORRECT_IOU, VehicleTracker, hood_like, read_video_labels


HORIZON_SECONDS = 1.0
MIN_HISTORY_SECONDS = 0.20
MIN_INWARD_SPEED = 0.025  # Image widths per second.
CONFIRMATION_SECONDS = 0.10
WARNING_HOLD_SECONDS = 0.75
METHODS = ("motion_selection", "motion_alert", "crossing_alert", "held_crossing_alert")


@dataclass(frozen=True)
class Divider:
    """A marked lane boundary. Positive distance is outside the ego lane."""

    far: tuple[float, float]
    near: tuple[float, float]
    outside: str

    def __post_init__(self):
        if self.outside not in ("left", "right") or self.near[1] <= self.far[1]:
            raise ValueError("Specify the outside side and two points from far to near.")

    def distance(self, box, width):
        x1, _, x2, bottom = box
        if bottom < self.far[1] or bottom > self.near[1]:
            return None
        u = (bottom - self.far[1]) / (self.near[1] - self.far[1])
        boundary_x = self.far[0] + u * (self.near[0] - self.far[0])
        direction = 1 if self.outside == "right" else -1
        return direction * ((x1 + x2) / 2 - boundary_x) / width


@dataclass(frozen=True)
class Selection:
    track_id: int
    box: tuple[float, float, float, float]
    crossing_seconds: float | None = None


@dataclass(frozen=True)
class DisplayedWarning:
    track_id: int
    box: tuple[float, float, float, float] | None
    crossing_seconds: float | None
    held: bool


class WarningHold:
    """Keep displaying a confirmed warning without carrying forward a stale box."""

    def __init__(self, fps):
        self.hold_frames = math.floor(WARNING_HOLD_SECONDS * fps)
        self.last_confirmation = None

    def update(self, confirmed, tracks, index):
        if confirmed is not None:
            self.last_confirmation = (index, confirmed.track_id)
            return DisplayedWarning(confirmed.track_id, confirmed.box, confirmed.crossing_seconds, held=False)
        if self.last_confirmation is None:
            return None

        last_frame, track_id = self.last_confirmation
        if index - last_frame > self.hold_frames:
            self.last_confirmation = None
            return None

        track = tracks.get(track_id)
        box = None
        if track is not None and track.observations[-1][0] == index:
            box = tuple(track.observations[-1][1])
        return DisplayedWarning(track_id, box, None, held=True)


def predict_crossing(track, divider, width, fps, *, divider_history=None):
    """Fit inward movement from past observations in the marked image region."""
    last_frame, last_box = track.observations[-1]
    distance = divider.distance(last_box, width)
    if distance is None or distance <= 0:
        return None
    samples = []
    for frame, box in reversed(track.observations):
        observed_divider = divider if divider_history is None else divider_history.get(frame)
        if observed_divider is None:
            break
        observed = observed_divider.distance(box, width)
        if observed is None:
            break
        samples.append(((frame - last_frame) / fps, observed))
    if not samples or -samples[-1][0] < MIN_HISTORY_SECONDS:
        return None

    centre_t = mean(t for t, _ in samples)
    centre_d = mean(d for _, d in samples)
    covariance = sum((t - centre_t) * (d - centre_d) for t, d in samples)
    variance = sum((t - centre_t) ** 2 for t, _ in samples)
    inward_speed = -covariance / variance
    if inward_speed < MIN_INWARD_SPEED:
        return None
    crossing_seconds = distance / inward_speed
    return crossing_seconds if crossing_seconds <= HORIZON_SECONDS else None


class Confirmation:
    """Emit alerts after the same track has been selected continuously."""

    def __init__(self, fps):
        self.frames_required = math.ceil(CONFIRMATION_SECONDS * fps) + 1
        self.track_id = None
        self.frames = 0

    def update(self, choice):
        track_id = choice.track_id if choice else None
        if track_id is None:
            self.track_id = None
            self.frames = 0
            return None
        self.frames = self.frames + 1 if track_id == self.track_id else 1
        self.track_id = track_id
        return choice if self.frames >= self.frames_required else None


def select_crossing(tracks, index, divider, width, fps, *, divider_history=None):
    candidates = []
    for track in tracks:
        frame, box = track.observations[-1]
        if frame == index:
            crossing_seconds = predict_crossing(
                track, divider, width, fps, divider_history=divider_history,
            )
            if crossing_seconds is not None:
                candidates.append(Selection(track.id, tuple(box), crossing_seconds))
    return min(candidates, key=lambda choice: (choice.crossing_seconds, choice.track_id), default=None)


def evaluate_clip(clip, manifest_dir, model, device):
    import cv2

    divider = Divider(**clip["divider"])
    labels = read_video_labels(manifest_dir / clip["labels"]) if clip.get("labels") else {}
    entry = clip.get("entry_frame")
    entry_range = clip.get("entry_range")
    start, stop = clip["scored_frames"]
    if start < 0 or stop < start:
        raise ValueError(f"Invalid scored frame range for {clip['id']}")
    if entry is None and (labels or entry_range is not None):
        raise ValueError(f"Negative clip {clip['id']} cannot have target labels or an entry range.")
    if entry is not None and (not labels or not start < entry <= stop or
                              entry_range is None or not start <= entry_range[0] <= entry <= entry_range[1] <= stop):
        raise ValueError(f"Positive clip {clip['id']} requires labels and a bracket inside its scored range.")

    capture = cv2.VideoCapture(str(manifest_dir / clip["video"]))
    frames = []
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot open video for {clip['id']}")
        tracker = VehicleTracker(fps)
        confirm_motion, confirm_crossing = Confirmation(fps), Confirmation(fps)
        hold_warning = WarningHold(fps)
        for index in range(stop + 1):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Video ended before frame {index} of {clip['id']}")
            height, width = frame.shape[:2]
            detection_result = model.predict(frame, conf=0.25, device=device, verbose=False)[0]
            detections = [
                det for det in vehicle_candidates(detection_result)
                if not hood_like(det, width, height)
            ]
            raw = tracker.choose_vehicle(detections, index, width)
            motion = Selection(raw["track_id"], tuple(raw["box"])) if raw else None
            distance = divider.distance(motion.box, width) if motion else None
            eligible_motion = (
                motion if distance is not None and distance > 0 and
                raw["cues"]["inward"] >= MIN_INWARD_SPEED else None
            )
            crossing = select_crossing(tracker.tracks.values(), index, divider, width, fps)
            confirmed = confirm_crossing.update(crossing)
            held = hold_warning.update(confirmed, tracker.tracks, index)
            selected = (motion, confirm_motion.update(eligible_motion), confirmed, held)
            if index >= start:
                labelled = labels.get(index)
                target = labelled[1] if labelled else None
                if labelled:
                    validate_box(target, frame, labelled[0])
                frames.append({
                    "index": index,
                    "target": target,
                    "best_candidate_iou": max(
                        (intersection_over_union(det["box"], target) for det in detections),
                        default=0.0,
                    ) if target else None,
                    **{method: asdict(choice) if choice else None
                       for method, choice in zip(METHODS, selected)},
                })
    finally:
        capture.release()

    if entry is not None and not any(frame["target"] for frame in frames if frame["index"] < entry):
        raise ValueError(f"No pre-entry target labels inside the scored range for {clip['id']}")
    return {
        "id": clip["id"],
        "split": clip["split"],
        "entry_frame": entry,
        "entry_range": entry_range,
        "fps": fps,
        "pre_entry_labelled_frames": sum(
            frame["target"] is not None and frame["index"] < entry for frame in frames
        ) if entry is not None else None,
        "pre_entry_frames_with_matching_candidate": sum(
            frame["best_candidate_iou"] is not None and frame["best_candidate_iou"] > CORRECT_IOU
            and frame["index"] < entry for frame in frames
        ) if entry is not None else None,
        "summary": {method: summarize(frames, method, entry, entry_range, fps) for method in METHODS},
        "frames": frames,
    }


def summarize(frames, method, entry, entry_range, fps):
    active = [frame for frame in frames if frame[method]]
    localised = [frame for frame in active if frame[method]["box"] is not None]
    matched = [
        frame["index"] for frame in localised if frame["target"] and
        intersection_over_union(frame[method]["box"], frame["target"]) > CORRECT_IOU
    ]
    first = matched[0] if matched else None
    episodes = 0
    prior_track = None
    for frame in frames:
        track = frame[method]["track_id"] if frame[method] else None
        episodes += track is not None and track != prior_track
        prior_track = track
    return {
        "active_frames": len(active),
        "active_seconds": len(active) / fps,
        "localised_frames": len(localised),
        "matched_frames": len(matched),
        "episodes": episodes,
        "first_correct_frame": first,
        "lead_seconds": (entry - first) / fps if first is not None else None,
        "lead_range_seconds": [(boundary - first) / fps for boundary in entry_range]
        if first is not None else None,
    }


def aggregate(clips):
    positive = [clip for clip in clips if clip["entry_frame"] is not None]
    negative = [clip for clip in clips if clip["entry_frame"] is None]
    summary = {}
    for method in METHODS:
        result = [clip["summary"][method] for clip in positive]
        leads = [row["lead_seconds"] for row in result if row["lead_seconds"] is not None and row["lead_seconds"] > 0]
        summary[method] = {
            "early_positive_clips": len(leads),
            "before_entry_bracket_clips": sum(
                row["lead_range_seconds"] is not None and row["lead_range_seconds"][0] > 0 for row in result
            ),
            "positive_clips": len(positive),
            "mean_early_lead_seconds": mean(leads) if leads else None,
            "negative_clips_with_activation": sum(clip["summary"][method]["active_frames"] > 0 for clip in negative),
            "negative_clips": len(negative),
            "negative_episodes": sum(clip["summary"][method]["episodes"] for clip in negative),
            "negative_active_frames": sum(clip["summary"][method]["active_frames"] for clip in negative),
            "negative_active_seconds": sum(clip["summary"][method]["active_seconds"] for clip in negative),
            "negative_scored_frames": sum(len(clip["frames"]) for clip in negative),
        }
    return summary


def main():
    from ultralytics import YOLO

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", choices=("development", "test"), required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    clips = [clip for clip in manifest["clips"] if clip["split"] == args.split]
    if not clips or len({clip["id"] for clip in clips}) != len(clips):
        parser.error("Provide a non-empty split with unique clip IDs.")
    model = YOLO(args.weights)
    runs = []
    for clip in clips:
        result = evaluate_clip(clip, args.manifest.parent, model, args.device)
        runs.append(result)
        print(clip["id"], json.dumps(result["summary"]), flush=True)
    summary = aggregate(runs)
    args.output.write_text(json.dumps({
        "split": args.split,
        "settings": {
            "horizon_seconds": HORIZON_SECONDS,
            "min_history_seconds": MIN_HISTORY_SECONDS,
            "min_inward_image_widths_per_second": MIN_INWARD_SPEED,
            "confirmation_seconds": CONFIRMATION_SECONDS,
            "warning_hold_seconds": WARNING_HOLD_SECONDS,
            "yolo_confidence": 0.25,
            "hood_filter": True,
            "device": args.device,
            "strict_iou_threshold": CORRECT_IOU,
        },
        "summary": summary,
        "clips": runs,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
