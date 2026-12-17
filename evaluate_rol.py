"""Evaluate a development or test split with one video and label file per clip."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from compare_risk import CORRECT_IOU, METHODS, compare
from results_dashboard import register_result


SPLITS = ("development", "test")
OUTCOMES = ("success", "wrong_rank", "filtered_target", "no_yolo_candidate")


def read_manifest(path, split):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    clips = manifest.get("clips") if isinstance(manifest, dict) else None
    if not isinstance(clips, list) or not clips:
        raise ValueError("Manifest must contain a non-empty clips list.")

    selected = []
    seen_ids = set()
    seen_videos = set()
    for clip in clips:
        if not isinstance(clip, dict):
            raise ValueError("Each manifest clip must be an object.")
        clip_id = clip.get("id")
        if not isinstance(clip_id, str) or not clip_id or clip_id in {".", ".."} or any(
            character in clip_id for character in ("/", "\\", "\x00")
        ):
            raise ValueError("Each clip id must be a single directory name.")
        if clip_id in seen_ids:
            raise ValueError(f"Duplicate clip id: {clip_id}")
        seen_ids.add(clip_id)
        if clip.get("split") not in SPLITS:
            raise ValueError(f"Choose a development or test split for {clip_id}.")
        entry = clip.get("lane_entry_frame")
        if entry is not None and (type(entry) is not int or entry < 0):
            raise ValueError(f"Lane-entry frame for {clip_id} must be null or a non-negative integer.")
        paths = {}
        for key in ("video", "labels"):
            relative = clip.get(key)
            if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
                raise ValueError(f"Provide a relative {key} path for {clip_id}.")
            paths[key] = (path.parent / relative).resolve()
        if paths["video"] in seen_videos:
            raise ValueError(f"Video appears more than once in the manifest: {paths['video']}")
        seen_videos.add(paths["video"])
        if clip["split"] == split:
            for file in paths.values():
                if not file.is_file():
                    raise ValueError(f"File not found for {clip_id}: {file}")
            selected.append({**clip, **paths})
    if not selected:
        raise ValueError(f"No clips are assigned to {split}.")
    return selected


def outcome(frame, method):
    if frame[method]["iou"] > CORRECT_IOU:
        return "success"
    if frame["best_candidate_iou"] > CORRECT_IOU:
        return "wrong_rank"
    if frame["raw_best_candidate_iou"] > CORRECT_IOU:
        return "filtered_target"
    return "no_yolo_candidate"


def summarize_frames(frames, method):
    counts = Counter(outcome(frame, method) for frame in frames)
    return {
        "mean_iou": mean(frame[method]["iou"] for frame in frames),
        "success_rate": counts["success"] / len(frames),
        "counts": {key: counts[key] for key in OUTCOMES},
        "hood_like_selections": sum(frame[method]["hood_like_selection"] for frame in frames),
    }


def selection_timing(first, entry, fps):
    lead = None
    if first is None:
        status = "never_selected"
    elif entry is None:
        status = "lane_entry_not_set"
    elif first > entry:
        status = "after_lane_entry"
    else:
        status = "before_or_on_lane_entry"
        lead = entry - first
    return {
        "first_correct_frame": first,
        "status": status,
        "lead_frames": lead,
        "lead_seconds": lead / fps if lead is not None else None,
    }


def evaluate(args):
    reports = []
    all_frames = []
    for clip in read_manifest(args.manifest, args.split):
        clip_id = clip["id"]
        report = compare(argparse.Namespace(
            video=clip["video"], labels=clip["labels"], output=args.output / clip_id,
            hood_filter=args.hood_filter, weights=args.weights, device=args.device,
            confidence=args.confidence,
        ))
        entry = clip.get("lane_entry_frame")
        if entry is not None and entry >= report["video_frame_count"]:
            raise ValueError(f"Lane-entry frame for {clip_id} is outside its video.")
        frames = report["frames"]
        reports.append({
            "id": clip_id,
            "frame_count": len(frames),
            "fps": report["fps"],
            "lane_entry_frame": entry,
            "metrics": f"{clip_id}/metrics.json",
            "summary": {
                method: {
                    **summarize_frames(frames, method),
                    **selection_timing(report["summary"][method]["first_correct_frame"], entry, report["fps"]),
                }
                for method in METHODS
            },
        })
        all_frames.extend(frames)

    summary = {
        "split": args.split,
        "manifest": str(args.manifest),
        "settings": {
            "weights": args.weights,
            "device": args.device,
            "confidence_threshold": args.confidence,
            "hood_filter": args.hood_filter,
            "correct_iou_strictly_above": CORRECT_IOU,
        },
        "clip_count": len(reports),
        "frame_count": len(all_frames),
        "summary": {method: summarize_frames(all_frames, method) for method in METHODS},
        "clips": reports,
    }
    path = args.output / "summary.json"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{args.split}: {len(reports)} clips, {len(all_frames)} labelled frames")
    for method, result in summary["summary"].items():
        print(f"{method}: mean IoU {result['mean_iou']:.3f}, {result['counts']}")
    print(f"Summary: {path}")
    dashboard = register_result(path)
    print(f"Dashboard: {dashboard}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hood-filter", action="store_true", help="Apply the same hood filter to both methods")
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()
    try:
        evaluate(args)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
