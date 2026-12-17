"""Register evaluation results in the project's local dashboard."""

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DASHBOARD = PROJECT_ROOT / "results" / "dashboard.html"
TEMPLATE = PROJECT_ROOT / "dashboard.html"
METHODS = ("centreline", "motion")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def overlay_view(frame, folder, dashboard_dir):
    path = folder / frame["overlay"]
    try:
        relative = Path(os.path.relpath(path, dashboard_dir)).as_posix()
        href = quote(relative, safe="/")
    except ValueError:
        # On Windows a results folder may live on another volume.
        href = path.resolve().as_uri()
    return {"iou": frame["iou"], "overlay": href}


def clip_view(path, dashboard_dir, label):
    report = read_json(path)
    if "summary" not in report:
        return {
            "label": label,
            "summary": {"centreline": {
                "mean_iou": report["mean_iou"],
                "accuracy_iou_gt_0_5": report["accuracy_iou_gt_0_5"],
            }},
            "frames": [
                {
                    "label": Path(frame["image"]).name,
                    "centreline": overlay_view(frame, path.parent, dashboard_dir),
                }
                for frame in report["frames"]
            ],
        }

    return {
        "label": report["clip"],
        "fps": report["fps"],
        "video_frame_count": report["video_frame_count"],
        "summary": report["summary"],
        "frames": [
            {
                "frame_index": frame["frame_index"],
                "time_seconds": frame["time_seconds"],
                **{
                    method: overlay_view(frame[method], path.parent, dashboard_dir)
                    for method in METHODS
                },
            }
            for frame in report["frames"]
        ],
    }


def run_view(path, dashboard_dir, label):
    name = label or path.parent.name
    if path.name != "summary.json":
        return {"label": name, "clips": [clip_view(path, dashboard_dir, name)]}

    report = read_json(path)
    return {
        "label": name,
        "summary": {
            method: {
                "mean_iou": report["summary"][method]["mean_iou"],
                "accuracy_iou_gt_0_5": report["summary"][method]["success_rate"],
            }
            for method in METHODS
        },
        "clips": [
            clip_view(path.parent / clip["id"] / "metrics.json", dashboard_dir, clip["id"])
            for clip in report["clips"]
        ],
    }


def write_page(path, page):
    temporary = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".html", delete=False,
    )
    temp_path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(page)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def register_result(report, dashboard=DEFAULT_DASHBOARD, *, label=None):
    """Refresh the master page, replacing the run if its report path already exists."""
    report = report.resolve()
    dashboard = dashboard.resolve()
    dashboard.parent.mkdir(parents=True, exist_ok=True)
    template = TEMPLATE.read_text(encoding="utf-8")
    view = run_view(report, dashboard.parent, label)
    database = dashboard.with_suffix(".sqlite3")
    try:
        with closing(sqlite3.connect(database, timeout=30)) as connection, connection:
            # Serialize registration and HTML publication when evaluations finish together.
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY, report TEXT UNIQUE, view TEXT NOT NULL)"
            )
            existing = connection.execute("SELECT view FROM runs WHERE report = ?", (str(report),)).fetchone()
            if label is None and existing is not None:
                view["label"] = json.loads(existing[0])["label"]
            connection.execute("DELETE FROM runs WHERE report = ?", (str(report),))
            payload = json.dumps(view, allow_nan=False)
            connection.execute("INSERT INTO runs(report, view) VALUES (?, ?)", (str(report), payload))
            views = [json.loads(row[0]) for row in connection.execute("SELECT view FROM runs ORDER BY id")]
            # Escape less-than signs in filenames before interpolating them into HTML.
            runs = json.dumps({"runs": views}, allow_nan=False).replace("<", r"\u003c")
            page = template.replace("__COMPARISON_DATA__", runs, 1)
            write_page(dashboard, page)
    except sqlite3.Error as error:
        raise OSError(f"Could not update dashboard at {dashboard}: {error}") from error
    return dashboard
