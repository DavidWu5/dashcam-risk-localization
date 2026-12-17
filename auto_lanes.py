"""Automatic ego-lane boundary estimation from road-marking evidence.

The estimator uses only OpenCV and NumPy.  It looks for bright, thin road paint
in the lower part of the frame, scores coherent left/right line pairs, and
reports both boundaries at a common far and near row.  The common far row is
derived from each candidate pair's vanishing point rather than being fixed to
one camera mounting or horizon height.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import cv2
import numpy as np


Point = Tuple[float, float]
Boundary = Tuple[Point, Point]


@dataclass(frozen=True)
class LaneEstimate:
    """Ego-lane boundaries in native input pixel coordinates.

    Each boundary is ``(far_point, near_point)``.  The left and right
    boundaries share the same far and near y coordinates.
    """

    left: Boundary
    right: Boundary
    observed: bool


@dataclass(frozen=True)
class _LineState:
    # Near x is a fraction of image width. Slope is the change in normalized x
    # per unit change in normalized y.
    left_near: float
    left_slope: float
    right_near: float
    right_slope: float


class LaneEstimator:
    """Stateful ego-lane estimator for a forward-facing dashcam stream."""

    _NEAR_Y = 0.94
    _SAMPLE_TOP_Y = 0.22
    _MIN_HORIZON_Y = 0.20
    _MAX_HORIZON_Y = 0.80
    _HORIZON_MARGIN = 0.025
    _FAR_ROW_MARGIN = 0.06
    _MIN_FAR_Y = 0.30
    _MIN_FAR_NEAR_SPAN = 0.09
    _MAX_COAST_SECONDS = 0.60
    _SMOOTHING_TAU_SECONDS = 0.23
    _MIN_NEAR_WIDTH = 0.24
    _MAX_NEAR_WIDTH = 0.86
    _MIN_LINE_SCORE = 0.20
    _MIN_PAIR_PAINT = 0.22
    _MIN_PAIR_GEOMETRY = 0.30
    _WORK_WIDTH = 640
    _ROW_SAMPLES = 80
    _TOP_LINES_PER_SIDE = 72

    def __init__(self, fps: float):
        try:
            rate = float(fps)
        except (TypeError, ValueError):
            rate = 30.0
        self.fps = rate if math.isfinite(rate) and rate > 0.0 else 30.0

        self._frame_index = -1
        self._last_observed_frame = -1
        self._state: Optional[_LineState] = None
        self._pending_state: Optional[_LineState] = None
        self._pending_count = 0
        self._orig_w = 0
        self._orig_h = 0

        # Coarse global scan grid in normalized image coordinates.  A second
        # local refinement pass recovers sub-grid alignment around the winner.
        self._left_near_grid = np.arange(0.02, 0.561, 0.022, dtype=np.float64)
        self._right_near_grid = np.arange(0.44, 0.981, 0.022, dtype=np.float64)
        self._slope_grid = np.arange(0.14, 3.61, 0.07, dtype=np.float64)
        self._sample_y = np.linspace(
            self._SAMPLE_TOP_Y, self._NEAR_Y, self._ROW_SAMPLES, dtype=np.float64
        )

        # Valid suffix starts for ranking single lines.  A line is useful when
        # it has coherent paint evidence over a suffix ending at the near row;
        # the part above its vanishing point is intentionally ignored.
        self._suffix_start_max_y = self._NEAR_Y - 0.12

    def update(self, frame: np.ndarray) -> Optional[LaneEstimate]:
        """Process one frame and return the current ego-lane estimate."""

        self._frame_index += 1

        prepared = self._prepare_frame(frame)
        if prepared is None:
            return self._coast_or_expire()

        work_w, work_h, orig_w, orig_h, paint = prepared
        self._orig_w = orig_w
        self._orig_h = orig_h
        detected = self._detect_state(paint, work_w, work_h)

        if detected is None:
            return self._coast_or_expire()

        state_to_accept, was_rejected = self._validate_against_history(detected)
        if was_rejected or state_to_accept is None:
            return self._coast_or_expire()

        self._accept_state(state_to_accept)
        return self._estimate_from_state(self._state, observed=True, orig_w=orig_w, orig_h=orig_h)

    # ------------------------------------------------------------------
    # Frame preparation and road-paint evidence
    # ------------------------------------------------------------------

    def _prepare_frame(
        self, frame: np.ndarray
    ) -> Optional[Tuple[int, int, int, int, np.ndarray]]:
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return None

        image = frame
        if image.dtype != np.uint8:
            image = np.asarray(image, dtype=np.float32)
            if image.size and float(np.nanmax(image)) <= 1.0:
                image = image * 255.0
            image = np.clip(np.nan_to_num(image), 0.0, 255.0).astype(np.uint8)

        if image.ndim == 2:
            bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 1:
            bgr = cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
        elif image.shape[2] == 4:
            bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        elif image.shape[2] == 3:
            bgr = image
        else:
            return None

        orig_h, orig_w = bgr.shape[:2]
        if orig_h < 32 or orig_w < 32:
            return None

        if orig_w > self._WORK_WIDTH:
            scale = self._WORK_WIDTH / float(orig_w)
            work_w = self._WORK_WIDTH
            work_h = max(32, int(round(orig_h * scale)))
            small = cv2.resize(bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
        else:
            small = bgr
            work_h, work_w = small.shape[:2]

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        y_crop = max(0, int(round(0.14 * work_h)))
        smooth = cv2.GaussianBlur(gray[y_crop:], (3, 3), 0).astype(np.float32)

        # A thin road marking is brighter than the asphalt on BOTH horizontal
        # sides.  The opposite-side maximum rejects step edges of large bright
        # vehicles while retaining paint stripes at two widths.
        ridge = self._horizontal_ridge(smooth, 4)
        np.maximum(ridge, self._horizontal_ridge(smooth, 9), out=ridge)

        y_start_abs = max(0, int(round(self._SAMPLE_TOP_Y * work_h)))
        y_end_abs = min(work_h, int(round(0.985 * work_h)) + 1)
        y_start = max(0, y_start_abs - y_crop)
        y_end = min(smooth.shape[0], y_end_abs - y_crop)
        if y_end - y_start < 12:
            return None

        # Most ridge responses are near zero; the upper percentile scales the
        # weak positive responses without letting bright outliers set the bar.
        p95 = float(np.percentile(ridge[y_start:y_end][::2, ::2], 95.0))
        low = float(np.clip(0.22 * p95, 2.0, 6.0))
        high = float(np.clip(1.7 * p95, 20.0, 46.0))
        if high <= low + 8.0:
            high = low + 18.0

        evidence = np.zeros((work_h, work_w), dtype=np.float32)
        cropped_evidence = np.clip((ridge[y_start:y_end] - low) / (high - low), 0.0, 1.0)
        evidence[y_start_abs : y_start_abs + cropped_evidence.shape[0]] = cropped_evidence

        # A small horizontal dilation tolerates slight line curvature, blur,
        # and one-pixel quantization when sampling scan lines.
        kernel_width = 5 if work_w >= 480 else 3
        paint = cv2.dilate(
            evidence, np.ones((1, kernel_width), dtype=np.uint8), anchor=(kernel_width // 2, 0)
        )

        return work_w, work_h, orig_w, orig_h, paint

    @staticmethod
    def _horizontal_ridge(values: np.ndarray, offset: int) -> np.ndarray:
        left = np.empty_like(values)
        right = np.empty_like(values)
        left[:, offset:] = values[:, :-offset]
        left[:, :offset] = values[:, :offset]
        right[:, :-offset] = values[:, offset:]
        right[:, -offset:] = values[:, -offset:]
        return values - np.maximum(left, right)

    # ------------------------------------------------------------------
    # Candidate line generation and pair scoring
    # ------------------------------------------------------------------

    def _detect_state(self, paint: np.ndarray, work_w: int, work_h: int) -> Optional[_LineState]:
        ys = np.clip(np.rint(self._sample_y * work_h).astype(np.int32), 0, work_h - 1)

        left_near, left_slope, left_vals = self._line_evidence(
            paint, work_w, ys, self._left_near_grid, -self._slope_grid
        )
        right_near, right_slope, right_vals = self._line_evidence(
            paint, work_w, ys, self._right_near_grid, self._slope_grid
        )
        if left_near.size == 0 or right_near.size == 0:
            return None

        left_keep = self._select_top_candidates(left_vals, len(ys))
        right_keep = self._select_top_candidates(right_vals, len(ys))
        if left_keep.size == 0 or right_keep.size == 0:
            return None

        ln = left_near[left_keep]
        ls = left_slope[left_keep]
        lv = left_vals[left_keep]
        rn = right_near[right_keep]
        rs = right_slope[right_keep]
        rv = right_vals[right_keep]

        best = self._best_pair(ln, ls, lv, rn, rs, rv, ys, work_h)
        if best is None:
            return None

        coarse_state = best[0]
        refined = self._refine_state(coarse_state, paint, work_w, work_h, ys)
        return refined if refined is not None else coarse_state

    def _line_evidence(
        self,
        paint: np.ndarray,
        work_w: int,
        ys: np.ndarray,
        near_grid: np.ndarray,
        slope_grid: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # All combinations of near-row x and normalized slope.
        near_vals, slope_vals = np.meshgrid(near_grid, slope_grid, indexing="ij")
        near_vals = near_vals.reshape(-1)
        slope_vals = slope_vals.reshape(-1)

        dy = self._sample_y[None, :] - self._NEAR_Y
        x_frac = near_vals[:, None] + slope_vals[:, None] * dy
        x_px = np.rint(x_frac * work_w).astype(np.int32)

        valid = (x_px >= 0) & (x_px < work_w)
        safe_x = np.clip(x_px, 0, work_w - 1)
        vals = paint[ys[None, :], safe_x].astype(np.float32)
        vals[~valid] = 0.0
        return near_vals, slope_vals, vals

    def _select_top_candidates(self, vals: np.ndarray, row_count: int) -> np.ndarray:
        # Score each candidate line by its best plausible visible suffix.  This
        # makes a low horizon and a high horizon compete on equal terms: rows
        # above the candidate's vanishing point do not dilute its evidence.
        y = self._sample_y
        valid_starts = (y >= self._MIN_HORIZON_Y + self._HORIZON_MARGIN) & (
            y <= self._suffix_start_max_y
        )
        starts = np.flatnonzero(valid_starts)
        if starts.size == 0:
            return np.empty(0, dtype=np.int32)

        # Reverse cumulative sums turn every suffix into an O(1) lookup.
        suffix_v = np.cumsum(vals[:, ::-1], axis=1, dtype=np.float32)[:, ::-1]
        suffix_hit = np.cumsum((vals > 0.20)[:, ::-1], axis=1, dtype=np.float32)[:, ::-1]
        suffix_strong = np.cumsum((vals > 0.45)[:, ::-1], axis=1, dtype=np.float32)[:, ::-1]
        counts = (row_count - starts).astype(np.float32)
        counts = np.maximum(counts, 1.0)

        mean_v = suffix_v[:, starts] / counts[None, :]
        hit = suffix_hit[:, starts] / counts[None, :]
        strong = suffix_strong[:, starts] / counts[None, :]
        scores = (
            0.55 * mean_v
            + 0.25 * np.clip(hit / 0.55, 0.0, 1.0)
            + 0.20 * np.clip(strong / 0.35, 0.0, 1.0)
        )
        best_scores = scores.max(axis=1)

        count = min(self._TOP_LINES_PER_SIDE, best_scores.size)
        keep = np.argpartition(best_scores, -count)[-count:]
        # Ensure deterministic, descending score order.  Pair evaluation uses
        # vectorized broadcasts, so ordering mainly aids reproducibility.
        order = np.argsort(best_scores[keep])[::-1]
        return keep[order].astype(np.int32)

    def _pair_geometry(
        self, ln: np.ndarray, ls: np.ndarray, rn: np.ndarray, rs: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Validate pairs and return (valid, y_v, x_v, near_width, geometry_score)."""

        denom = ls - rs
        y_v = self._NEAR_Y + (rn - ln) / denom
        x_v = ln + ls * (y_v - self._NEAR_Y)
        near_width = rn - ln
        center_near = 0.5 * (ln + rn)

        valid = (
            (denom < -1e-6)
            & (near_width >= self._MIN_NEAR_WIDTH)
            & (near_width <= self._MAX_NEAR_WIDTH)
            & (center_near >= 0.24)
            & (center_near <= 0.80)
            & (y_v >= self._MIN_HORIZON_Y)
            & (y_v <= self._MAX_HORIZON_Y)
            & (y_v <= self._NEAR_Y - 0.10)
            & (x_v >= 0.20)
            & (x_v <= 0.84)
        )

        center_prior = np.exp(-((center_near - 0.50) / 0.30) ** 2)
        vp_x_prior = np.exp(-((x_v - 0.50) / 0.32) ** 2)
        center_vp_consistency = np.exp(-(((center_near - x_v) / 0.16) ** 2))
        width_score = np.exp(-((near_width - 0.50) / 0.22) ** 2)
        horizon_score = np.exp(-((y_v - 0.50) / 0.50) ** 2)
        sym = np.abs(np.abs(ls) - np.abs(rs)) / np.maximum(np.abs(ls) + np.abs(rs), 1e-6)
        sym_score = np.exp(-(sym / 0.48) ** 2)

        geometry = (
            0.18 * center_prior
            + 0.18 * vp_x_prior
            + 0.20 * center_vp_consistency
            + 0.14 * width_score
            + 0.10 * horizon_score
            + 0.15 * sym_score
            + 0.05
        )
        geometry = np.clip(geometry, 0.0, 1.0)
        return valid, y_v, x_v, near_width, geometry

    def _best_pair(
        self,
        ln: np.ndarray,
        ls: np.ndarray,
        lv: np.ndarray,
        rn: np.ndarray,
        rs: np.ndarray,
        rv: np.ndarray,
        ys: np.ndarray,
        work_h: int,
    ) -> Optional[Tuple[_LineState, float]]:
        nl = ln.size
        nr = rn.size
        if nl == 0 or nr == 0:
            return None

        l_pref_v = np.empty((nl, self._ROW_SAMPLES + 1), dtype=np.float32)
        r_pref_v = np.empty((nr, self._ROW_SAMPLES + 1), dtype=np.float32)
        l_pref_hit = np.empty_like(l_pref_v)
        r_pref_hit = np.empty_like(r_pref_v)
        l_pref_strong = np.empty_like(l_pref_v)
        r_pref_strong = np.empty_like(r_pref_v)
        l_pref_v[:, 0] = 0.0
        r_pref_v[:, 0] = 0.0
        l_pref_hit[:, 0] = 0.0
        r_pref_hit[:, 0] = 0.0
        l_pref_strong[:, 0] = 0.0
        r_pref_strong[:, 0] = 0.0
        np.cumsum(lv, axis=1, dtype=np.float32, out=l_pref_v[:, 1:])
        np.cumsum(rv, axis=1, dtype=np.float32, out=r_pref_v[:, 1:])
        np.cumsum(lv > 0.20, axis=1, dtype=np.float32, out=l_pref_hit[:, 1:])
        np.cumsum(rv > 0.20, axis=1, dtype=np.float32, out=r_pref_hit[:, 1:])
        np.cumsum(lv > 0.45, axis=1, dtype=np.float32, out=l_pref_strong[:, 1:])
        np.cumsum(rv > 0.45, axis=1, dtype=np.float32, out=r_pref_strong[:, 1:])

        li = np.repeat(np.arange(nl), nr)
        ri = np.tile(np.arange(nr), nl)

        valid, y_v, _x_v, _near_width, geometry = self._pair_geometry(
            ln[li], ls[li], rn[ri], rs[ri]
        )
        candidate_mask = valid & (geometry >= self._MIN_PAIR_GEOMETRY)
        if not np.any(candidate_mask):
            return None

        sel = np.flatnonzero(candidate_mask)
        li = li[sel]
        ri = ri[sel]
        y_v = y_v[sel]
        geometry = geometry[sel]

        y_frac = ys.astype(np.float64) / float(work_h)
        suffix_start_y = np.maximum(y_v + self._HORIZON_MARGIN, self._SAMPLE_TOP_Y)
        start_rows = np.searchsorted(y_frac, suffix_start_y, side="left")
        start_rows = np.clip(start_rows, 0, self._ROW_SAMPLES - 1)
        row_counts = self._ROW_SAMPLES - start_rows

        suffix_valid = row_counts >= 8
        if not np.any(suffix_valid):
            return None

        sel = np.flatnonzero(suffix_valid)
        li = li[sel]
        ri = ri[sel]
        start_rows = start_rows[sel]
        row_counts = row_counts[sel]
        geometry = geometry[sel]
        l_near = ln[li]
        l_slope = ls[li]
        r_near = rn[ri]
        r_slope = rs[ri]
        lv_sel = lv[li]
        rv_sel = rv[ri]

        counts = row_counts.astype(np.float32)
        l_mean = (l_pref_v[li, self._ROW_SAMPLES] - l_pref_v[li, start_rows]) / counts
        r_mean = (r_pref_v[ri, self._ROW_SAMPLES] - r_pref_v[ri, start_rows]) / counts
        l_hit = (l_pref_hit[li, self._ROW_SAMPLES] - l_pref_hit[li, start_rows]) / counts
        r_hit = (r_pref_hit[ri, self._ROW_SAMPLES] - r_pref_hit[ri, start_rows]) / counts
        l_strong = (l_pref_strong[li, self._ROW_SAMPLES] - l_pref_strong[li, start_rows]) / counts
        r_strong = (r_pref_strong[ri, self._ROW_SAMPLES] - r_pref_strong[ri, start_rows]) / counts

        l_score = (
            0.55 * l_mean
            + 0.25 * np.clip(l_hit / 0.55, 0.0, 1.0)
            + 0.20 * np.clip(l_strong / 0.35, 0.0, 1.0)
        )
        r_score = (
            0.55 * r_mean
            + 0.25 * np.clip(r_hit / 0.55, 0.0, 1.0)
            + 0.20 * np.clip(r_strong / 0.35, 0.0, 1.0)
        )

        pair_paint = 0.45 * 0.5 * (l_score + r_score) + 0.55 * np.minimum(l_score, r_score)
        paint_ok = (
            (np.minimum(l_score, r_score) >= self._MIN_LINE_SCORE)
            & (pair_paint >= self._MIN_PAIR_PAINT)
        )
        if not np.any(paint_ok):
            return None

        scores = 0.68 * pair_paint + 0.32 * geometry

        # A moderate proximity bonus keeps tracking stable but is weak enough
        # for a well-supported new pair to take over after a lane transition.
        if self._state is not None and self._last_observed_frame >= 0:
            age_sec = self._age_seconds()
            if age_sec <= self._MAX_COAST_SECONDS:
                diff = self._state_diff(
                    self._state,
                    np.asarray(l_near, dtype=np.float64),
                    np.asarray(l_slope, dtype=np.float64),
                    np.asarray(r_near, dtype=np.float64),
                    np.asarray(r_slope, dtype=np.float64),
                )
                freshness = math.exp(-age_sec / 0.30)
                scores = scores + 0.16 * freshness * np.exp(-((diff / 0.075) ** 2))

        scores = np.where(paint_ok, scores, -1.0)
        best_idx = int(np.argmax(scores))
        if scores[best_idx] < 0.0:
            return None

        state = _LineState(
            left_near=float(l_near[best_idx]),
            left_slope=float(l_slope[best_idx]),
            right_near=float(r_near[best_idx]),
            right_slope=float(r_slope[best_idx]),
        )
        return state, float(scores[best_idx])

    # ------------------------------------------------------------------
    # Local refinement
    # ------------------------------------------------------------------

    def _refine_state(
        self,
        state: _LineState,
        paint: np.ndarray,
        work_w: int,
        work_h: int,
        ys: np.ndarray,
    ) -> Optional[_LineState]:
        # Local grid around the coarse winner, evaluated with the same suffix
        # logic.  This recovers roughly 1-2 pixel alignment without running a
        # dense search over the entire image.
        near_offsets = np.array([-0.012, -0.006, 0.0, 0.006, 0.012], dtype=np.float64)
        slope_offsets = np.array([-0.045, -0.022, 0.0, 0.022, 0.045], dtype=np.float64)

        l_near_vals = state.left_near + near_offsets
        r_near_vals = state.right_near + near_offsets
        l_slope_vals = state.left_slope + slope_offsets
        r_slope_vals = state.right_slope + slope_offsets

        l_near_vals = np.clip(l_near_vals, 0.01, 0.58)
        r_near_vals = np.clip(r_near_vals, 0.42, 0.99)
        l_slope_vals = np.clip(l_slope_vals, -3.8, -0.10)
        r_slope_vals = np.clip(r_slope_vals, 0.10, 3.8)

        ln, ls, rn, rs = np.meshgrid(
            l_near_vals, l_slope_vals, r_near_vals, r_slope_vals, indexing="ij"
        )
        ln = ln.reshape(-1)
        ls = ls.reshape(-1)
        rn = rn.reshape(-1)
        rs = rs.reshape(-1)

        valid, y_v, _x_v, _w, geometry = self._pair_geometry(ln, ls, rn, rs)
        if not np.any(valid):
            return None

        y_frac = ys.astype(np.float64) / float(work_h)
        suffix_start_y = np.maximum(y_v + self._HORIZON_MARGIN, self._SAMPLE_TOP_Y)
        start_rows = np.clip(
            np.searchsorted(y_frac, suffix_start_y, side="left"), 0, self._ROW_SAMPLES - 1
        )
        row_counts = self._ROW_SAMPLES - start_rows

        dy = self._sample_y[None, :] - self._NEAR_Y
        l_x = np.rint((ln[:, None] + ls[:, None] * dy) * work_w).astype(np.int32)
        r_x = np.rint((rn[:, None] + rs[:, None] * dy) * work_w).astype(np.int32)
        l_valid = (l_x >= 0) & (l_x < work_w)
        r_valid = (r_x >= 0) & (r_x < work_w)
        l_vals = paint[ys[None, :], np.clip(l_x, 0, work_w - 1)].astype(np.float32)
        r_vals = paint[ys[None, :], np.clip(r_x, 0, work_w - 1)].astype(np.float32)
        l_vals[~l_valid] = 0.0
        r_vals[~r_valid] = 0.0

        rows = np.arange(self._ROW_SAMPLES, dtype=np.int32)[None, :]
        suffix_mask = rows >= start_rows[:, None]

        l_mean = (l_vals * suffix_mask).sum(axis=1) / row_counts
        r_mean = (r_vals * suffix_mask).sum(axis=1) / row_counts
        l_hit = ((l_vals > 0.20) & suffix_mask).sum(axis=1) / row_counts
        r_hit = ((r_vals > 0.20) & suffix_mask).sum(axis=1) / row_counts
        l_strong = ((l_vals > 0.45) & suffix_mask).sum(axis=1) / row_counts
        r_strong = ((r_vals > 0.45) & suffix_mask).sum(axis=1) / row_counts

        l_score = (
            0.55 * l_mean
            + 0.25 * np.clip(l_hit / 0.55, 0.0, 1.0)
            + 0.20 * np.clip(l_strong / 0.35, 0.0, 1.0)
        )
        r_score = (
            0.55 * r_mean
            + 0.25 * np.clip(r_hit / 0.55, 0.0, 1.0)
            + 0.20 * np.clip(r_strong / 0.35, 0.0, 1.0)
        )
        pair_paint = 0.45 * 0.5 * (l_score + r_score) + 0.55 * np.minimum(l_score, r_score)
        valid = (
            valid
            & (row_counts >= 8)
            & (np.minimum(l_score, r_score) >= self._MIN_LINE_SCORE)
            & (pair_paint >= self._MIN_PAIR_PAINT)
            & (geometry >= self._MIN_PAIR_GEOMETRY)
        )
        if not np.any(valid):
            return None

        scores = 0.68 * pair_paint + 0.32 * geometry
        if self._state is not None and self._last_observed_frame >= 0:
            age_sec = self._age_seconds()
            if age_sec <= self._MAX_COAST_SECONDS:
                diff = self._state_diff(self._state, ln, ls, rn, rs)
                scores = scores + 0.16 * math.exp(-age_sec / 0.30) * np.exp(-((diff / 0.075) ** 2))
        scores = np.where(valid, scores, -1.0)
        best = int(np.argmax(scores))
        if scores[best] < 0.0:
            return None
        return _LineState(
            left_near=float(ln[best]),
            left_slope=float(ls[best]),
            right_near=float(rn[best]),
            right_slope=float(rs[best]),
        )

    # ------------------------------------------------------------------
    # Temporal validation, smoothing, coasting, and expiry
    # ------------------------------------------------------------------

    def _age_seconds(self) -> float:
        if self._last_observed_frame < 0:
            return float("inf")
        return max(0, self._frame_index - self._last_observed_frame) / self.fps

    def _state_diff(
        self,
        reference: _LineState,
        left_near: np.ndarray,
        left_slope: np.ndarray,
        right_near: np.ndarray,
        right_slope: np.ndarray,
    ) -> np.ndarray:
        # Compare lines at the near row, a mid-road row, and a far probe below
        # the reference horizon.  A single probe just below the vanishing
        # point barely distinguishes a shallow false edge from the real lane
        # boundary because both converge there.
        reference_y_v = self._vanishing_y(reference)
        probe_y = float(np.clip(max(reference_y_v + self._FAR_ROW_MARGIN, 0.50), 0.45, 0.82))
        probe_dy = probe_y - self._NEAR_Y
        mid_y = 0.68
        mid_dy = mid_y - self._NEAR_Y

        left_probe_diff = np.abs(
            (left_near + left_slope * probe_dy)
            - (reference.left_near + reference.left_slope * probe_dy)
        )
        right_probe_diff = np.abs(
            (right_near + right_slope * probe_dy)
            - (reference.right_near + reference.right_slope * probe_dy)
        )
        left_mid_diff = np.abs(
            (left_near + left_slope * mid_dy)
            - (reference.left_near + reference.left_slope * mid_dy)
        )
        right_mid_diff = np.abs(
            (right_near + right_slope * mid_dy)
            - (reference.right_near + reference.right_slope * mid_dy)
        )
        left_near_diff = np.abs(left_near - reference.left_near)
        right_near_diff = np.abs(right_near - reference.right_near)
        near_diff = np.maximum(left_near_diff, right_near_diff)
        mid_diff = np.maximum(left_mid_diff, right_mid_diff)
        probe_diff = np.maximum(left_probe_diff, right_probe_diff)
        y_v = self._NEAR_Y + (right_near - left_near) / (left_slope - right_slope)
        horizon_diff = np.abs(y_v - reference_y_v)
        return (
            0.40 * near_diff
            + 0.30 * mid_diff
            + 0.15 * probe_diff
            + 0.15 * horizon_diff
        )

    def _validate_against_history(
        self, detected: _LineState
    ) -> Tuple[Optional[_LineState], bool]:
        if self._state is None or self._last_observed_frame < 0:
            return detected, False

        age_sec = self._age_seconds()
        if age_sec > self._MAX_COAST_SECONDS:
            self._pending_state = None
            self._pending_count = 0
            return detected, False

        diff_arr = self._state_diff(
            self._state,
            np.array([detected.left_near]),
            np.array([detected.left_slope]),
            np.array([detected.right_near]),
            np.array([detected.right_slope]),
        )
        diff = float(diff_arr[0])
        allowed_jump = 0.08 + 0.10 * min(age_sec, self._MAX_COAST_SECONDS)
        if diff <= allowed_jump:
            self._pending_state = None
            self._pending_count = 0
            return detected, False

        # A single jump is rejected so a transient false pair cannot snap the
        # tracker to another lane or to roadside structure. Require two
        # agreeing observations within the current coasting window to switch.
        if self._pending_state is not None:
            pending_diff = float(
                self._state_diff(
                    self._pending_state,
                    np.array([detected.left_near]),
                    np.array([detected.left_slope]),
                    np.array([detected.right_near]),
                    np.array([detected.right_slope]),
                )[0]
            )
            if pending_diff <= 0.09:
                self._pending_count += 1
            else:
                self._pending_state = detected
                self._pending_count = 1
        else:
            self._pending_state = detected
            self._pending_count = 1

        if self._pending_count >= 2:
            self._pending_state = None
            self._pending_count = 0
            return detected, False
        return None, True

    def _accept_state(self, detected: _LineState) -> None:
        previous = self._state
        if previous is None or self._last_observed_frame < 0:
            self._state = detected
            self._last_observed_frame = self._frame_index
            return

        age_sec = (self._frame_index - self._last_observed_frame) / self.fps
        if age_sec > self._MAX_COAST_SECONDS:
            self._state = detected
            self._last_observed_frame = self._frame_index
            return

        alpha = 1.0 - math.exp(-max(age_sec, 1.0 / self.fps) / self._SMOOTHING_TAU_SECONDS)
        # Limit how far the overlay can move toward a new fit on one frame,
        # including the first frame after a short loss of paint evidence.
        alpha = float(np.clip(alpha, 0.10, 0.40))
        self._state = _LineState(
            left_near=previous.left_near + alpha * (detected.left_near - previous.left_near),
            left_slope=previous.left_slope + alpha * (detected.left_slope - previous.left_slope),
            right_near=previous.right_near + alpha * (detected.right_near - previous.right_near),
            right_slope=previous.right_slope + alpha * (detected.right_slope - previous.right_slope),
        )
        self._last_observed_frame = self._frame_index

    def _coast_or_expire(self) -> Optional[LaneEstimate]:
        if self._state is None or self._last_observed_frame < 0:
            return None
        if self._age_seconds() > self._MAX_COAST_SECONDS:
            self._state = None
            self._pending_state = None
            self._pending_count = 0
            return None
        return self._estimate_from_state(
            self._state, observed=False, orig_w=self._orig_w, orig_h=self._orig_h
        )

    # ------------------------------------------------------------------
    # Geometry to public coordinates
    # ------------------------------------------------------------------

    def _vanishing_y(self, state: _LineState) -> float:
        denom = state.left_slope - state.right_slope
        if abs(denom) < 1e-8:
            return self._MIN_HORIZON_Y
        return self._NEAR_Y + (state.right_near - state.left_near) / denom

    def _far_y(self, state: _LineState) -> float:
        y_v = self._vanishing_y(state)
        far_y = max(y_v + self._FAR_ROW_MARGIN, self._MIN_FAR_Y)
        far_y = min(far_y, self._NEAR_Y - self._MIN_FAR_NEAR_SPAN)
        # Keep the reported far row below the inferred vanishing point even in
        # extreme noise cases so left/right boundaries never cross.
        if far_y <= y_v + 0.015:
            far_y = min(self._NEAR_Y - 0.05, y_v + 0.03)
        return float(far_y)

    def _estimate_from_state(
        self,
        state: Optional[_LineState],
        observed: bool,
        orig_w: int,
        orig_h: int,
    ) -> Optional[LaneEstimate]:
        if state is None:
            return None
        # Store the latest native dimensions for coasting frames.
        self._orig_w = orig_w
        self._orig_h = orig_h

        far_y = self._far_y(state)
        near_y = self._NEAR_Y
        far_dy = far_y - near_y

        left_far_x = state.left_near + state.left_slope * far_dy
        right_far_x = state.right_near + state.right_slope * far_dy
        left_near_x = state.left_near
        right_near_x = state.right_near

        # Clamp tiny numeric excursions to the frame while preserving order.
        left_far_x = float(np.clip(left_far_x, 0.0, 1.0))
        right_far_x = float(np.clip(right_far_x, 0.0, 1.0))
        left_near_x = float(np.clip(left_near_x, 0.0, 1.0))
        right_near_x = float(np.clip(right_near_x, 0.0, 1.0))

        far_px_y = float(far_y * orig_h)
        near_px_y = float(near_y * orig_h)
        return LaneEstimate(
            left=(
                (left_far_x * orig_w, far_px_y),
                (left_near_x * orig_w, near_px_y),
            ),
            right=(
                (right_far_x * orig_w, far_px_y),
                (right_near_x * orig_w, near_px_y),
            ),
            observed=observed,
        )
