"""Regression cases for using observed lane history to confirm warnings."""

import unittest
from collections import deque
from types import SimpleNamespace

import cv2
import numpy as np

from auto_lanes import LaneEstimator
from compare_risk import VehicleTrack
from evaluate_crossing import Divider, predict_crossing
from lane_warning import AutomaticWarning


def lane(left=350, right=650, *, observed=True):
    return SimpleNamespace(
        left=((left, 200), (left, 600)),
        right=((right, 200), (right, 600)),
        observed=observed,
    )


def candidate(x):
    return {"box": [x - 25, 330, x + 25, 400]}


class LaneEstimatorTests(unittest.TestCase):
    def test_boundaries_follow_moving_markings_and_expire_on_blank_frames(self):
        estimator = LaneEstimator(20)

        def painted_lane(shift):
            frame = np.full((360, 640, 3), 65, np.uint8)
            for far_x, near_x in ((290, 134), (350, 506)):
                cv2.line(frame, (far_x + shift, 203), (near_x + shift, 338),
                         (220, 220, 220), 5)
            return frame

        for _ in range(4):
            start = estimator.update(painted_lane(0))
        self.assertIsNotNone(start)
        self.assertTrue(start.observed)
        for shift in range(3, 43, 3):
            moved = estimator.update(painted_lane(shift))
        self.assertIsNotNone(moved)
        self.assertTrue(moved.observed)
        for first, last in ((start.left, moved.left), (start.right, moved.right)):
            self.assertGreater(last[1][0] - first[1][0], 20)

        blank = np.full((360, 640, 3), 65, np.uint8)
        held = estimator.update(blank)
        self.assertIsNotNone(held)
        self.assertFalse(held.observed)
        for _ in range(20):
            empty = estimator.update(blank)
        self.assertIsNone(empty)


class AutomaticWarningTests(unittest.TestCase):
    def test_evaluates_each_observation_at_its_own_divider(self):
        history = {i: Divider((250 + i * 5, 200), (250 + i * 5, 600), "left") for i in range(5)}
        track = VehicleTrack(1, deque((i, candidate(200 + i * 5)["box"]) for i in range(5)))

        self.assertIsNotNone(predict_crossing(track, history[4], 1000, 20))
        self.assertIsNone(predict_crossing(track, history[4], 1000, 20, divider_history=history))

    def test_can_confirm_on_either_side_and_retain_current_box(self):
        for direction in (1, -1):
            with self.subTest(direction=direction):
                system = AutomaticWarning(20)
                for index in range(7):
                    centre = 500 + direction * (-187 + 5 * index)
                    warning = system.update([candidate(centre)], lane(), index, 1000)
                self.assertIsNotNone(warning)
                self.assertFalse(warning.held)
                shifted = candidate(centre + direction * 5)
                held = system.update([shifted], lane(observed=False), 7, 1000)
                self.assertTrue(held.held)
                self.assertEqual(held.box, tuple(shifted["box"]))

    def test_fresh_confirmation_requires_new_history_after_coasting(self):
        system = AutomaticWarning(20)
        for index in range(5):
            self.assertIsNone(system.update([candidate(285 + index * 4)], lane(), index, 1000))
        self.assertIsNone(system.update([], lane(observed=False), 5, 1000))
        for index in range(6, 12):
            self.assertIsNone(system.update([candidate(285 + index * 4)], lane(), index, 1000))
        self.assertIsNotNone(system.update([candidate(333)], lane(), 12, 1000))

    def test_moving_boundary_alone_does_not_trigger_warning(self):
        system = AutomaticWarning(20)
        for index in range(12):
            offset = index * 5
            drift = lane(left=390 - offset, right=690 - offset)
            self.assertIsNone(system.update([candidate(310)], drift, index, 1000))

    def test_candidate_a_full_lane_away_cannot_trigger_warning(self):
        system = AutomaticWarning(20)
        for index in range(10):
            self.assertIsNone(system.update([candidate(80 + index * 10)], lane(), index, 1000))

    def test_held_warning_stays_on_the_initial_track(self):
        system = AutomaticWarning(20)
        for index in range(7):
            first = system.update([candidate(305 + 5 * index), candidate(740)], lane(), index, 1000)
        self.assertIsNotNone(first)
        for index in range(7, 16):
            warning = system.update([candidate(336), candidate(740 - 9 * (index - 6))],
                                    lane(), index, 1000)
            self.assertIsNotNone(warning)
            self.assertEqual(warning.track_id, first.track_id)


if __name__ == "__main__":
    unittest.main()
