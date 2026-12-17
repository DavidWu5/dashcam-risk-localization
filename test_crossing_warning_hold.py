"""Unit tests for the stateful lane-crossing warning hold."""

import unittest
from dataclasses import asdict
from types import SimpleNamespace

from evaluate_crossing import Selection, WarningHold, summarize


BOX_A = (10.0, 20.0, 30.0, 40.0)
BOX_B = (40.0, 20.0, 60.0, 80.0)
BOX_C = (70.0, 25.0, 95.0, 90.0)
BOX_D = (100.0, 30.0, 130.0, 100.0)


def make_track(*observations):
    return SimpleNamespace(observations=list(observations))


class WarningHoldTests(unittest.TestCase):
    def test_initial_silence_until_fresh_confirmation(self):
        hold = WarningHold(20)
        track = make_track((1, BOX_A))

        self.assertIsNone(hold.update(None, {}, 0))
        self.assertIsNone(hold.update(None, {7: track}, 1))

        fresh = hold.update(Selection(7, BOX_A, 0.85), {7: track}, 1)

        self.assertIsNotNone(fresh)
        self.assertEqual(fresh.track_id, 7)
        self.assertEqual(fresh.box, BOX_A)
        self.assertEqual(fresh.crossing_seconds, 0.85)
        self.assertIs(fresh.held, False)

    def test_hold_includes_exact_boundary_and_expires_strictly_after(self):
        hold = WarningHold(20)
        activation_track = make_track((0, BOX_A))
        hold.update(Selection(7, BOX_A, 0.9), {7: activation_track}, 0)

        boundary = hold.update(None, {7: activation_track}, 15)

        self.assertIsNotNone(boundary)
        self.assertEqual(boundary.track_id, 7)
        self.assertIsNone(boundary.box)
        self.assertIsNone(boundary.crossing_seconds)
        self.assertIs(boundary.held, True)

        expired_track = make_track((0, BOX_A), (16, BOX_B))
        self.assertIsNone(hold.update(None, {7: expired_track}, 16))

    def test_hold_uses_current_box_when_track_moves(self):
        hold = WarningHold(20)
        hold.update(Selection(7, BOX_A, 1.1), {7: make_track((2, BOX_A))}, 2)

        held = hold.update(None, {7: make_track((2, BOX_A), (3, BOX_B))}, 3)

        self.assertIsNotNone(held)
        self.assertEqual(held.track_id, 7)
        self.assertEqual(held.box, BOX_B)
        self.assertIsNone(held.crossing_seconds)
        self.assertIs(held.held, True)

    def test_hold_never_uses_stale_or_other_track_box(self):
        hold = WarningHold(20)
        held_track = make_track((1, BOX_A), (2, BOX_A))
        other_track = make_track((2, BOX_B), (3, BOX_B))
        hold.update(Selection(7, BOX_A, 0.8), {7: held_track, 8: other_track}, 2)

        held = hold.update(None, {7: held_track, 8: other_track}, 3)

        self.assertIsNotNone(held)
        self.assertEqual(held.track_id, 7)
        self.assertIsNone(held.box)
        self.assertIsNone(held.crossing_seconds)
        self.assertIs(held.held, True)

    def test_same_track_reconfirmation_refreshes_hold_window(self):
        hold = WarningHold(20)
        hold.update(Selection(7, BOX_A, 1.0), {7: make_track((0, BOX_A))}, 0)

        reconfirmed = hold.update(
            Selection(7, BOX_B, 0.6), {7: make_track((0, BOX_A), (10, BOX_B))}, 10
        )
        self.assertEqual(reconfirmed.track_id, 7)
        self.assertEqual(reconfirmed.box, BOX_B)
        self.assertEqual(reconfirmed.crossing_seconds, 0.6)
        self.assertIs(reconfirmed.held, False)

        extended = hold.update(
            None, {7: make_track((0, BOX_A), (10, BOX_B), (16, BOX_C))}, 16
        )
        self.assertEqual(extended.track_id, 7)
        self.assertEqual(extended.box, BOX_C)
        self.assertIs(extended.held, True)

        boundary = hold.update(
            None, {7: make_track((0, BOX_A), (10, BOX_B), (25, BOX_D))}, 25
        )
        self.assertIsNotNone(boundary)
        self.assertEqual(boundary.track_id, 7)
        self.assertEqual(boundary.box, BOX_D)
        self.assertIs(boundary.held, True)

        self.assertIsNone(hold.update(None, {7: make_track((26, BOX_D))}, 26))

    def test_new_confirmed_track_supersedes_hold_immediately(self):
        hold = WarningHold(20)
        track_seven = make_track((0, BOX_A))
        track_nine = make_track((0, BOX_B), (2, BOX_B))
        hold.update(Selection(7, BOX_A, 0.9), {7: track_seven, 9: track_nine}, 0)

        replacement = hold.update(Selection(9, BOX_B, 0.4), {7: track_seven, 9: track_nine}, 2)
        self.assertEqual(replacement.track_id, 9)
        self.assertEqual(replacement.box, BOX_B)
        self.assertEqual(replacement.crossing_seconds, 0.4)
        self.assertIs(replacement.held, False)

        held = hold.update(
            None,
            {7: make_track((0, BOX_A), (3, BOX_C)), 9: track_nine},
            3,
        )
        self.assertEqual(held.track_id, 9)
        self.assertIsNone(held.box)
        self.assertIsNone(held.crossing_seconds)
        self.assertIs(held.held, True)

        moved = hold.update(
            None,
            {7: make_track((0, BOX_A), (4, BOX_C)), 9: make_track((2, BOX_B), (4, BOX_D))},
            4,
        )
        self.assertEqual(moved.track_id, 9)
        self.assertEqual(moved.box, BOX_D)
        self.assertIs(moved.held, True)

        boundary = hold.update(None, {9: track_nine}, 17)
        self.assertEqual(boundary.track_id, 9)
        self.assertIsNone(boundary.box)
        self.assertIs(boundary.held, True)

        self.assertIsNone(hold.update(None, {9: make_track((18, BOX_D))}, 18))

    def test_warning_without_visible_box_counts_as_display_time_only(self):
        hold = WarningHold(20)
        hold.update(Selection(7, BOX_A, 0.8), {}, 0)
        warning = hold.update(None, {}, 1)
        frames = [{"index": 1, "target": BOX_A, "held_crossing_alert": asdict(warning)}]

        summary = summarize(frames, "held_crossing_alert", 10, [8, 12], 20)

        self.assertEqual(summary["active_seconds"], 0.05)
        self.assertEqual(summary["episodes"], 1)
        self.assertEqual(summary["localised_frames"], 0)
        self.assertIsNone(summary["first_correct_frame"])


if __name__ == "__main__":
    unittest.main()
