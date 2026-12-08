"""Expose global-prefix contact overflow without changing retention policy."""

import unittest

import numpy as np
import warp as wp

from drake_warp.constraints.contact.patches.kernels import (
    drake_compute_patch_segments,
)
from unittest_utils import StdOutCapture


class TestContactOverflowWarning(unittest.TestCase):
    def test_global_overflow_warns_about_world_starvation(self):
        """Warn when a global prefix may starve an under-budget world."""
        counts = wp.array([[4], [0]], dtype=int, device="cpu")
        starts = wp.zeros((2, 1), dtype=int, device="cpu")
        effective = wp.zeros((2, 1), dtype=int, device="cpu")
        totals = wp.zeros(2, dtype=int, device="cpu")
        live = wp.array([5], dtype=int, device="cpu")
        requested = wp.array([4, 0], dtype=int, device="cpu")
        dropped = wp.zeros(2, dtype=int, device="cpu")
        global_dropped = wp.zeros(1, dtype=int, device="cpu")
        capture = StdOutCapture()
        capture.begin()
        try:
            wp.launch(
                drake_compute_patch_segments,
                dim=2,
                inputs=[
                    1,
                    2,
                    4,
                    live,
                    counts,
                    starts,
                    effective,
                    totals,
                    requested,
                    dropped,
                    global_dropped,
                ],
                device="cpu",
            )
            retained = totals.numpy()
        finally:
            output = capture.end()
        np.testing.assert_array_equal(retained, [2, 0])
        np.testing.assert_array_equal(dropped.numpy(), [2, 0])
        np.testing.assert_array_equal(global_dropped.numpy(), [1])
        self.assertIn("[WARNING] SolverDrake", output)
        self.assertIn("global prefix", output)
        self.assertIn("worlds below their per-world budget", output)
