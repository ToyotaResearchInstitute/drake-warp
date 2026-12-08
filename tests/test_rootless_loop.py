"""A closed loop with no root must raise, not hang."""

import unittest

from newton.tests.utils.basics import build_boxes_fourbar

from drake_warp import SolverDrake


class TestRootlessLoop(unittest.TestCase):
    def test_rootless_four_bar_raises(self):
        model = build_boxes_fourbar().finalize()
        with self.assertRaisesRegex(ValueError, "no root"):
            SolverDrake(model)

    def test_rooted_four_bar_builds(self):
        model = build_boxes_fourbar(
            floatingbase=True, ground=True, z_offset=0.3
        ).finalize()
        SolverDrake(model)


if __name__ == "__main__":
    unittest.main()
