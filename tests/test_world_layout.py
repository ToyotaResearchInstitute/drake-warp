"""Validate replicated world indexing before solver allocation."""

import unittest

import newton
import numpy as np

import fixtures
from drake_warp.intake.maps import Layout


class TestWorldLayout(unittest.TestCase):
    def test_replicated_worlds(self):
        """Accept contiguous replicas and global static shapes."""
        for count in (1, 2, 3):
            model = fixtures.free_cube(
                device="cpu", num_worlds=count
            ).newton_model
            self.assertEqual(Layout.of(model).dof_per_env, 6)

    def test_uneven_worlds(self):
        """Reject uneven actual body membership even with divisible totals."""
        for counts in ((1, 3), (1, 2)):
            builder = newton.ModelBuilder()
            for count in counts:
                builder.begin_world()
                for _ in range(count):
                    body = builder.add_body()
                    builder.add_shape_sphere(body, radius=0.1)
                builder.end_world()
            model = builder.finalize(device="cpu")
            with self.assertRaisesRegex(NotImplementedError, "replicated"):
                Layout.of(model)

    def test_reordered_membership(self):
        """Reject world membership incompatible with contiguous body blocks."""
        model = fixtures.two_cubes(device="cpu", num_worlds=2).newton_model
        membership = model.body_world.numpy()
        membership[[0, 2]] = membership[[2, 0]]
        model.body_world.assign(membership)
        with self.assertRaisesRegex(NotImplementedError, "body_world"):
            Layout.of(model)

    def test_global_bodies(self):
        """Reject global bodies mixed with replicated worlds."""
        model = fixtures.free_cube(device="cpu", num_worlds=2).newton_model
        model.body_world.assign(np.array([-1, 1], dtype=np.int32))
        with self.assertRaisesRegex(NotImplementedError, "body_world"):
            Layout.of(model)

    def test_dof_offsets(self):
        """Reject unequal DOF spans despite equal body counts."""
        model = fixtures.free_cube(device="cpu", num_worlds=2).newton_model
        offsets = model.joint_qd_start.numpy()
        offsets[1] = 5
        model.joint_qd_start.assign(offsets)
        with self.assertRaisesRegex(NotImplementedError, "DOF"):
            Layout.of(model)

    def test_cross_world_parent(self):
        """Reject a joint connecting bodies in different worlds."""
        model = fixtures.free_cube(device="cpu", num_worlds=2).newton_model
        model.joint_parent.assign(np.array([-1, 0], dtype=np.int32))
        with self.assertRaisesRegex(NotImplementedError, "topology"):
            Layout.of(model)


if __name__ == "__main__":
    unittest.main()
