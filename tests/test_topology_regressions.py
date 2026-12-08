"""Reject unsupported ownership before allocating or refreshing solver state."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import DrakeParams
from drake_warp.dynamics.free_motion import FreeMotion
from drake_warp.intake.support import check_supported_topology
from drake_warp.solver import SolverDrake


class TestTopologyRegressions(unittest.TestCase):
    def test_unarticulated_kinematic_body_is_rejected(self):
        builder = newton.ModelBuilder()
        dynamic = builder.add_body()
        builder.add_shape_sphere(dynamic, radius=0.1)
        prescribed = builder.add_link(
            xform=wp.transform(wp.vec3(2.0, 3.0, 4.0), wp.quat_identity()),
            is_kinematic=True,
            label="stranded prescribed body",
        )
        builder.add_shape_sphere(prescribed, radius=0.1)
        model = builder.finalize(device="cpu")
        with self.assertRaisesRegex(
            NotImplementedError, "stranded prescribed body"
        ):
            FreeMotion(model)

    def test_connected_mixed_roles_are_rejected_in_both_directions(self):
        model = fixtures.kinematic_mixed_articulation(device="cpu")
        for roles in ((True, False), (False, True)):
            with self.subTest(roles=roles):
                flags = np.array(
                    [
                        int(
                            newton.BodyFlags.KINEMATIC
                            if k
                            else newton.BodyFlags.DYNAMIC
                        )
                        for k in roles
                    ],
                    dtype=np.int32,
                )
                model.body_flags.assign(flags)
                with self.assertRaisesRegex(
                    NotImplementedError, "mixes dynamic and kinematic"
                ):
                    FreeMotion(model)

    def test_uniform_connected_roles_are_accepted(self):
        model = fixtures.kinematic_mixed_articulation(device="cpu")
        for role in (newton.BodyFlags.DYNAMIC, newton.BodyFlags.KINEMATIC):
            with self.subTest(role=role):
                model.body_flags.assign(
                    np.full(model.body_count, int(role), dtype=np.int32)
                )
                check_supported_topology(model)

    def test_closure_does_not_merge_independent_tree_roles(self):
        builder = newton.ModelBuilder()
        bodies = [builder.add_body() for _ in range(2)]
        for body in bodies:
            builder.add_shape_sphere(body, radius=0.1)
        builder.add_joint_fixed(parent=bodies[0], child=bodies[1])
        model = builder.finalize(device="cpu")
        flags = model.body_flags.numpy()
        flags[1] = int(newton.BodyFlags.KINEMATIC)
        model.body_flags.assign(flags)
        check_supported_topology(model)

    def test_kinematic_leaf_notification_is_transactional(self):
        model = fixtures.kinematic_mixed_articulation(device="cpu")
        flags = np.full(
            model.body_count, int(newton.BodyFlags.DYNAMIC), dtype=np.int32
        )
        model.body_flags.assign(flags)
        stages = SimpleNamespace(
            model=model,
            config=DrakeParams(),
            convex_solve=Mock(),
            dynamics=Mock(),
            contact=Mock(),
        )
        flags[1] = int(newton.BodyFlags.KINEMATIC)
        model.body_flags.assign(flags)
        with self.assertRaisesRegex(
            NotImplementedError, "mixes dynamic and kinematic"
        ):
            SolverDrake.notify_model_changed(stages, newton.ModelFlags.ALL)
        stages.convex_solve.refresh_dof_constraint_gates.assert_not_called()
        stages.dynamics.refresh_kinematic_bodies.assert_not_called()
        stages.contact.refresh_kinematic_bodies.assert_not_called()
        flags[1] = int(newton.BodyFlags.DYNAMIC)
        model.body_flags.assign(flags)
        SolverDrake.notify_model_changed(
            stages, newton.ModelFlags.BODY_PROPERTIES
        )
        stages.dynamics.refresh_kinematic_bodies.assert_called_once()
        stages.contact.refresh_kinematic_bodies.assert_called_once()
