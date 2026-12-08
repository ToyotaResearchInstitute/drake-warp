"""Prescribed motion follows tree ownership, independently of loop closures."""

import unittest

import newton
import numpy as np
import warp as wp

from drake_warp.dynamics.prescribed import world_rooted_articulations
from drake_warp.dynamics.stage import Dynamics
from unittest_utils import add_function_test, get_test_devices


def _reverse_closure_model(device):
    builder = newton.ModelBuilder()
    bodies = [builder.add_body() for _ in range(2)]
    for body in bodies:
        builder.add_shape_sphere(body, radius=0.1)
    builder.add_joint_fixed(parent=bodies[1], child=bodies[0])
    return builder.finalize(device=device)


class TestRootOwnership(unittest.TestCase):
    def test_reverse_closure_does_not_replace_owner(self):
        model = _reverse_closure_model("cpu")
        roots, owners = world_rooted_articulations(model)
        np.testing.assert_array_equal(roots, [0, 1])
        np.testing.assert_array_equal(owners, [0, 1])

    def test_independent_roots_in_one_articulation(self):
        builder = newton.ModelBuilder()
        bodies = [builder.add_link() for _ in range(3)]
        for body in bodies:
            builder.add_shape_sphere(body, radius=0.1)
        joints = [
            builder.add_joint_free(bodies[0]),
            builder.add_joint_free(bodies[1]),
            builder.add_joint_fixed(parent=bodies[1], child=bodies[2]),
        ]
        builder.add_articulation(joints)
        model = builder.finalize(device="cpu")
        roots, owners = world_rooted_articulations(model)
        np.testing.assert_array_equal(roots, [0, 1])
        np.testing.assert_array_equal(owners, [0, 1, 1])
        flags = model.body_flags.numpy()
        flags[1:] = int(newton.BodyFlags.KINEMATIC)
        model.body_flags.assign(flags)
        roots, owners = world_rooted_articulations(model)
        np.testing.assert_array_equal(roots, [0])
        np.testing.assert_array_equal(owners, [0, -1, -1])
        roots, owners = world_rooted_articulations(
            model, include_kinematic=True
        )
        np.testing.assert_array_equal(roots, [0, 1])
        np.testing.assert_array_equal(owners, [0, 1, 1])


def test_reverse_closure_prescribed_velocities(test, device):
    model = _reverse_closure_model(device)
    dynamics = Dynamics(model)
    state, control = model.state(), model.control()
    original = model.joint_X_p.numpy().copy()
    moved = original.copy()
    moved[0, 0] += 0.02
    moved[1, 1] -= 0.01
    dynamics.compute(state, control, 0.01)
    with wp.ScopedCapture(device=device) as capture:
        dynamics.compute(state, control, 0.01)
    for captured in (False, True):
        with test.subTest(captured=captured):
            model.joint_X_p.assign(original)
            dynamics.reset_prescribed_motion()
            dynamics.compute(state, control, 0.01)
            model.joint_X_p.assign(moved)
            if captured:
                wp.capture_launch(capture.graph)
            else:
                dynamics.compute(state, control, 0.01)
            np.testing.assert_allclose(
                dynamics.body_velocity_offset.numpy(),
                [[2, 0, 0, 0, 0, 0], [0, -1, 0, 0, 0, 0]],
                rtol=1e-6,
                atol=1e-6,
            )


add_function_test(
    TestRootOwnership,
    "test_reverse_closure_prescribed_velocities",
    test_reverse_closure_prescribed_velocities,
    devices=get_test_devices(),
    check_output=False,
)
