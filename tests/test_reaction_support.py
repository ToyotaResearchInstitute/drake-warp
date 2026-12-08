"""Make unsupported prescribed-motion reaction outputs explicit on device."""

import unittest

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import SolverDrake
from unittest_utils import add_function_test, get_test_devices


class TestReactionSupport(unittest.TestCase):
    pass


def test_moving_root_invalidates_reactions_until_reset(test, device):
    model = fixtures.pendulum_pd(device=device, num_worlds=2).newton_model
    solver = SolverDrake(model)
    state, output = model.state(), model.state()
    control = model.control()
    world0 = model.body_world.numpy() == 0
    joint_world = model.joint_world.numpy()
    root = int(
        np.flatnonzero((model.joint_parent.numpy() < 0) & (joint_world == 0))[0]
    )
    original_anchors = model.joint_X_p.numpy()
    for kinds in (
        ("body_qdd",),
        ("body_parent_f",),
        ("body_qdd", "body_parent_f"),
    ):
        observables = solver.observables(kinds=set(kinds))
        model.joint_X_p.assign(original_anchors)
        solver.reset(state, flags=newton.StateFlags.NONE)
        solver.step(state, output, control, None, 0.01, observables=observables)
        np.testing.assert_array_equal(
            solver.body_reaction_supported.numpy(), True
        )
        with wp.ScopedCapture(device=device) as capture:
            solver.step(
                state, output, control, None, 0.01, observables=observables
            )
        for captured in (False, True):
            with test.subTest(kinds=kinds, captured=captured):
                model.joint_X_p.assign(original_anchors)
                solver.reset(state, flags=newton.StateFlags.NONE)
                solver.step(state, output, control, None, 0.01)
                anchors = original_anchors.copy()
                anchors[root, 0] += 0.01
                model.joint_X_p.assign(anchors)
                # Detect motion even on a step that requests no reaction output.
                solver.step(state, output, control, None, 0.01)
                for _ in range(2):
                    if captured:
                        wp.capture_launch(capture.graph)
                    else:
                        solver.step(
                            state,
                            output,
                            control,
                            None,
                            0.01,
                            observables=observables,
                        )
                    np.testing.assert_array_equal(
                        solver.body_reaction_supported.numpy(), ~world0
                    )
                    for kind in kinds:
                        values = getattr(observables, kind).numpy()
                        test.assertTrue(np.isnan(values[world0]).all())
                        test.assertTrue(np.isfinite(values[~world0]).all())
                # Reseed this world at its new stationary pose. Other worlds'
                # histories and the captured array identities remain intact.
                mask = wp.array([True, False, False], dtype=bool, device=device)
                solver.reset(
                    state, world_mask=mask, flags=newton.StateFlags.NONE
                )
                if captured:
                    wp.capture_launch(capture.graph)
                else:
                    solver.step(
                        state,
                        output,
                        control,
                        None,
                        0.01,
                        observables=observables,
                    )
                np.testing.assert_array_equal(
                    solver.body_reaction_supported.numpy(), True
                )
                for kind in kinds:
                    test.assertTrue(
                        np.isfinite(getattr(observables, kind).numpy()).all()
                    )


def test_kinematic_body_reactions_are_unsupported(test, device):
    model = fixtures.kinematic_platform(device=device).newton_model
    solver = SolverDrake(model)
    observables = solver.observables(kinds={"body_qdd", "body_parent_f"})
    state, output = model.state(), model.state()
    solver.step(
        state, output, model.control(), None, 0.01, observables=observables
    )
    kinematic = (
        model.body_flags.numpy() & int(newton.BodyFlags.KINEMATIC)
    ) != 0
    np.testing.assert_array_equal(
        solver.body_reaction_supported.numpy(), ~kinematic
    )
    for values in (
        observables.body_qdd.numpy(),
        observables.body_parent_f.numpy(),
    ):
        test.assertTrue(np.isnan(values[kinematic]).all())
        test.assertTrue(np.isfinite(values[~kinematic]).all())


for function in (
    test_moving_root_invalidates_reactions_until_reset,
    test_kinematic_body_reactions_are_unsupported,
):
    add_function_test(
        TestReactionSupport,
        function.__name__,
        function,
        devices=get_test_devices(),
        check_output=False,
    )
