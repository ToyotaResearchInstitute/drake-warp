"""Spatial mappings under live edits of joint anchor frames."""

import unittest
from functools import partial

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import DrakeParams, SolverDrake
from unittest_utils import add_function_test, get_test_devices


class TestFrameRegressions(unittest.TestCase):
    pass


def test_free_root_velocity_and_impulse_maps(test, device):
    """Compare J v and JᵀΓ with physical rotations, eager and replay."""
    scene = fixtures.closed_boxes(device=device)
    model = scene.newton_model
    model.body_com.assign(
        np.array([[0.03, 0.04, 0.05], [-0.02, 0.05, 0.01]], np.float32)
    )
    state, output = model.state(), model.state()
    state.joint_qd.assign(
        np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6] * 2, np.float32)
    )
    s = np.sqrt(0.5)
    rotations = [
        ([0, 0, s, s], np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])),
        ([s, 0, 0, s], np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])),
        ([0, 0, 0, 1], np.eye(3)),
        ([0, 0, 0, -1], np.eye(3)),
    ]
    anchors = model.joint_X_p.numpy()
    anchors[0, 3:] = rotations[0][0]
    anchors[1, 3:] = rotations[1][0]
    model.joint_X_p.assign(anchors)
    solver = SolverDrake(model, config=DrakeParams(newton_max_iterations=1))
    control = model.control()

    def step():
        solver.step(state, output, control, None, 0.005)

    # Warm every kernel before capture. Fixed input avoids integrating the
    # intentionally large closure error into the subsequent test case.
    step()
    solver.reset(state, flags=newton.StateFlags.NONE)
    with wp.ScopedCapture(device=device) as capture:
        step()

    for captured in (False, True):
        for k in range(len(rotations)):
            with test.subTest(captured=captured, orientation=k):
                expected_J = []
                for b in range(2):
                    q, R = rotations[(k + b) % len(rotations)]
                    anchors[b, 3:] = q
                    J = np.zeros((6, 6))
                    J[:3, :3] = R
                    J[3:, 3:] = R
                    expected_J.append(J)
                model.joint_X_p.assign(anchors)
                solver.reset(state, flags=newton.StateFlags.NONE)
                if captured:
                    wp.capture_launch(capture.graph)
                else:
                    step()
                solve = solver.convex_solve
                v = solve.v_env.numpy()[0].reshape(2, 6)
                expected_V = np.array(
                    [J @ vb for J, vb in zip(expected_J, v, strict=True)]
                )
                np.testing.assert_allclose(
                    solve.V_WBcm_W.numpy(),
                    expected_V,
                    rtol=3e-5,
                    atol=1e-4,
                )
                expected_impulse = np.zeros((2, 6))
                slots = solve.slots
                gamma = solve.pool["Gamma_BBcm_W"].numpy()[0]
                minus_gamma = solve.pool["minus_Gamma_AAcm_W"].numpy()[0]
                b_ids = slots.body_b_local.numpy()[0]
                a_ids = slots.body_a_local.numpy()[0]
                for i in np.flatnonzero(slots.active.numpy()[0]):
                    b, a = b_ids[i], a_ids[i]
                    expected_impulse[b] += expected_J[b].T @ gamma[i]
                    if a >= 0:
                        expected_impulse[a] -= expected_J[a].T @ minus_gamma[i]
                test.assertGreater(np.linalg.norm(expected_impulse), 1e-3)
                np.testing.assert_allclose(
                    solve.constraint_impulse.numpy()[0].reshape(2, 6),
                    expected_impulse,
                    rtol=3e-5,
                    atol=1e-4,
                )


add_function_test(
    TestFrameRegressions,
    "test_free_root_velocity_and_impulse_maps",
    test_free_root_velocity_and_impulse_maps,
    devices=get_test_devices(),
    # One Newton iteration suffices to check both maps; exhaustion is expected.
    check_output=False,
)


def test_child_anchor_notification_updates_captured_specialization(
    test, device
):
    """Match Newton kinematics through child-anchor identity transitions."""
    angle = 0.4
    anchors = (
        [0, 0, 0, 0, 0, 0, 1],
        [0.1, -0.03, 0.02, 0, 0, 0, 1],
        [0.02, 0.04, -0.05, 0, np.sin(angle / 2), 0, np.cos(angle / 2)],
        [0, 0, 0, 0, 0, 0, 1],
        [0, 0, 0, 0, 0, 0, -1],
    )
    for factory in (fixtures.offset_com_body, fixtures.pendulum_one_bar):
        scene = factory(device=device)
        model = scene.newton_model
        model.gravity.zero_()
        X_c = model.joint_X_c.numpy()
        X_c[0] = anchors[0]
        model.joint_X_c.assign(X_c)
        state, output, reference = model.state(), model.state(), model.state()
        state.joint_qd.assign(
            np.linspace(0.1, 0.3, model.joint_dof_count, dtype=np.float32)
        )
        control = model.control()
        solver = SolverDrake(model)

        step = partial(solver.step, state, output, control, None, 0.005)

        step()
        solver.reset(state, flags=newton.StateFlags.NONE)
        with wp.ScopedCapture(device=device) as capture:
            step()
        for captured in (False, True):
            for k, anchor in enumerate(anchors):
                with test.subTest(
                    model=factory.__name__, captured=captured, anchor=k
                ):
                    X_c[0] = anchor
                    model.joint_X_c.assign(X_c)
                    solver.notify_model_changed(
                        newton.ModelFlags.JOINT_PROPERTIES
                    )
                    solver.reset(state, flags=newton.StateFlags.NONE)
                    if captured:
                        wp.capture_launch(capture.graph)
                    else:
                        step()
                    newton.eval_fk(
                        model, state.joint_q, state.joint_qd, reference
                    )
                    actual = solver.free_motion.body_q.numpy()
                    expected = reference.body_q.numpy()
                    np.testing.assert_allclose(
                        actual[:, :3], expected[:, :3], atol=2e-6
                    )
                    # Quaternion signs may differ while representing the same pose.
                    dots = np.sum(actual[:, 3:] * expected[:, 3:], axis=1)
                    np.testing.assert_allclose(np.abs(dots), 1.0, atol=2e-6)
                    np.testing.assert_allclose(
                        solver.free_motion.body_v_s.numpy(),
                        reference.body_qd.numpy(),
                        rtol=2e-5,
                        atol=2e-6,
                    )
                    newton.eval_fk(
                        model, output.joint_q, output.joint_qd, reference
                    )
                    np.testing.assert_allclose(
                        output.body_q.numpy()[:, :3],
                        reference.body_q.numpy()[:, :3],
                        rtol=2e-5,
                        atol=2e-6,
                    )


add_function_test(
    TestFrameRegressions,
    "test_child_anchor_notification_updates_captured_specialization",
    test_child_anchor_notification_updates_captured_specialization,
    devices=get_test_devices(),
    check_output=False,
)
