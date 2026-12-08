"""Scalar actuator equations, live modes, and transactional parameter checks."""

import unittest

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import SolverDrake
from drake_warp.intake.support import check_supported_drive_parameters
from unittest_utils import add_function_test, get_test_devices


class TestDriveModes(unittest.TestCase):
    def test_parameter_validation(self):
        model = fixtures.pendulum_pd(device="cpu").newton_model
        for name, values in (
            ("joint_effort_limit", (-1.0, -np.inf, np.nan)),
            ("joint_target_ke", (-1.0, np.inf, np.nan)),
            ("joint_target_kd", (-1.0, np.inf, np.nan)),
            ("joint_target_mode", (-1, 42)),
        ):
            array = getattr(model, name)
            original = array.numpy().copy()
            for value in values:
                with self.subTest(name=name, value=value):
                    array.fill_(value)
                    with self.assertRaisesRegex(ValueError, name):
                        check_supported_drive_parameters(model)
            array.assign(original)
        for value in (0.0, 1.0, np.inf):
            model.joint_effort_limit.fill_(value)
            check_supported_drive_parameters(model)


def test_modes_match_scalar_momentum_balance(test, device):
    model = fixtures.pendulum_pd(device=device).newton_model
    model.gravity.zero_()
    model.joint_limit_ke.zero_()
    model.joint_target_ke.fill_(20.0)
    model.joint_target_kd.fill_(3.0)
    model.joint_effort_limit.fill_(100.0)
    solver = SolverDrake(model)
    state, output = model.state(), model.state()
    state.joint_q.fill_(0.2)
    state.joint_qd.fill_(0.3)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    control = model.control()
    control.joint_target_q.fill_(0.6)
    control.joint_target_qd.fill_(0.7)
    control.joint_act.fill_(0.5)
    control.joint_f.fill_(0.4)
    h = 0.01
    # Revolute axis x, arm COM 0.25 m from the joint, with rotor armature.
    inertia = (
        float(model.body_inertia.numpy()[-1, 0, 0])
        + float(model.body_mass.numpy()[-1]) * 0.25**2
        + float(model.joint_armature.numpy()[0])
    )
    solver.step(state, output, control, None, h)
    with wp.ScopedCapture(device=device) as capture:
        solver.step(state, output, control, None, h)
    for captured in (False, True):
        for gains in ((20.0, 3.0), (0.0, 0.0)):
            model.joint_target_ke.fill_(gains[0])
            model.joint_target_kd.fill_(gains[1])
            for effort_limit in (100.0, 0.2):
                model.joint_effort_limit.fill_(effort_limit)
                for mode in newton.JointTargetMode:
                    with test.subTest(
                        captured=captured,
                        mode=mode,
                        gains=gains,
                        limit=effort_limit,
                    ):
                        model.joint_target_mode.fill_(int(mode))
                        solver.notify_model_changed(
                            newton.ModelFlags.JOINT_DOF_PROPERTIES
                        )
                        solver.reset(state, flags=newton.StateFlags.NONE)
                        if captured:
                            wp.capture_launch(capture.graph)
                        else:
                            solver.step(state, output, control, None, h)
                        kp, kd = gains
                        if mode in (
                            newton.JointTargetMode.NONE,
                            newton.JointTargetMode.EFFORT,
                        ):
                            expected = 0.3 + h * 0.4 / inertia
                        else:
                            if mode == newton.JointTargetMode.VELOCITY:
                                kp = 0.0
                            vd = (
                                0.0
                                if mode == newton.JointTargetMode.POSITION
                                else 0.7
                            )
                            K = h * kp + kd
                            b = kp * (0.6 - 0.2) + kd * vd + 0.5
                            unconstrained = (inertia * 0.3 + h * (0.4 + b)) / (
                                inertia + h * K
                            )
                            force = np.clip(
                                b - K * unconstrained,
                                -effort_limit,
                                effort_limit,
                            )
                            expected = 0.3 + h * (0.4 + force) / inertia
                        np.testing.assert_allclose(
                            output.joint_qd.numpy(),
                            expected,
                            rtol=2e-5,
                            atol=2e-6,
                        )
                        test.assertEqual(
                            int(
                                solver.last_solve_result.converged_env.numpy()[
                                    0
                                ]
                            ),
                            1,
                        )


def test_velocity_control_needs_no_position_target(test, device):
    model = fixtures.pendulum_pd(device=device).newton_model
    model.gravity.zero_()
    model.joint_limit_ke.zero_()
    model.joint_target_mode.fill_(int(newton.JointTargetMode.VELOCITY))
    solver = SolverDrake(model)
    state, output = model.state(), model.state()
    control = model.control()
    control.joint_target_q = None
    control.joint_target_qd.fill_(0.7)
    solver.step(state, output, control, None, 0.01)
    test.assertGreater(float(output.joint_qd.numpy()[0]), 0)
    data = solver.convex_solve.constraints["drives"].data
    np.testing.assert_allclose(data.K.numpy()[0], model.joint_target_kd.numpy())
    np.testing.assert_allclose(
        data.b.numpy()[0], 0.7 * model.joint_target_kd.numpy()
    )


def test_invalid_notification_preserves_gates(test, device):
    model = fixtures.pendulum_pd(device=device).newton_model
    solver = SolverDrake(model)
    drives = solver.convex_solve.constraints["drives"]
    old_gate = drives.data.enabled.numpy().copy()
    model.joint_target_mode.fill_(int(newton.JointTargetMode.NONE))
    model.joint_effort_limit.fill_(-1.0)
    with test.assertRaisesRegex(ValueError, "joint_effort_limit"):
        solver.notify_model_changed(newton.ModelFlags.ALL)
    np.testing.assert_array_equal(drives.data.enabled.numpy(), old_gate)
    with test.assertRaisesRegex(ValueError, "joint_effort_limit"):
        SolverDrake(model)
    model.joint_effort_limit.fill_(np.inf)
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
    np.testing.assert_array_equal(drives.data.enabled.numpy(), 0)


def test_narrow_notifications_update_a_captured_drive(test, device):
    model = fixtures.pendulum_pd(device=device).newton_model
    model.gravity.zero_()
    model.joint_target_mode.fill_(int(newton.JointTargetMode.NONE))
    model.joint_target_kd.fill_(3.0)
    solver = SolverDrake(model)
    state, output = model.state(), model.state()
    state.joint_qd.zero_()
    control = model.control()
    control.joint_target_qd.fill_(0.7)
    solver.step(state, output, control, None, 0.01)
    with wp.ScopedCapture(device=device) as capture:
        solver.step(state, output, control, None, 0.01)
    inertia = (
        float(model.body_inertia.numpy()[-1, 0, 0])
        + float(model.body_mass.numpy()[-1]) * 0.25**2
        + float(model.joint_armature.numpy()[0])
    )
    expected = 0.01 * 3.0 * 0.7 / (inertia + 0.01 * 3.0)
    gate = solver.convex_solve.constraints["drives"].data.enabled
    for flag in (
        newton.ModelFlags.JOINT_DOF_PROPERTIES,
        newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES,
        newton.ModelFlags.ACTUATOR_PROPERTIES,
        newton.ModelFlags.CONSTRAINT_PROPERTIES,
    ):
        with test.subTest(flag=flag):
            model.joint_target_mode.fill_(int(newton.JointTargetMode.NONE))
            solver.notify_model_changed(flag)
            model.joint_target_mode.fill_(int(newton.JointTargetMode.VELOCITY))
            model.joint_effort_limit.fill_(-1.0)
            with test.assertRaises(ValueError):
                solver.notify_model_changed(flag)
            np.testing.assert_array_equal(gate.numpy(), 0)
            model.joint_effort_limit.fill_(np.inf)
            solver.notify_model_changed(flag)
            solver.reset(state, flags=newton.StateFlags.NONE)
            wp.capture_launch(capture.graph)
            np.testing.assert_allclose(
                output.joint_qd.numpy(), expected, rtol=2e-5
            )


for function in (
    test_narrow_notifications_update_a_captured_drive,
    test_modes_match_scalar_momentum_balance,
    test_velocity_control_needs_no_position_target,
    test_invalid_notification_preserves_gates,
):
    add_function_test(
        TestDriveModes,
        function.__name__,
        function,
        devices=get_test_devices(),
        check_output=False,
    )
