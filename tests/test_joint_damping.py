"""Passive viscous joint damping is integrated implicitly in the momentum."""

import unittest

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import SolverDrake
from drake_warp.intake.support import check_supported_drive_parameters
from unittest_utils import add_function_test, get_test_devices


class TestJointDampingValidation(unittest.TestCase):
    def test_damping_must_be_finite_and_nonnegative(self):
        model = fixtures.pendulum_pd(device="cpu").newton_model
        for value in (-1.0, np.inf, np.nan):
            with self.subTest(value=value):
                model.joint_damping.fill_(value)
                with self.assertRaisesRegex(ValueError, "joint_damping"):
                    check_supported_drive_parameters(model)
        model.joint_damping.fill_(2.0)
        check_supported_drive_parameters(model)


def test_damping_matches_implicit_scalar_decay(test, device):
    """One step of a free hinge gives (I + h c) v_{n+1} = I v_n.

    I is the hinge inertia including armature and c the joint damping
    [N·m·s/rad]; this is A v_{n+1} = r with A = I + h c and r = I v_n.

    Gravity, limits, and drives are off, so damping is the only generalized
    force on the revolute DOF.
    """
    model = fixtures.pendulum_pd(device=device).newton_model
    model.gravity.zero_()
    model.joint_limit_ke.zero_()
    model.joint_limit_kd.zero_()
    model.joint_target_mode.fill_(int(newton.JointTargetMode.NONE))
    model.joint_target_ke.zero_()
    model.joint_target_kd.zero_()
    solver = SolverDrake(model)
    state, output = model.state(), model.state()
    v0 = 1.5
    state.joint_qd.fill_(v0)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    control = model.control()
    h = 0.01
    # Revolute axis x, arm COM 0.25 m from the joint, with rotor armature.
    inertia = (
        float(model.body_inertia.numpy()[-1, 0, 0])
        + float(model.body_mass.numpy()[-1]) * 0.25**2
        + float(model.joint_armature.numpy()[0])
    )
    solver.step(state, output, control, None, h)
    np.testing.assert_allclose(output.joint_qd.numpy()[0], v0, rtol=1e-5)
    with wp.ScopedCapture(device=device) as capture:
        solver.step(state, output, control, None, h)
    for captured in (False, True):
        # Includes a coefficient stiff enough that explicit Euler would
        # reverse the velocity (h c / I > 1).
        for damping in (0.0, 0.5, 50.0 * inertia / h):
            model.joint_damping.fill_(damping)
            solver.notify_model_changed(
                newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES
            )
            if captured:
                wp.capture_launch(capture.graph)
            else:
                solver.step(state, output, control, None, h)
            expected = inertia * v0 / (inertia + h * damping)
            np.testing.assert_allclose(
                output.joint_qd.numpy()[0],
                expected,
                rtol=1e-4,
                atol=1e-6,
                err_msg=f"captured={captured}, damping={damping}",
            )


add_function_test(
    TestJointDampingValidation,
    "test_damping_matches_implicit_scalar_decay",
    test_damping_matches_implicit_scalar_decay,
    devices=get_test_devices(),
)


def test_armature_adds_to_the_hinge_inertia_in_the_momentum(test, device):
    """A free hinge with armature keeps its rate; a torque sees I + armature.

    With no damping the solve is A v_{n+1} = (I + a) v_n + h τ, so the rate is
    unchanged without a torque and changes by h τ / (I + a) with one. The rate
    starts nonzero so the armature enters the right-hand side, and the armature
    is a large fraction of the link inertia so a sign error is not subtle.
    """
    model = fixtures.pendulum_pd(device=device).newton_model
    model.gravity.zero_()
    model.joint_limit_ke.zero_()
    model.joint_limit_kd.zero_()
    model.joint_target_mode.fill_(int(newton.JointTargetMode.NONE))
    model.joint_target_ke.zero_()
    model.joint_target_kd.zero_()
    armature = 0.05
    model.joint_armature.fill_(armature)
    solver = SolverDrake(model)
    state, output = model.state(), model.state()
    v0 = 1.5
    state.joint_qd.fill_(v0)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    control = model.control()
    h = 0.01
    # Revolute axis x, arm COM 0.25 m from the joint, with rotor armature.
    inertia = (
        float(model.body_inertia.numpy()[-1, 0, 0])
        + float(model.body_mass.numpy()[-1]) * 0.25**2
        + armature
    )

    solver.step(state, output, control, None, h)
    np.testing.assert_allclose(output.joint_qd.numpy()[0], v0, rtol=1e-5)

    torque = 0.3
    joint_f = np.zeros(model.joint_dof_count, dtype=np.float32)
    joint_f[0] = torque
    control.joint_f.assign(joint_f)
    solver.step(state, output, control, None, h)
    np.testing.assert_allclose(
        output.joint_qd.numpy()[0], v0 + h * torque / inertia, rtol=1e-5
    )


add_function_test(
    TestJointDampingValidation,
    "test_armature_adds_to_the_hinge_inertia_in_the_momentum",
    test_armature_adds_to_the_hinge_inertia_in_the_momentum,
    devices=get_test_devices(),
)
