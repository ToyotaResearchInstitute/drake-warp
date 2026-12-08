"""Model-property notifications, live arrays, and drive-gate updates.

DOF, force, actuator, and constraint notifications refresh device gates.
Other flags can validate properties or refresh topology-dependent state while
leaving drive gates unchanged. See test_drive_modes for narrow-flag replay.
"""

from __future__ import annotations

import unittest
from dataclasses import replace

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import SolverDrake
from drake_warp.params import DrakeParams
from unittest_utils import add_function_test, get_test_devices


class TestDrakeNotifyModelChanged(unittest.TestCase):
    """See the module docstring."""


MAX_CONTACT = 8
DT = 0.005

FLAGS_WITHOUT_DRIVE_REFRESH = (
    newton.ModelFlags.JOINT_PROPERTIES,
    newton.ModelFlags.BODY_PROPERTIES,
    newton.ModelFlags.BODY_INERTIAL_PROPERTIES,
    newton.ModelFlags.SHAPE_PROPERTIES,
    newton.ModelFlags.MODEL_PROPERTIES,
    newton.ModelFlags.TENDON_PROPERTIES,
)


def _config():
    return replace(DrakeParams(), max_rigid_contacts=MAX_CONTACT)


def _pendulum(device):
    """`fixtures.pendulum_pd` and a solver on it."""
    loaded = fixtures.pendulum_pd(device=device, rigid_contact_max=MAX_CONTACT)
    return loaded, SolverDrake(loaded.newton_model, config=_config())


def _start(loaded, solver, *, q=0.0):
    """Put a revolute-only scene at rest at `q` and re-seed the warm start."""
    state = loaded.newton_state
    state.joint_q.assign(np.full_like(state.joint_q.numpy(), q))
    state.joint_qd.zero_()
    solver.reset_runtime_state()


def _step(solver, loaded, n=1):
    """Step `n` times without contacts; return `(joint_q, joint_qd)`."""
    model = loaded.newton_model
    state_in, state_out = loaded.newton_state, model.state()
    for _ in range(n):
        solver.step(state_in, state_out, loaded.newton_control, None, DT)
        state_in, state_out = state_out, state_in
    loaded.newton_state = state_in
    return state_in.joint_q.numpy().copy(), state_in.joint_qd.numpy().copy()


# --- drive-gate updates -----------------------------------------------------


def test_joint_dof_properties_arms_a_newly_installed_drive(test, device):
    """Arm a newly installed drive only once `JOINT_DOF_PROPERTIES` is notified.

    The device gate is initialized at construction, so the in-place write
    alone leaves the row cleared and the arm at rest; the notify re-derives it
    and the next step drives the joint toward its target.
    """
    loaded = fixtures.pendulum_pd(device=device, rigid_contact_max=MAX_CONTACT)
    model, control = loaded.newton_model, loaded.newton_control
    mode0 = model.joint_target_mode.numpy().copy()
    model.joint_target_mode.fill_(int(newton.JointTargetMode.NONE))
    solver = SolverDrake(model, config=_config())
    drives = solver.convex_solve.constraints["drives"]
    control.joint_target_q.assign(
        np.full_like(control.joint_target_q.numpy(), 0.6)
    )

    model.joint_target_mode.assign(mode0)
    _start(loaded, solver)
    _, qd = _step(solver, loaded)
    assert drives._gate is False
    assert drives.data.active.numpy()[0, 0] == 0
    np.testing.assert_allclose(qd, 0.0, atol=1e-7)

    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
    assert drives._gate is True
    _start(loaded, solver)
    _, qd = _step(solver, loaded)
    assert drives.data.active.numpy()[0, 0] == 1
    assert qd[0] > 0.0


def test_all_refreshes_the_gates(test, device):
    """`ModelFlags.ALL` refreshes the gates.

    It includes `JOINT_DOF_PROPERTIES`.
    """
    loaded, solver = _pendulum(device)
    model = loaded.newton_model
    drives = solver.convex_solve.constraints["drives"]
    assert drives._gate is True
    model.joint_target_mode.fill_(int(newton.JointTargetMode.NONE))
    solver.notify_model_changed(newton.ModelFlags.ALL)
    assert drives._gate is False


def test_unknown_flag_bits_are_accepted_and_inert(test, device):
    """Unknown flag bits and zero are accepted and refresh nothing."""
    loaded, solver = _pendulum(device)
    model = loaded.newton_model
    drives = solver.convex_solve.constraints["drives"]
    model.joint_target_mode.fill_(int(newton.JointTargetMode.NONE))
    solver.notify_model_changed(1 << 20)
    solver.notify_model_changed(0)
    assert drives._gate is True


# --- the no-op flags, both ways -----------------------------------------------


def test_unrelated_flag_does_not_refresh_drive_gates(test, device, flag):
    """Only `JOINT_DOF_PROPERTIES` refreshes the drive gate.

    The gate is unchanged under `flag`.
    """
    loaded, solver = _pendulum(device)
    model = loaded.newton_model
    drives = solver.convex_solve.constraints["drives"]
    assert drives._gate is True
    model.joint_target_mode.fill_(int(newton.JointTargetMode.NONE))
    solver.notify_model_changed(flag)
    assert drives._gate is True
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
    assert drives._gate is False


def test_no_op_flag_leaves_the_step_unchanged(test, device, flag):
    """A notify with no model write leaves the step unchanged."""
    loaded, solver = _pendulum(device)
    _start(loaded, solver, q=0.3)
    _step(solver, loaded)
    q_plain, qd_plain = _step(solver, loaded)

    _start(loaded, solver, q=0.3)
    _step(solver, loaded)
    solver.notify_model_changed(flag)
    q_notified, qd_notified = _step(solver, loaded)
    np.testing.assert_array_equal(q_notified, q_plain)
    np.testing.assert_array_equal(qd_notified, qd_plain)


def _with_and_without_notify(loaded, solver, flag, *, q=0.0):
    """Step once from rest after a model write, with and without notify.

    Returns `joint_qd` from both runs.
    """
    _start(loaded, solver, q=q)
    _, qd_plain = _step(solver, loaded)
    _start(loaded, solver, q=q)
    solver.notify_model_changed(flag)
    _, qd_notified = _step(solver, loaded)
    np.testing.assert_array_equal(qd_notified, qd_plain)
    return qd_plain


def test_joint_properties_root_transform_is_live(test, device):
    """An in-place `joint_X_p` edit moves the articulation next step.

    This holds with or without a notify.
    """
    loaded, solver = _pendulum(device)
    model = loaded.newton_model
    _start(loaded, solver)
    _step(solver, loaded)
    before = loaded.newton_state.body_q.numpy().copy()

    X_p = model.joint_X_p.numpy()
    X_p[0, 0] += (
        0.1  # The fixed anchor joint is the root; translate it along x.
    )
    model.joint_X_p.assign(X_p)
    solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
    _step(solver, loaded)
    after = loaded.newton_state.body_q.numpy()
    # Both bodies hang under the anchor, so both translate by exactly the offset.
    np.testing.assert_allclose(after[:, 0] - before[:, 0], 0.1, atol=1e-6)
    np.testing.assert_allclose(after[:, 1:], before[:, 1:], atol=1e-6)


def test_validation_only_notify_is_capturable(test, device):
    """Validation-only flags may be notified inside a captured step.

    The replay matches an eager step. A flag that needs a host-side refresh
    raises during capture instead of failing in a device-to-host copy.
    """
    loaded, solver = _pendulum(device)
    _start(loaded, solver, q=0.3)
    _, qd_eager = _step(solver, loaded)

    _start(loaded, solver, q=0.3)
    state_in, state_out = loaded.newton_state, loaded.newton_model.state()
    with wp.ScopedCapture(device=device) as capture:
        solver.notify_model_changed(
            newton.ModelFlags.JOINT_PROPERTIES
            | newton.ModelFlags.SHAPE_PROPERTIES
            | newton.ModelFlags.MODEL_PROPERTIES
        )
        solver.step(state_in, state_out, loaded.newton_control, None, DT)
    _start(loaded, solver, q=0.3)
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(state_out.joint_qd.numpy(), qd_eager)

    for flag in (
        newton.ModelFlags.BODY_PROPERTIES,
        newton.ModelFlags.JOINT_DOF_PROPERTIES,
    ):
        with (
            test.assertRaises(RuntimeError, msg=flag.name),
            wp.ScopedCapture(device=device),
        ):
            solver.notify_model_changed(flag)


def test_body_properties_notify_is_inert(test, device):
    """`BODY_PROPERTIES` changes nothing when `body_flags` are unchanged."""
    loaded, solver = _pendulum(device)
    _start(loaded, solver, q=0.3)
    _, qd_plain = _step(solver, loaded)
    _start(loaded, solver, q=0.3)
    solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
    _, qd_notified = _step(solver, loaded)
    np.testing.assert_array_equal(qd_notified, qd_plain)
    assert abs(qd_plain[0]) > 0.0


def test_body_inertial_properties_are_live(test, device):
    """Scaling `body_inertia` in place slows the swing by that factor.

    This holds with or without a notify.

    The pendulum is unconstrained, so one step from rest is exact:
    v = h τ / (I_yy + m l²), with τ the gravity torque and l = 0.5 m.
    """
    loaded = fixtures.velocity_limited_pendulum(
        velocity_limit=None, device=device, rigid_contact_max=MAX_CONTACT
    )
    model = loaded.newton_model
    solver = SolverDrake(model, config=_config())
    m = float(model.body_mass.numpy()[0])
    inertia0 = float(model.body_inertia.numpy()[0][1, 1])

    _start(loaded, solver)
    _, qd0 = _step(solver, loaded)
    model.body_inertia.assign(model.body_inertia.numpy() * 10.0)
    qd1 = _with_and_without_notify(
        loaded, solver, newton.ModelFlags.BODY_INERTIAL_PROPERTIES
    )
    expected_ratio = (inertia0 + m * 0.25) / (10.0 * inertia0 + m * 0.25)
    np.testing.assert_allclose(qd1[0] / qd0[0], expected_ratio, rtol=1e-4)


def test_model_properties_gravity_is_live(test, device):
    """Zeroing `gravity` in place stops the swing, notify or not."""
    loaded = fixtures.velocity_limited_pendulum(
        velocity_limit=None, device=device, rigid_contact_max=MAX_CONTACT
    )
    model = loaded.newton_model
    solver = SolverDrake(model, config=_config())
    _start(loaded, solver)
    _, qd0 = _step(solver, loaded)
    assert abs(qd0[0]) > 1e-3

    model.gravity.assign(np.zeros_like(model.gravity.numpy()))
    qd1 = _with_and_without_notify(
        loaded, solver, newton.ModelFlags.MODEL_PROPERTIES
    )
    np.testing.assert_allclose(qd1, 0.0, atol=1e-7)


def test_shape_properties_friction_stays_aliased(test, device):
    """Friction stays aliased to `model.shape_material_mu`.

    `SHAPE_PROPERTIES` does not rebind it.

    The notify rebinds nothing, so a value written into the model's array is
    what the kernels are handed on the next step.
    """
    loaded = fixtures.free_cube(device=device, rigid_contact_max=MAX_CONTACT)
    model = loaded.newton_model
    solver = SolverDrake(model, config=_config())
    assert solver.contact.contact_shape_mu.ptr == model.shape_material_mu.ptr

    model.shape_material_mu.assign(
        np.full_like(model.shape_material_mu.numpy(), 0.125)
    )
    solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
    assert solver.contact.contact_shape_mu.ptr == model.shape_material_mu.ptr
    np.testing.assert_allclose(solver.contact.contact_shape_mu.numpy(), 0.125)


def test_constraint_properties_mimic_coefficients_are_live(test, device):
    """In-place mimic coefficient and leader edits reach the coupler.

    `joint_mimic_coeffs` and `joint_mimic_joint` are read with or without a
    notify.
    """
    model = fixtures.mimic_chain(device=device)
    solver = SolverDrake(model, config=_config())
    couplers = solver.convex_solve.constraints["couplers"].data
    state, control = model.state(), model.control()

    def step():
        solver.step(state, model.state(), control, None, DT)

    step()
    assert couplers.active.numpy()[0, 0] == 1
    np.testing.assert_allclose(couplers.coef1.numpy()[0, 0], 1.0)

    leader = model.joint_mimic_joint.numpy().copy()
    follower = int(np.flatnonzero(leader >= 0)[0])
    coeffs = model.joint_mimic_coeffs.numpy().copy()
    coeffs[follower, 1] = 2.0
    model.joint_mimic_coeffs.assign(coeffs)
    solver.notify_model_changed(newton.ModelFlags.CONSTRAINT_PROPERTIES)
    step()
    np.testing.assert_allclose(couplers.coef1.numpy()[0, 0], 2.0)

    leader[follower] = -1
    model.joint_mimic_joint.assign(leader)
    step()  # No notify: the leader is read by the build kernel itself.
    assert couplers.active.numpy()[0, 0] == 0


def test_dof_notify_rejects_limits_construction_rejects(test, device):
    """A DOF notify applies the construction-time limit checks.

    Position and velocity limits on a BALL joint are rejected at
    construction. Writing either into a live model and notifying a DOF flag
    must raise too, rather than leaving the limit unenforced.
    """
    model = fixtures.ball_joint_model(device=device)
    solver = SolverDrake(model, config=_config())
    lower = model.joint_limit_lower.numpy().copy()
    upper = model.joint_limit_upper.numpy().copy()
    vmax = model.joint_velocity_limit.numpy().copy()

    def restore():
        model.joint_limit_lower.assign(lower)
        model.joint_limit_upper.assign(upper)
        model.joint_velocity_limit.assign(vmax)

    def set_position_limit():
        model.joint_limit_lower.fill_(-0.5)
        model.joint_limit_upper.fill_(0.5)

    def set_velocity_limit():
        model.joint_velocity_limit.fill_(1.0)

    for edit in (set_position_limit, set_velocity_limit):
        edit()
        with test.assertRaises(NotImplementedError):
            SolverDrake(model, config=_config())
        for flag in (
            newton.ModelFlags.JOINT_DOF_PROPERTIES,
            newton.ModelFlags.CONSTRAINT_PROPERTIES,
        ):
            with test.assertRaises(NotImplementedError):
                solver.notify_model_changed(flag)
        restore()
        solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)


devices = get_test_devices()

for _name, _fn in (
    (
        "test_joint_dof_properties_arms_a_newly_installed_drive",
        test_joint_dof_properties_arms_a_newly_installed_drive,
    ),
    ("test_all_refreshes_the_gates", test_all_refreshes_the_gates),
    (
        "test_unknown_flag_bits_are_accepted_and_inert",
        test_unknown_flag_bits_are_accepted_and_inert,
    ),
    (
        "test_joint_properties_root_transform_is_live",
        test_joint_properties_root_transform_is_live,
    ),
    (
        "test_validation_only_notify_is_capturable",
        test_validation_only_notify_is_capturable,
    ),
    (
        "test_body_properties_notify_is_inert",
        test_body_properties_notify_is_inert,
    ),
    (
        "test_body_inertial_properties_are_live",
        test_body_inertial_properties_are_live,
    ),
    (
        "test_model_properties_gravity_is_live",
        test_model_properties_gravity_is_live,
    ),
    (
        "test_shape_properties_friction_stays_aliased",
        test_shape_properties_friction_stays_aliased,
    ),
    (
        "test_constraint_properties_mimic_coefficients_are_live",
        test_constraint_properties_mimic_coefficients_are_live,
    ),
    (
        "test_dof_notify_rejects_limits_construction_rejects",
        test_dof_notify_rejects_limits_construction_rejects,
    ),
):
    add_function_test(TestDrakeNotifyModelChanged, _name, _fn, devices=devices)

for _flag in FLAGS_WITHOUT_DRIVE_REFRESH:
    add_function_test(
        TestDrakeNotifyModelChanged,
        f"test_unrelated_flag_does_not_refresh_drive_gates_{_flag.name.lower()}",
        test_unrelated_flag_does_not_refresh_drive_gates,
        devices=devices,
        flag=_flag,
    )
    add_function_test(
        TestDrakeNotifyModelChanged,
        f"test_no_op_flag_leaves_the_step_unchanged_{_flag.name.lower()}",
        test_no_op_flag_leaves_the_step_unchanged,
        devices=devices,
        flag=_flag,
    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
