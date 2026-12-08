"""In-place changes to a `newton.Model` after solver construction.

Domain randomization writes new mass, friction, gains or gravity into the
model's own `wp.array`s and then calls `SolverDrake.notify_model_changed`. The
kernels read the model's arrays every step, so most writes take effect without
the notify; these tests guard against a construction-time snapshot that would
turn randomization into a no-op.

The drive and limit gates derived from those arrays are the exception;
`notify_model_changed(JOINT_DOF_PROPERTIES)` refreshes them.
"""

from __future__ import annotations

import unittest
from dataclasses import replace

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import SolverDrake
from drake_warp.constraints.pairs import BodyPairBuildContext
from drake_warp.params import DrakeParams
from unittest_utils import add_function_test, get_test_devices


class TestDrakeModelChanges(unittest.TestCase):
    """See the module docstring."""


NUM_ENVS = 2
MAX_CONTACT = 8
DT = 0.005

CUBE_HALF = 0.02
CUBE_Z = 0.019  # 1 mm penetration of the bottom face.
CUBE_XY = (0.35, 0.0)


def _scene(device):
    loaded = fixtures.free_cube(
        device=device,
        rigid_contact_max=MAX_CONTACT * NUM_ENVS,
        num_worlds=NUM_ENVS,
    )
    state = loaded.newton_state
    joint_q = state.joint_q.numpy()
    joint_qd = state.joint_qd.numpy()
    for env in range(NUM_ENVS):
        joint_q[env * 7 : env * 7 + 7] = [*CUBE_XY, CUBE_Z, 0.0, 0.0, 0.0, 1.0]
        joint_qd[env * 6 : env * 6 + 6] = [0.4, -0.2, 0.1, 0.0, 0.0, 0.0]
    state.joint_q.assign(joint_q)
    state.joint_qd.assign(joint_qd)
    return loaded


def _corner_contacts(device, model):
    """4 bottom-face corner contacts per env, ground as shape0."""
    ground_shape, cube_shapes = fixtures.find_shapes(model)
    entries = []
    for env in range(NUM_ENVS):
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                local = (sx * CUBE_HALF, sy * CUBE_HALF, -CUBE_HALF)
                world = (CUBE_XY[0] + local[0], CUBE_XY[1] + local[1], 0.0)
                entries.append(
                    (
                        ground_shape,
                        cube_shapes[env],
                        world,
                        local,
                        (0.0, 0.0, 1.0),
                    )
                )
    return fixtures.make_contacts(device, MAX_CONTACT * NUM_ENVS, entries)


def _pair_mu(solver, loaded, contacts, device):
    """Return the unique `pair_mu` values the kernels read this step."""
    solver.dynamics.compute(loaded.newton_state, loaded.newton_control, DT)
    solver.body_pair_constraints.build(
        BodyPairBuildContext(contacts=contacts, dt=DT)
    )
    wp.synchronize_device(device)
    mu = solver.contact.data.pair_mu.numpy()[:, :4]
    return np.unique(np.round(mu, 6))


# --- friction ---------------------------------------------------------------


def test_shape_friction_array_is_the_model_s_own(test, device):
    """The patch builder holds `model.shape_material_mu`, not a copy."""
    loaded = _scene(device)
    solver = SolverDrake(
        loaded.newton_model,
        config=replace(DrakeParams(), max_rigid_contacts=MAX_CONTACT),
    )
    assert (
        solver.contact.contact_shape_mu.ptr
        == loaded.newton_model.shape_material_mu.ptr
    )


def test_friction_written_into_the_model_reaches_the_kernels(test, device):
    """Friction written into the model reaches `pair_mu` next step."""
    loaded = _scene(device)
    model = loaded.newton_model
    solver = SolverDrake(
        model, config=replace(DrakeParams(), max_rigid_contacts=MAX_CONTACT)
    )
    contacts = _corner_contacts(device, model)

    before = _pair_mu(solver, loaded, contacts, device)
    assert before.size > 0 and np.all(before > 0.0)

    # Write the model array in place, as `randomize_rigid_body_material` does.
    mu = model.shape_material_mu.numpy()
    mu[:] = 0.001
    model.shape_material_mu.assign(mu)
    solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)

    after = _pair_mu(solver, loaded, contacts, device)
    # Both shapes at 0.001 combine (harmonic mean) back to 0.001.
    np.testing.assert_allclose(after, [0.001], atol=1e-6)


def test_friction_is_live_without_any_notify(test, device):
    """A friction change takes effect without `notify_model_changed`."""
    loaded = _scene(device)
    model = loaded.newton_model
    solver = SolverDrake(
        model, config=replace(DrakeParams(), max_rigid_contacts=MAX_CONTACT)
    )
    contacts = _corner_contacts(device, model)
    _pair_mu(solver, loaded, contacts, device)

    mu = model.shape_material_mu.numpy()
    mu[:] = 0.25
    model.shape_material_mu.assign(mu)
    # No `notify_model_changed` call.
    np.testing.assert_allclose(
        _pair_mu(solver, loaded, contacts, device), [0.25], atol=1e-6
    )


# --- inertial and global properties -----------------------------------------


def _step(solver, loaded, contacts, device, n=3):
    model = loaded.newton_model
    state_in = loaded.newton_state
    state_out = model.state()
    for _ in range(n):
        state_in.clear_forces()
        solver.step(state_in, state_out, loaded.newton_control, contacts, DT)
        state_in, state_out = state_out, state_in
    wp.synchronize_device(device)
    loaded.newton_state = state_in
    return state_in.body_qd.numpy().copy()


def test_inertial_and_global_properties_are_read_live(
    test, device, field, scale
):
    """Mass, inertia and gravity are read from the model's arrays every step.

    Nothing caches them, so `notify_model_changed` has nothing to do for
    `BODY_INERTIAL_PROPERTIES` or `MODEL_PROPERTIES`.
    """
    loaded = _scene(device)
    model = loaded.newton_model
    solver = SolverDrake(
        model, config=replace(DrakeParams(), max_rigid_contacts=MAX_CONTACT)
    )
    contacts = _corner_contacts(device, model)

    before = _step(solver, loaded, contacts, device)
    arr = getattr(model, field)
    arr.assign(arr.numpy() * scale)
    after = _step(solver, loaded, contacts, device)
    assert not np.allclose(before, after, atol=1e-6)


# --- per-dof constraint gates -----------------------------------------------


def test_joint_dof_notify_refreshes_the_pd_gate(test, device):
    """Notify before installing an actuator into a model with no drive rows."""
    loaded = fixtures.pendulum_pd(device=device, num_worlds=NUM_ENVS)
    model = loaded.newton_model
    modes = model.joint_target_mode.numpy().copy()
    model.joint_target_mode.fill_(int(newton.JointTargetMode.NONE))
    solver = SolverDrake(
        model, config=replace(DrakeParams(), max_rigid_contacts=MAX_CONTACT)
    )
    assert solver.convex_solve.constraints["drives"]._gate is False
    model.joint_target_mode.assign(modes)
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
    assert solver.convex_solve.constraints["drives"]._gate is True


def test_unrelated_flags_leave_the_gates_alone(test, device):
    """An inertial-property notification does not alter drive gates."""
    loaded = fixtures.pendulum_pd(device=device, num_worlds=NUM_ENVS)
    model = loaded.newton_model
    solver = SolverDrake(
        model, config=replace(DrakeParams(), max_rigid_contacts=MAX_CONTACT)
    )
    assert solver.convex_solve.constraints["drives"]._gate is True

    model.joint_target_ke.assign(np.zeros_like(model.joint_target_ke.numpy()))
    model.joint_target_kd.assign(np.zeros_like(model.joint_target_kd.numpy()))
    solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES)
    assert solver.convex_solve.constraints["drives"]._gate is True


def test_joint_dof_notify_refreshes_the_velocity_limit_gate(test, device):
    """`notify_model_changed` arms the velocity-limit gate.

    The flag is `JOINT_DOF_PROPERTIES`.

    The fixture has no position limits and no gains, so the velocity gate is
    the only one that can arm the per-dof kernel.
    """
    loaded = fixtures.velocity_limited_pendulum(
        velocity_limit=None, device=device, rigid_contact_max=MAX_CONTACT
    )
    model = loaded.newton_model
    solver = SolverDrake(
        model, config=replace(DrakeParams(), max_rigid_contacts=MAX_CONTACT)
    )
    cs = solver.convex_solve
    assert cs.constraints["limits"]._velocity_gate is False

    model.joint_velocity_limit.assign(
        np.full_like(model.joint_velocity_limit.numpy(), 2.0)
    )
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
    assert cs.constraints["limits"]._velocity_gate is True

    # The limit value is read from the model array, so the refreshed gate suffices.
    solver.step(
        loaded.newton_state, model.state(), loaded.newton_control, None, 0.005
    )
    wp.synchronize_device(device)
    np.testing.assert_allclose(
        cs.constraints["limits"].data.vhat_lower.numpy()[0, 0],
        -2.0,
        rtol=1e-06,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        cs.constraints["limits"].data.vhat_upper.numpy()[0, 0],
        -2.0,
        rtol=1e-06,
        atol=1e-12,
    )


def test_velocity_limit_value_is_read_live(test, device):
    """A `joint_velocity_limit` written in place is read without a notify.

    Only the gate is derived at notify time; the kernel reads the limit array
    every step.
    """
    loaded = fixtures.velocity_limited_pendulum(
        velocity_limit=2.0, device=device, rigid_contact_max=MAX_CONTACT
    )
    model = loaded.newton_model
    solver = SolverDrake(
        model, config=replace(DrakeParams(), max_rigid_contacts=MAX_CONTACT)
    )
    cs = solver.convex_solve

    model.joint_velocity_limit.assign(
        np.full_like(model.joint_velocity_limit.numpy(), 0.5)
    )
    solver.step(
        loaded.newton_state, model.state(), loaded.newton_control, None, 0.005
    )
    wp.synchronize_device(device)
    np.testing.assert_allclose(
        cs.constraints["limits"].data.vhat_lower.numpy()[0, 0],
        -0.5,
        rtol=1e-06,
        atol=1e-12,
    )


# --- per-dof and inertial values, read live off the model ---------------------


def _rest(loaded, solver):
    """Put a revolute-only scene at rest at q = 0 and re-seed the warm start."""
    state = loaded.newton_state
    state.joint_q.zero_()
    state.joint_qd.zero_()
    solver.reset_runtime_state()


def _step_once(solver, loaded):
    """Step once without contacts; return the new `joint_qd`."""
    state_out = loaded.newton_model.state()
    solver.step(loaded.newton_state, state_out, loaded.newton_control, None, DT)
    return state_out.joint_qd.numpy().copy()


def _swing_rate(model):
    """|v| after one implicit step from rest of `velocity_limited_pendulum`.

    The hinge is at the world origin about +y and the body origin 0.5 m along
    -x, so the COM sits at `(-0.5, 0, 0) + body_com` at q = 0. With no
    constraint the solve is exact: v = h m g |x| / (I_yy + m (x² + z²) + a),
    with COM offset (x, z) from the hinge and armature a.
    """
    m = float(model.body_mass.numpy()[0])
    inertia = float(model.body_inertia.numpy()[0][1, 1])
    com = np.asarray(model.body_com.numpy()[0], dtype=np.float64)
    armature = float(model.joint_armature.numpy()[0])
    g = float(
        np.linalg.norm(
            np.asarray(model.gravity.numpy(), dtype=np.float64).reshape(-1)[:3]
        )
    )
    x, z = -0.5 + com[0], com[2]
    return DT * m * g * abs(x) / (inertia + m * (x * x + z * z) + armature)


def test_joint_armature_is_read_live(test, device):
    """An in-place `joint_armature` slows the first swing, no notify.

    The dynamics matrix adds the model's `joint_armature` to each DOF's
    diagonal on every step.
    """
    loaded = fixtures.velocity_limited_pendulum(
        velocity_limit=None, device=device, rigid_contact_max=MAX_CONTACT
    )
    model = loaded.newton_model
    solver = SolverDrake(
        model, config=replace(DrakeParams(), max_rigid_contacts=MAX_CONTACT)
    )

    _rest(loaded, solver)
    qd_bare = float(_step_once(solver, loaded)[0])
    np.testing.assert_allclose(abs(qd_bare), _swing_rate(model), rtol=1e-4)

    model.joint_armature.assign(np.full_like(model.joint_armature.numpy(), 1.0))
    _rest(loaded, solver)
    qd_armature = float(_step_once(solver, loaded)[0])
    np.testing.assert_allclose(abs(qd_armature), _swing_rate(model), rtol=1e-4)
    assert abs(qd_armature) < 0.5 * abs(qd_bare)


def test_body_com_is_read_live(test, device, com_x):
    """An in-place `body_com` moves the gravity lever arm, no notify.

    `com_x = -0.5` doubles the lever arm; `com_x = 0.5` puts the COM on the
    hinge, where gravity has no torque and the pendulum must not move.
    """
    loaded = fixtures.velocity_limited_pendulum(
        velocity_limit=None, device=device, rigid_contact_max=MAX_CONTACT
    )
    model = loaded.newton_model
    solver = SolverDrake(
        model, config=replace(DrakeParams(), max_rigid_contacts=MAX_CONTACT)
    )
    _rest(loaded, solver)
    qd_centred = float(_step_once(solver, loaded)[0])

    model.body_com.assign(np.array([[com_x, 0.0, 0.0]], dtype=np.float32))
    _rest(loaded, solver)
    qd_shifted = float(_step_once(solver, loaded)[0])
    np.testing.assert_allclose(
        abs(qd_shifted), _swing_rate(model), rtol=1e-4, atol=1e-7
    )
    assert not np.isclose(qd_shifted, qd_centred, rtol=1e-3)


def _arm_hinge_inertia(model):
    """`pendulum_pd`'s arm inertia about its hinge: I_xx + m l², l = 0.25 m."""
    arm = int(model.body_count) - 1
    m = float(model.body_mass.numpy()[arm])
    inertia = float(model.body_inertia.numpy()[arm][0, 0])
    return inertia + m * 0.25**2


def test_effort_limit_saturation_gives_limit_over_inertia(test, device):
    """A saturated drive accelerates the arm at `joint_effort_limit`/I.

    Each limit is written in place.

    A far target makes the PD force exceed the limit, so the drive delivers the
    impulse h e and the arm, hanging at rest with no gravity torque, picks up v
    = h e / I. The second limit is written after the first step and read with no
    notify.
    """
    loaded = fixtures.pendulum_pd(device=device, rigid_contact_max=MAX_CONTACT)
    model, control = loaded.newton_model, loaded.newton_control
    solver = SolverDrake(
        model, config=replace(DrakeParams(), max_rigid_contacts=MAX_CONTACT)
    )
    control.joint_target_q.assign(
        np.full_like(control.joint_target_q.numpy(), 50.0)
    )
    inertia = _arm_hinge_inertia(model)

    for limit in (0.5, 0.25):
        model.joint_effort_limit.assign(
            np.full_like(model.joint_effort_limit.numpy(), limit)
        )
        _rest(loaded, solver)
        qd = float(_step_once(solver, loaded)[0])
        np.testing.assert_allclose(qd / DT, limit / inertia, rtol=1e-4)
        np.testing.assert_allclose(
            solver.convex_solve.dof_impulse.numpy()[0, 0], DT * limit, rtol=1e-5
        )


def test_joint_target_gains_are_read_live(test, device):
    """The drive follows in-place `joint_target_ke`/`joint_target_kd`.

    No notify is needed.

    The row stiffness is h kp + kd and the bias kp (q_target - q), both taken
    from the model's own arrays each step.
    """
    loaded = fixtures.pendulum_pd(device=device, rigid_contact_max=MAX_CONTACT)
    model, control = loaded.newton_model, loaded.newton_control
    solver = SolverDrake(
        model, config=replace(DrakeParams(), max_rigid_contacts=MAX_CONTACT)
    )
    drives = solver.convex_solve.constraints["drives"].data
    target = 0.6
    control.joint_target_q.assign(
        np.full_like(control.joint_target_q.numpy(), target)
    )

    rates = []
    for kp, kd in ((60.0, 8.0), (600.0, 40.0)):
        model.joint_target_ke.assign(
            np.full_like(model.joint_target_ke.numpy(), kp)
        )
        model.joint_target_kd.assign(
            np.full_like(model.joint_target_kd.numpy(), kd)
        )
        _rest(loaded, solver)
        rates.append(float(_step_once(solver, loaded)[0]))
        np.testing.assert_allclose(
            drives.K.numpy()[0, 0], DT * kp + kd, rtol=1e-6
        )
        np.testing.assert_allclose(
            drives.b.numpy()[0, 0], kp * target, rtol=1e-6
        )
    assert rates[1] > rates[0] > 0.0


def test_joint_target_mode_is_read_live(test, device):
    """The drive follows `joint_target_mode` switched in place.

    It switches between POSITION, NONE and VELOCITY.

    NONE clears the row. POSITION damps toward zero velocity; VELOCITY uses
    only kd and the velocity target, even when kp remains nonzero.
    """
    loaded = fixtures.pendulum_pd(device=device, rigid_contact_max=MAX_CONTACT)
    model, control = loaded.newton_model, loaded.newton_control
    solver = SolverDrake(
        model, config=replace(DrakeParams(), max_rigid_contacts=MAX_CONTACT)
    )
    drives = solver.convex_solve.constraints["drives"].data
    kp, kd, q_target, qd_target = 60.0, 8.0, 0.6, 1.0
    control.joint_target_q.assign(
        np.full_like(control.joint_target_q.numpy(), q_target)
    )
    control.joint_target_qd.assign(
        np.full_like(control.joint_target_qd.numpy(), qd_target)
    )

    def set_mode(mode):
        model.joint_target_mode.assign(
            np.full_like(model.joint_target_mode.numpy(), int(mode))
        )

    _rest(loaded, solver)
    _step_once(solver, loaded)
    assert drives.active.numpy()[0, 0] == 1
    np.testing.assert_allclose(drives.b.numpy()[0, 0], kp * q_target, rtol=1e-6)

    set_mode(newton.JointTargetMode.NONE)
    _rest(loaded, solver)
    qd = float(_step_once(solver, loaded)[0])
    assert drives.active.numpy()[0, 0] == 0
    np.testing.assert_allclose(qd, 0.0, atol=1e-7)

    set_mode(newton.JointTargetMode.VELOCITY)
    _rest(loaded, solver)
    qd = float(_step_once(solver, loaded)[0])
    assert drives.active.numpy()[0, 0] == 1
    np.testing.assert_allclose(drives.K.numpy()[0, 0], kd, rtol=1e-6)
    np.testing.assert_allclose(
        drives.b.numpy()[0, 0], kd * qd_target, rtol=1e-6
    )
    assert qd > 0.0


def test_joint_limits_are_read_live(test, device):
    """The limit bias follows in-place joint limit edits, no notify.

    The limits are `joint_limit_lower` and `joint_limit_upper`.

    Each side's bias is v̂ = -g/(h + τ_d) with τ_d = β max(h, 10⁻⁴ s)/π; a limit
    moved past the current angle is violated and pushes the joint back toward
    it.
    """
    loaded = fixtures.pendulum_pd(device=device, rigid_contact_max=MAX_CONTACT)
    model = loaded.newton_model
    solver = SolverDrake(
        model, config=replace(DrakeParams(), max_rigid_contacts=MAX_CONTACT)
    )
    limits = solver.convex_solve.constraints["limits"].data
    denom = DT + solver.config.beta * max(DT, 1e-4) / np.pi

    def set_limits(lower, upper):
        model.joint_limit_lower.assign(
            np.full_like(model.joint_limit_lower.numpy(), lower)
        )
        model.joint_limit_upper.assign(
            np.full_like(model.joint_limit_upper.numpy(), upper)
        )

    _rest(loaded, solver)
    _step_once(solver, loaded)
    assert (
        limits.lower_active.numpy()[0, 0] == 1
        and limits.upper_active.numpy()[0, 0] == 1
    )
    np.testing.assert_allclose(
        limits.vhat_lower.numpy()[0, 0], -1.2 / denom, rtol=1e-5
    )
    np.testing.assert_allclose(
        limits.vhat_upper.numpy()[0, 0], -1.2 / denom, rtol=1e-5
    )

    set_limits(-1.2, -0.2)
    _rest(loaded, solver)
    qd = float(_step_once(solver, loaded)[0])
    np.testing.assert_allclose(
        limits.vhat_upper.numpy()[0, 0], 0.2 / denom, rtol=1e-5
    )
    assert qd < 0.0

    set_limits(0.3, 1.2)
    _rest(loaded, solver)
    qd = float(_step_once(solver, loaded)[0])
    np.testing.assert_allclose(
        limits.vhat_lower.numpy()[0, 0], 0.3 / denom, rtol=1e-5
    )
    assert qd > 0.0


def test_joint_target_q_is_read_live(test, device, fixture):
    """The drive bias follows `control.joint_target_q` between steps.

    `joint_target_q` is indexed per joint while the drive rows are per DOF, and
    the gather is redone every step. In the floating-base fixture the hinge
    target slot is one past its DOF, which exposes a stale gather.
    """
    loaded = getattr(fixtures, fixture)(
        device=device, rigid_contact_max=MAX_CONTACT
    )
    model, state, control = (
        loaded.newton_model,
        loaded.newton_state,
        loaded.newton_control,
    )
    solver = SolverDrake(
        model, config=replace(DrakeParams(), max_rigid_contacts=MAX_CONTACT)
    )
    drives = solver.convex_solve.constraints["drives"].data

    hinge = int(model.joint_count) - 1
    dof = int(model.joint_qd_start.numpy()[hinge])
    slot = int(model.joint_q_start.numpy()[hinge])
    coord = int(model.joint_q_start.numpy()[hinge])
    q0 = float(state.joint_q.numpy()[coord])
    kp = float(model.joint_target_ke.numpy()[dof])
    assert kp > 0.0

    for target in (0.4, -0.9):
        targets = control.joint_target_q.numpy()
        targets[slot] = target
        control.joint_target_q.assign(targets)
        # The same input state each time, so only the target moves the bias.
        solver.step(state, model.state(), control, None, DT)
        np.testing.assert_allclose(
            drives.b.numpy()[0, dof], kp * (target - q0), rtol=1e-5
        )


devices = get_test_devices()

add_function_test(
    TestDrakeModelChanges,
    "test_shape_friction_array_is_the_model_s_own",
    test_shape_friction_array_is_the_model_s_own,
    devices=devices,
)
add_function_test(
    TestDrakeModelChanges,
    "test_friction_written_into_the_model_reaches_the_kernels",
    test_friction_written_into_the_model_reaches_the_kernels,
    devices=devices,
)
add_function_test(
    TestDrakeModelChanges,
    "test_friction_is_live_without_any_notify",
    test_friction_is_live_without_any_notify,
    devices=devices,
)
add_function_test(
    TestDrakeModelChanges,
    "test_inertial_and_global_properties_are_read_live_body_mass_50_0",
    test_inertial_and_global_properties_are_read_live,
    devices=devices,
    field="body_mass",
    scale=50.0,
)
add_function_test(
    TestDrakeModelChanges,
    "test_inertial_and_global_properties_are_read_live_body_inertia_50_0",
    test_inertial_and_global_properties_are_read_live,
    devices=devices,
    field="body_inertia",
    scale=50.0,
)
add_function_test(
    TestDrakeModelChanges,
    "test_inertial_and_global_properties_are_read_live_gravity_0_0",
    test_inertial_and_global_properties_are_read_live,
    devices=devices,
    field="gravity",
    scale=0.0,
)
add_function_test(
    TestDrakeModelChanges,
    "test_joint_dof_notify_refreshes_the_pd_gate",
    test_joint_dof_notify_refreshes_the_pd_gate,
    devices=devices,
)
add_function_test(
    TestDrakeModelChanges,
    "test_unrelated_flags_leave_the_gates_alone",
    test_unrelated_flags_leave_the_gates_alone,
    devices=devices,
)
add_function_test(
    TestDrakeModelChanges,
    "test_joint_dof_notify_refreshes_the_velocity_limit_gate",
    test_joint_dof_notify_refreshes_the_velocity_limit_gate,
    devices=devices,
)
add_function_test(
    TestDrakeModelChanges,
    "test_velocity_limit_value_is_read_live",
    test_velocity_limit_value_is_read_live,
    devices=devices,
)
add_function_test(
    TestDrakeModelChanges,
    "test_joint_armature_is_read_live",
    test_joint_armature_is_read_live,
    devices=devices,
)
add_function_test(
    TestDrakeModelChanges,
    "test_body_com_is_read_live_doubled_lever_arm",
    test_body_com_is_read_live,
    devices=devices,
    com_x=-0.5,
)
add_function_test(
    TestDrakeModelChanges,
    "test_body_com_is_read_live_com_on_the_hinge",
    test_body_com_is_read_live,
    devices=devices,
    com_x=0.5,
)
add_function_test(
    TestDrakeModelChanges,
    "test_effort_limit_saturation_gives_limit_over_inertia",
    test_effort_limit_saturation_gives_limit_over_inertia,
    devices=devices,
)
add_function_test(
    TestDrakeModelChanges,
    "test_joint_target_gains_are_read_live",
    test_joint_target_gains_are_read_live,
    devices=devices,
)
add_function_test(
    TestDrakeModelChanges,
    "test_joint_target_mode_is_read_live",
    test_joint_target_mode_is_read_live,
    devices=devices,
)
add_function_test(
    TestDrakeModelChanges,
    "test_joint_limits_are_read_live",
    test_joint_limits_are_read_live,
    devices=devices,
)
add_function_test(
    TestDrakeModelChanges,
    "test_joint_target_q_is_read_live_pendulum",
    test_joint_target_q_is_read_live,
    devices=devices,
    fixture="pendulum_pd",
)
add_function_test(
    TestDrakeModelChanges,
    "test_joint_target_q_is_read_live_floating_base",
    test_joint_target_q_is_read_live,
    devices=devices,
    fixture="floating_base_pd",
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
