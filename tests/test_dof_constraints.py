"""Per-DOF constraints: PD actuation gains and joint position/velocity limits.

`fixtures.pendulum_pd` is contact-free, so the solve runs purely on per-DOF
constraints and the closed loop settles at the analytic PD/gravity
equilibrium. `fixtures.multi_joints` adds a prismatic slider that gravity
drives onto its lower limit.
"""

from __future__ import annotations

import functools
import unittest
from dataclasses import replace

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import SolverDrake
from drake_warp.intake.maps import dof_index_maps
from drake_warp.params import DrakeParams
from unittest_utils import add_function_test, get_test_devices


def _cache_per_device(build):
    """Memoize a scene builder per device, keyed on its string alias."""
    cached = {}

    @functools.wraps(build)
    def wrapper(device):
        key = str(device)
        if key not in cached:
            cached[key] = build(device)
        return cached[key]

    return wrapper


class TestDrakeDofConstraints(unittest.TestCase):
    """See the module docstring."""


DT = 0.005


@_cache_per_device
def _pendulum(device):
    """PD-driven single pendulum scene and its solver."""
    loaded = fixtures.pendulum_pd(
        device=device, rigid_contact_max=8, num_worlds=1
    )
    solver = SolverDrake(
        loaded.newton_model, config=replace(DrakeParams(), max_rigid_contacts=8)
    )
    return device, loaded, solver


def test_model_has_pd_and_limit_terms(test, device):
    """The PD pendulum arms both its drive and its position limit."""
    _device, _loaded, solver = _pendulum(device)
    drake = solver
    assert drake.convex_solve.constraints["drives"]._gate
    assert drake.convex_solve.constraints["limits"]._position_gate


def test_pd_pendulum_tracks_target(test, device):
    """The closed-loop pendulum settles at its PD equilibrium.

    At rest the drive torque balances gravity about the hinge,

        kp (q_target - q) = m g l sin(q),

    with m the arm mass and l = 0.25 m the hinge-to-COM distance.
    """
    device, loaded, solver = _pendulum(device)
    model, state, control = (
        loaded.newton_model,
        loaded.newton_state,
        loaded.newton_control,
    )
    q_target = 0.6

    tp = loaded.newton_control.joint_target_q.numpy()
    tp[:] = q_target
    loaded.newton_control.joint_target_q.assign(tp)

    joint_q = state.joint_q.numpy()
    joint_q[:] = 0.0
    state.joint_q.assign(joint_q)
    state.joint_qd.assign(np.zeros_like(state.joint_qd.numpy()))

    state_0, state_1 = state, model.state()
    for _ in range(800):
        solver.step(state_0, state_1, control, None, DT)
        state_0, state_1 = state_1, state_0
    wp.synchronize_device(device)

    q = float(state_0.joint_q.numpy()[0])
    qd = float(state_0.joint_qd.numpy()[0])
    assert abs(qd) < 1e-4

    # Steady state: kp (q_target - q) = m g l sin(q) about the hinge
    # (m = arm mass, l = 0.25 m to the arm COM).
    masses = solver.free_motion.model.body_mass.numpy()
    m_arm = masses[-1]
    kp = 60.0
    residual = kp * (q_target - q) - m_arm * 9.81 * 0.25 * np.sin(q)
    np.testing.assert_allclose(residual, 0.0, rtol=1e-06, atol=0.001 * kp)
    assert 0.3 < q < q_target


def test_pd_effort_limit_saturates(test, device):
    """The drive impulse saturates at h · effort_limit."""
    device, loaded, solver = _pendulum(device)
    model, state, control = (
        loaded.newton_model,
        loaded.newton_state,
        loaded.newton_control,
    )
    cs = solver.convex_solve

    # A far-away target makes the unsaturated impulse exceed the limit.
    tp = loaded.newton_control.joint_target_q.numpy()
    tp[:] = 50.0
    loaded.newton_control.joint_target_q.assign(tp)
    effort = loaded.newton_model.joint_effort_limit.numpy()
    effort_orig = effort.copy()
    effort[:] = 0.5
    loaded.newton_model.joint_effort_limit.assign(effort)
    try:
        joint_q = state.joint_q.numpy()
        joint_q[:] = 0.0
        state.joint_q.assign(joint_q)
        state.joint_qd.assign(np.zeros_like(state.joint_qd.numpy()))
        state_1 = model.state()
        solver.step(state, state_1, control, None, DT)
        wp.synchronize_device(device)
        impulse = cs.dof_impulse.numpy()[0, 0]
        np.testing.assert_allclose(impulse, DT * 0.5, rtol=1e-06, atol=1e-12)
    finally:
        loaded.newton_model.joint_effort_limit.assign(effort_orig)


# Joint limits on the multi_joints prismatic slider.


def test_prismatic_lower_limit_holds(test, device):
    """The prismatic slider rests on its lower limit under gravity."""
    loaded = fixtures.multi_joints(
        device=device, rigid_contact_max=32, num_worlds=1
    )
    model, state, control = (
        loaded.newton_model,
        loaded.newton_state,
        loaded.newton_control,
    )
    pipeline = loaded.collision_pipeline()
    contacts = pipeline.contacts()
    solver = SolverDrake(
        model, config=replace(DrakeParams(), max_rigid_contacts=32)
    )
    assert solver.convex_solve.constraints["limits"]._position_gate

    state_0, state_1 = state, model.state()
    for _ in range(400):
        state_0.clear_forces()
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, 0.01)
        state_0, state_1 = state_1, state_0
    wp.synchronize_device(device)

    # The prismatic dof (limits [-0.3, 0.3]) rests on its lower limit to
    # within the near-rigid regularization.
    joint_q = state_0.joint_q.numpy()
    joint_q_start = loaded.newton_model.joint_q_start.numpy()
    joint_type = loaded.newton_model.joint_type.numpy()

    prismatic_joints = [
        j
        for j, t in enumerate(joint_type)
        if int(t) == int(newton.JointType.PRISMATIC)
    ]
    assert prismatic_joints
    q_prismatic = float(joint_q[int(joint_q_start[prismatic_joints[0]])])
    assert q_prismatic > -0.305
    assert q_prismatic < -0.295


# Multi-axis joint limits on D6 joints.
#
# A dof carries a limit when it is the rate of its own scalar coordinate, which
# holds for every D6 axis: Newton's `transform_{2d,3d}_rotational_axes` return
# the axes for which `w = sum_i axis_i(q) * qd_i`.


def test_d6_multi_axis_dofs_are_limit_supported(test, device):
    """Every axis of a 2- and a 3-axis D6 joint carries a limit term."""
    loaded = fixtures.d6_pendulums(device=device)
    supported = dof_index_maps(
        loaded.newton_model, device
    ).limit_supported.numpy()
    # dof 0 is the revolute pendulum, dofs 1-2 the D6 pendulum's two axes.
    assert list(supported[:3]) == [1, 1, 1]

    loaded = fixtures.d6_three_axis(device=device)
    supported = dof_index_maps(
        loaded.newton_model, device
    ).limit_supported.numpy()
    # dofs 0-5 are the free root (no scalar coordinates), 6-8 the D6's axes.
    assert list(supported[:9]) == [0, 0, 0, 0, 0, 0, 1, 1, 1]


def _drive_d6_pendulums(device, torque, seconds, dt=DT):
    """Constant torque on the revolute dof and on the D6's first angular dof."""
    loaded = fixtures.d6_pendulums(device=device)
    model, state, control = (
        loaded.newton_model,
        loaded.newton_state,
        loaded.newton_control,
    )

    joint_f = np.zeros(model.joint_dof_count, dtype=np.float32)
    joint_f[0] = torque  # revolute
    joint_f[1] = torque  # D6, first angular axis
    control.joint_f.assign(joint_f)

    solver = SolverDrake(
        model, config=replace(DrakeParams(), max_rigid_contacts=8)
    )
    state_0, state_1 = state, model.state()
    for _ in range(int(round(seconds / dt))):
        solver.step(state_0, state_1, control, None, dt)
        state_0, state_1 = state_1, state_0
    wp.synchronize_device(device)
    return state_0.joint_q.numpy()


def test_d6_multi_axis_limit_holds(test, device):
    """A torque-driven 2-axis D6 joint stops at its 0.5 rad limit."""
    q = _drive_d6_pendulums(device, torque=2.0, seconds=1.0)
    limit = 0.5
    # A near-rigid limit overshoots by a fraction of a mrad.
    np.testing.assert_allclose(q[1], limit, rtol=1e-06, atol=0.001)
    assert abs(q[1]) < limit + 5e-3


def test_d6_matches_revolute_under_the_same_limit(test, device):
    """A D6 axis rests where a matching revolute joint does.

    Both have the same inertia, torque and limit.
    """
    q = _drive_d6_pendulums(device, torque=2.0, seconds=1.0)
    np.testing.assert_allclose(q[1], q[0], rtol=1e-06, atol=1e-05)


def test_d6_second_axis_limit_holds(test, device):
    """The limit acts on the second angular axis of a D6 joint."""
    loaded = fixtures.d6_pendulums(device=device)
    model, state, control = (
        loaded.newton_model,
        loaded.newton_state,
        loaded.newton_control,
    )

    joint_f = np.zeros(model.joint_dof_count, dtype=np.float32)
    joint_f[2] = 2.0  # The D6's second angular axis.
    control.joint_f.assign(joint_f)

    solver = SolverDrake(
        model, config=replace(DrakeParams(), max_rigid_contacts=8)
    )
    state_0, state_1 = state, model.state()
    for _ in range(200):
        solver.step(state_0, state_1, control, None, DT)
        state_0, state_1 = state_1, state_0
    wp.synchronize_device(device)

    np.testing.assert_allclose(
        float(state_0.joint_q.numpy()[2]), 0.5, rtol=1e-06, atol=0.001
    )


def test_d6_coordinate_rate_equals_dof_velocity(test, device, fixture, dofs):
    """Each D6 axis has v_i = dq_i/dt.

    This property makes a diagonal limit term exact for a multi-axis D6 joint,
    and its absence is why BALL and DISTANCE joint limits are refused.
    """
    loaded = getattr(fixtures, fixture)(device=device)
    model, state, control = (
        loaded.newton_model,
        loaded.newton_state,
        loaded.newton_control,
    )

    # The free root of `d6_three_axis` (7 coords, 6 dofs) offsets coordinate
    # indices from dof indices, so the map is required.
    dof_coord = dof_index_maps(model, device).dof_coord_index.numpy()
    coords = [int(dof_coord[dof]) for dof in dofs]
    assert all(coord >= 0 for coord in coords)

    # A pose and velocity away from the identity, inside the +/-0.4 limits so
    # no limit impulse fires.
    rng = np.random.default_rng(0)
    joint_q = state.joint_q.numpy()
    joint_qd = state.joint_qd.numpy()
    for coord in coords:
        joint_q[coord] = 0.1
    joint_qd[list(dofs)] = rng.uniform(-0.3, 0.3, size=len(dofs))
    state.joint_q.assign(joint_q)
    state.joint_qd.assign(joint_qd)

    solver = SolverDrake(
        model, config=replace(DrakeParams(), max_rigid_contacts=8)
    )
    state_1 = model.state()
    q_before = state.joint_q.numpy().copy()
    qd_before = state.joint_qd.numpy().copy()
    solver.step(state, state_1, control, None, DT)
    wp.synchronize_device(device)
    q_after = state_1.joint_q.numpy()
    qd_after = state_1.joint_qd.numpy()

    for dof, coord in zip(dofs, coords, strict=True):
        measured = (q_after[coord] - q_before[coord]) / DT
        # Semi-implicit integration advances q with the post-step velocity.
        np.testing.assert_allclose(
            measured, qd_after[dof], rtol=1e-06, atol=1e-05
        )
        assert abs(qd_before[dof]) > 1e-3


def test_unlimited_dof_is_inactive(test, device):
    """A dof with Newton's unlimited sentinel (+/-1e10) arms no limit side."""
    loaded = fixtures.multi_joints(
        device=device, rigid_contact_max=32, num_worlds=1
    )
    model = loaded.newton_model

    lower = model.joint_limit_lower.numpy()
    upper = model.joint_limit_upper.numpy()
    unlimited = np.flatnonzero((lower <= -0.5e10) & (upper >= 0.5e10))
    assert unlimited.size, "fixture no longer has an unlimited dof to check"

    solver = SolverDrake(
        model, config=replace(DrakeParams(), max_rigid_contacts=32)
    )
    solver.step(
        loaded.newton_state, model.state(), loaded.newton_control, None, 0.01
    )
    wp.synchronize_device(device)

    cs = solver.convex_solve
    dof_per_env = cs.dof_per_env
    lower_active = cs.constraints["limits"].data.lower_active.numpy()
    upper_active = cs.constraints["limits"].data.upper_active.numpy()
    for dof in unlimited:
        env, i = int(dof) // dof_per_env, int(dof) % dof_per_env
        assert lower_active[env, i] == 0
        assert upper_active[env, i] == 0


# Joint velocity limits.
#
# A velocity limit is the same pair of half-spaces the position limit uses,
# with vhat_l = vhat_u = -vmax and no bias denominator. Newton's unlimited
# sentinel for velocity is 1e6, distinct from the +/-MAXVAL position sentinel.


VELOCITY_LIMIT = 2.0


def _swing_peak_speed(
    device, *, velocity_limit, position_limit=None, steps=400, dt=0.002
):
    """Swing the velocity-limited pendulum freely.

    Returns the peak |v| over the swing, the solver and the final state.
    """
    loaded = fixtures.velocity_limited_pendulum(
        velocity_limit=velocity_limit,
        position_limit=position_limit,
        device=device,
        rigid_contact_max=8,
    )
    model = loaded.newton_model
    solver = SolverDrake(
        model, config=replace(DrakeParams(), max_rigid_contacts=8)
    )
    state_0, state_1 = loaded.newton_state, model.state()
    peak = 0.0
    for _ in range(steps):
        state_0.clear_forces()
        solver.step(state_0, state_1, loaded.newton_control, None, dt)
        state_0, state_1 = state_1, state_0
        peak = max(peak, abs(float(state_0.joint_qd.numpy()[0])))
    wp.synchronize_device(device)
    return peak, solver, state_0


def test_velocity_limit_gate_is_independent_of_position_limits(test, device):
    """A velocity limit arms the limit row on a position-unlimited dof."""
    loaded = fixtures.velocity_limited_pendulum(
        device=device, rigid_contact_max=8
    )
    solver = SolverDrake(
        loaded.newton_model, config=replace(DrakeParams(), max_rigid_contacts=8)
    )
    cs = solver.convex_solve
    assert cs.constraints["limits"]._position_gate is False
    assert cs.constraints["limits"]._velocity_gate is True


def test_velocity_limit_caps_the_swing(test, device):
    """|v| of a gravity-driven swing stays at the velocity limit."""
    peak, _solver, _state = _swing_peak_speed(
        device, velocity_limit=VELOCITY_LIMIT
    )
    # The near-rigid limit permits a small overshoot.
    np.testing.assert_allclose(peak, VELOCITY_LIMIT, rtol=1e-06, atol=0.001)
    assert peak < VELOCITY_LIMIT + 1e-3


def test_unlimited_pendulum_blows_past_the_limit(test, device):
    """Newton's default velocity limit (1e6) arms nothing.

    The swing then exceeds the test's velocity limit.

    The gate is asserted as well, since a 1e6 rad/s limit would be inert but
    still counted as armed.
    """
    peak, solver, _state = _swing_peak_speed(device, velocity_limit=None)
    assert solver.convex_solve.constraints["limits"]._velocity_gate is False
    assert peak > 3.0 * VELOCITY_LIMIT

    cs = solver.convex_solve
    assert cs.constraints["limits"].data.lower_active.numpy()[0, 0] == 0
    assert cs.constraints["limits"].data.upper_active.numpy()[0, 0] == 0


def test_velocity_limit_arms_both_sides(test, device):
    """Both limit sides carry v̂ = -v_max.

    |v| ≤ v_max is two half-spaces, one per limit side.
    """
    loaded = fixtures.velocity_limited_pendulum(
        velocity_limit=VELOCITY_LIMIT, device=device, rigid_contact_max=8
    )
    model = loaded.newton_model
    solver = SolverDrake(
        model, config=replace(DrakeParams(), max_rigid_contacts=8)
    )
    solver.step(
        loaded.newton_state, model.state(), loaded.newton_control, None, DT
    )
    wp.synchronize_device(device)

    cs = solver.convex_solve
    assert cs.constraints["limits"].data.lower_active.numpy()[0, 0] == 1
    assert cs.constraints["limits"].data.upper_active.numpy()[0, 0] == 1
    np.testing.assert_allclose(
        cs.constraints["limits"].data.vhat_lower.numpy()[0, 0],
        -VELOCITY_LIMIT,
        rtol=1e-06,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        cs.constraints["limits"].data.vhat_upper.numpy()[0, 0],
        -VELOCITY_LIMIT,
        rtol=1e-06,
        atol=1e-12,
    )
    assert cs.constraints["limits"].data.Rinv.numpy()[0, 0] > 0.0


def test_velocity_limit_tightens_the_position_limit_vhat(test, device):
    """Each limit side takes the larger of its position and velocity v̂.

    Both are lower bounds on the same scalar, so their max is the intersection
    of the two half-spaces; far from the stop the velocity bound binds.
    """
    position_limit = 1.2
    loaded = fixtures.velocity_limited_pendulum(
        velocity_limit=VELOCITY_LIMIT,
        position_limit=position_limit,
        device=device,
        rigid_contact_max=8,
    )
    model = loaded.newton_model
    config = replace(DrakeParams(), max_rigid_contacts=8)
    solver = SolverDrake(model, config=config)
    q0 = float(loaded.newton_state.joint_q.numpy()[0])
    solver.step(
        loaded.newton_state, model.state(), loaded.newton_control, None, DT
    )
    wp.synchronize_device(device)

    denom = DT + config.beta * max(DT, 1e-4) / np.pi
    vhat_l_pos = (-position_limit - q0) / denom
    vhat_u_pos = (q0 - position_limit) / denom
    # The pendulum starts inside its stops, so the position vhats are slack.
    assert vhat_l_pos < -VELOCITY_LIMIT
    assert vhat_u_pos < -VELOCITY_LIMIT

    cs = solver.convex_solve
    np.testing.assert_allclose(
        cs.constraints["limits"].data.vhat_lower.numpy()[0, 0],
        max(vhat_l_pos, -VELOCITY_LIMIT),
        rtol=1e-05,
        atol=0,
    )
    np.testing.assert_allclose(
        cs.constraints["limits"].data.vhat_upper.numpy()[0, 0],
        max(vhat_u_pos, -VELOCITY_LIMIT),
        rtol=1e-05,
        atol=0,
    )


def test_position_limit_wins_when_it_is_the_tighter_bound(test, device):
    """The position v̂ binds at the stop, where it exceeds -v_max."""
    position_limit = 1.2
    loaded = fixtures.velocity_limited_pendulum(
        velocity_limit=VELOCITY_LIMIT,
        position_limit=position_limit,
        device=device,
        rigid_contact_max=8,
    )
    model = loaded.newton_model
    config = replace(DrakeParams(), max_rigid_contacts=8)
    # Park the arm exactly on its lower stop: vhat_l_pos = 0 > -vmax.
    q = loaded.newton_state.joint_q.numpy()
    q[0] = -position_limit
    loaded.newton_state.joint_q.assign(q)
    solver = SolverDrake(model, config=config)
    solver.step(
        loaded.newton_state, model.state(), loaded.newton_control, None, DT
    )
    wp.synchronize_device(device)

    cs = solver.convex_solve
    np.testing.assert_allclose(
        cs.constraints["limits"].data.vhat_lower.numpy()[0, 0],
        0.0,
        rtol=1e-06,
        atol=0.0001,
    )
    # The upper side is slack, so the velocity bound holds it.
    np.testing.assert_allclose(
        cs.constraints["limits"].data.vhat_upper.numpy()[0, 0],
        -VELOCITY_LIMIT,
        rtol=1e-05,
        atol=0,
    )


def test_zero_velocity_limit_locks_the_dof(test, device):
    """A zero velocity limit holds the dof at rest."""
    peak, _solver, state = _swing_peak_speed(
        device, velocity_limit=0.0, steps=100
    )
    assert peak < 1e-2
    assert abs(float(state.joint_q.numpy()[0])) < 1e-3


@_cache_per_device
def _floating_base(device):
    """Floating-base body with a PD-driven hinge, and its solver."""
    loaded = fixtures.floating_base_pd(
        device=device, rigid_contact_max=8, num_worlds=1
    )
    solver = SolverDrake(
        loaded.newton_model, config=replace(DrakeParams(), max_rigid_contacts=8)
    )
    return device, loaded, solver


def test_position_target_slot_is_the_hinge_coordinate(test, device):
    """The drive reads the hinge's target at coordinate 7, not DOF 6.

    A FREE joint carries 7 coordinates against 6 DOFs, so coordinate and
    DOF indices differ. `joint_target_q` shares the layout of `joint_q`, and
    the drive indexes both through `dof_coord_index`.
    """
    _device, loaded, solver = _floating_base(device)
    model = loaded.newton_model
    assert model.joint_coord_count == 8
    assert model.joint_dof_count == 7
    hinge_coord = int(model.joint_q_start.numpy()[1])
    assert hinge_coord == 7
    assert model.control().joint_target_q.shape == (8,)
    dof_coord_index = solver.convex_solve.dof_coord_index.numpy()
    assert dof_coord_index[6] == hinge_coord
    assert np.all(dof_coord_index[:6] < 0)


def test_floating_base_hinge_tracks_its_position_target(test, device):
    """The floating-base hinge settles on its position target.

    Without gravity the PD equilibrium is exactly `q_target`.
    """
    device, loaded, solver = _floating_base(device)
    model, state, control = (
        loaded.newton_model,
        loaded.newton_state,
        loaded.newton_control,
    )
    q_target = 0.6

    target_q = control.joint_target_q.numpy()
    target_q[:] = 0.0
    target_q[int(model.joint_q_start.numpy()[1])] = q_target
    control.joint_target_q.assign(target_q)
    state.joint_qd.assign(np.zeros_like(state.joint_qd.numpy()))

    state_0, state_1 = state, model.state()
    for _ in range(1200):
        solver.step(state_0, state_1, control, None, DT)
        state_0, state_1 = state_1, state_0
    wp.synchronize_device(device)

    np.testing.assert_allclose(
        float(state_0.joint_qd.numpy()[6]), 0.0, rtol=1e-06, atol=0.001
    )
    np.testing.assert_allclose(
        float(state_0.joint_q.numpy()[7]), q_target, rtol=1e-06, atol=0.0001
    )


devices = get_test_devices()

add_function_test(
    TestDrakeDofConstraints,
    "test_model_has_pd_and_limit_terms",
    test_model_has_pd_and_limit_terms,
    devices=devices,
)
add_function_test(
    TestDrakeDofConstraints,
    "test_pd_pendulum_tracks_target",
    test_pd_pendulum_tracks_target,
    devices=devices,
)
add_function_test(
    TestDrakeDofConstraints,
    "test_pd_effort_limit_saturates",
    test_pd_effort_limit_saturates,
    devices=devices,
)
add_function_test(
    TestDrakeDofConstraints,
    "test_prismatic_lower_limit_holds",
    test_prismatic_lower_limit_holds,
    devices=devices,
)
add_function_test(
    TestDrakeDofConstraints,
    "test_d6_multi_axis_dofs_are_limit_supported",
    test_d6_multi_axis_dofs_are_limit_supported,
    devices=devices,
)
add_function_test(
    TestDrakeDofConstraints,
    "test_d6_multi_axis_limit_holds",
    test_d6_multi_axis_limit_holds,
    devices=devices,
)
add_function_test(
    TestDrakeDofConstraints,
    "test_d6_matches_revolute_under_the_same_limit",
    test_d6_matches_revolute_under_the_same_limit,
    devices=devices,
)
add_function_test(
    TestDrakeDofConstraints,
    "test_d6_second_axis_limit_holds",
    test_d6_second_axis_limit_holds,
    devices=devices,
)
add_function_test(
    TestDrakeDofConstraints,
    "test_d6_coordinate_rate_equals_dof_velocity_d6_pendulums_1_2",
    test_d6_coordinate_rate_equals_dof_velocity,
    devices=devices,
    fixture="d6_pendulums",
    dofs=(1, 2),
)
add_function_test(
    TestDrakeDofConstraints,
    "test_d6_coordinate_rate_equals_dof_velocity_d6_three_axis_6_7_8",
    test_d6_coordinate_rate_equals_dof_velocity,
    devices=devices,
    fixture="d6_three_axis",
    dofs=(6, 7, 8),
)
add_function_test(
    TestDrakeDofConstraints,
    "test_unlimited_dof_is_inactive",
    test_unlimited_dof_is_inactive,
    devices=devices,
)
add_function_test(
    TestDrakeDofConstraints,
    "test_velocity_limit_gate_is_independent_of_position_limits",
    test_velocity_limit_gate_is_independent_of_position_limits,
    devices=devices,
)
add_function_test(
    TestDrakeDofConstraints,
    "test_velocity_limit_caps_the_swing",
    test_velocity_limit_caps_the_swing,
    devices=devices,
)
add_function_test(
    TestDrakeDofConstraints,
    "test_unlimited_pendulum_blows_past_the_limit",
    test_unlimited_pendulum_blows_past_the_limit,
    devices=devices,
)
add_function_test(
    TestDrakeDofConstraints,
    "test_velocity_limit_arms_both_sides",
    test_velocity_limit_arms_both_sides,
    devices=devices,
)
add_function_test(
    TestDrakeDofConstraints,
    "test_velocity_limit_tightens_the_position_limit_vhat",
    test_velocity_limit_tightens_the_position_limit_vhat,
    devices=devices,
)
add_function_test(
    TestDrakeDofConstraints,
    "test_position_limit_wins_when_it_is_the_tighter_bound",
    test_position_limit_wins_when_it_is_the_tighter_bound,
    devices=devices,
)
add_function_test(
    TestDrakeDofConstraints,
    "test_zero_velocity_limit_locks_the_dof",
    test_zero_velocity_limit_locks_the_dof,
    devices=devices,
)
add_function_test(
    TestDrakeDofConstraints,
    "test_position_target_slot_is_the_hinge_coordinate",
    test_position_target_slot_is_the_hinge_coordinate,
    devices=devices,
)
add_function_test(
    TestDrakeDofConstraints,
    "test_floating_base_hinge_tracks_its_position_target",
    test_floating_base_hinge_tracks_its_position_target,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
