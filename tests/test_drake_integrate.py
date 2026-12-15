"""Position integration in `drake_warp.state.integrate`.

`integrate_positions` advances `joint_q` by one semi-implicit Euler step on a
solved generalized velocity, q_{n+1} = q_n + h N(q_n) v_{n+1}. Each joint type
has a closed form for that step, so one model carrying every supported type is
integrated once with a known velocity and compared coordinate by coordinate with
NumPy.

Two properties beyond the single step matter to the solver:

- the quaternion of a BALL or FREE joint is renormalized every step, so its norm
  must not drift over long runs of a constant angular velocity;
- a FREE joint stores the body-origin pose while its velocity is the COM twist,
  so the COM must advance by exactly h·v_com (v_com the COM's linear velocity)
  once the integrated pose is pushed back through `newton.eval_fk`.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import newton
import numpy as np
import warp as wp
from newton import JointType

from drake_warp.state.integrate import integrate_positions
from unittest_utils import add_function_test, get_test_devices


class TestDrakeIntegrate(unittest.TestCase):
    """See the module docstring."""


DT = 1.0 / 240.0
# Body-frame COM offset of the free bodies; large enough that an origin/COM
# mix-up is visible well above float32 noise.
COM_OFFSET = (0.1, -0.05, 0.02)


# --- NumPy references ---------------------------------------------------------


def _no_kinematic_dofs(model):
    """Return an all-dynamic kinematic mask for `model`."""
    return wp.zeros(model.joint_dof_count, dtype=wp.int32, device=model.device)


def _quat_mul(a, b):
    """Hamilton product of `xyzw` quaternions."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )


def _quat_rotate(q, v):
    """Rotate `v` by the `xyzw` unit quaternion `q`."""
    x, y, z, w = q
    u = np.array([x, y, z])
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def _quat_step(q, w, dt):
    """Linearized quaternion update normalize(q + h/2 · [ω, 0] ⊗ q)."""
    q_next = q + 0.5 * dt * _quat_mul(np.array([w[0], w[1], w[2], 0.0]), q)
    return q_next / np.linalg.norm(q_next)


def _quat_from_axis_angle(axis, angle):
    """Unit `xyzw` quaternion rotating by `angle` radians about `axis`."""
    axis = axis / np.linalg.norm(axis)
    return np.concatenate([axis * np.sin(0.5 * angle), [np.cos(0.5 * angle)]])


def _free_step(q7, v6, com, dt):
    """Advance an origin pose `[p; q]` by the COM twist `[v_com; ω]`."""
    p, q = q7[:3], q7[3:]
    v_com, w = v6[:3], v6[3:]
    q_next = _quat_step(q, w, dt)
    p_com_next = p + _quat_rotate(q, com) + dt * v_com
    p_next = p_com_next - _quat_rotate(q_next, com)
    return np.concatenate([p_next, q_next])


def _expected_joint_q(model, joint_q, v, dt):
    """Closed-form `joint_q` after one step, per joint type, in float64."""
    joint_type = model.joint_type.numpy()
    joint_child = model.joint_child.numpy()
    q_start = model.joint_q_start.numpy()
    qd_start = model.joint_qd_start.numpy()
    body_com = model.body_com.numpy().astype(np.float64)
    q = joint_q.astype(np.float64)
    v = v.astype(np.float64)
    out = q.copy()
    for j in range(model.joint_count):
        qs, qe = q_start[j], q_start[j + 1]
        ds, de = qd_start[j], qd_start[j + 1]
        jtype = joint_type[j]
        if jtype in (JointType.FREE, JointType.DISTANCE):
            out[qs:qe] = _free_step(
                q[qs:qe], v[ds:de], body_com[joint_child[j]], dt
            )
        elif jtype == JointType.BALL:
            out[qs:qe] = _quat_step(q[qs:qe], v[ds:de], dt)
        elif jtype == JointType.FIXED:
            assert qe == qs and de == ds
        else:
            # REVOLUTE, PRISMATIC and D6 coordinates are plain rates.
            assert qe - qs == de - ds
            out[qs:qe] = q[qs:qe] + dt * v[ds:de]
    return out


# --- scene ------------------------------------------------------------------


def _build_model(device):
    """One model carrying every joint type the integrator handles.

    Every joint hangs off the world except the DISTANCE joint, whose parent is
    a free body so the origin/COM two-step is exercised on a child too.
    """
    b = newton.ModelBuilder()
    inertia = wp.mat33(np.eye(3) * 0.01)
    com = wp.vec3(*COM_OFFSET)

    def link():
        return b.add_link(mass=1.0, inertia=inertia, com=com)

    def dof(axis):
        return newton.ModelBuilder.JointDofConfig(axis=axis)

    b.add_body(
        xform=wp.transform(wp.vec3(0.1, 0.2, 0.3), wp.quat_identity()),
        com=com,
        mass=1.0,
        inertia=inertia,
    )
    b.add_articulation(
        [
            b.add_joint_revolute(
                parent=-1, child=link(), axis=wp.vec3(0.0, 0.0, 1.0)
            )
        ],
        label="revolute",
    )
    b.add_articulation(
        [
            b.add_joint_prismatic(
                parent=-1, child=link(), axis=wp.vec3(1.0, 0.0, 0.0)
            )
        ],
        label="prismatic",
    )
    b.add_articulation(
        [b.add_joint_ball(parent=-1, child=link())], label="ball"
    )
    b.add_articulation(
        [
            b.add_joint_d6(
                parent=-1,
                child=link(),
                linear_axes=[dof((1.0, 0.0, 0.0)), dof((0.0, 1.0, 0.0))],
                angular_axes=[
                    dof((1.0, 0.0, 0.0)),
                    dof((0.0, 1.0, 0.0)),
                    dof((0.0, 0.0, 1.0)),
                ],
            )
        ],
        label="d6",
    )
    b.add_articulation(
        [b.add_joint_fixed(parent=-1, child=link())], label="fixed"
    )
    parent = link()
    b.add_articulation(
        [
            b.add_joint_free(child=parent),
            b.add_joint_distance(parent=parent, child=link(), max_distance=2.0),
        ],
        label="distance",
    )
    return b.finalize(device=device)


def _random_joint_state(model, rng):
    """A random but valid `(joint_q, joint_qd)` for every joint of `model`."""
    joint_type = model.joint_type.numpy()
    q_start = model.joint_q_start.numpy()
    joint_q = rng.uniform(-0.5, 0.5, model.joint_coord_count)
    for j in range(model.joint_count):
        qs, qe = q_start[j], q_start[j + 1]
        if joint_type[j] in (JointType.FREE, JointType.DISTANCE):
            joint_q[qs + 3 : qe] = _quat_from_axis_angle(
                rng.standard_normal(3), rng.uniform(0.5, 2.5)
            )
        elif joint_type[j] == JointType.BALL:
            joint_q[qs:qe] = _quat_from_axis_angle(
                rng.standard_normal(3), rng.uniform(0.5, 2.5)
            )
    joint_qd = rng.uniform(-3.0, 3.0, model.joint_dof_count)
    return joint_q.astype(np.float32), joint_qd.astype(np.float32)


def _joint_index(model, jtype):
    """Return the index of the first joint of type `jtype` in `model`."""
    matches = np.flatnonzero(model.joint_type.numpy() == jtype)
    assert len(matches) >= 1, f"model has no {jtype!r} joint"
    return int(matches[0])


def _slices(model, joint):
    """Return the `(joint_q, joint_qd)` slices of `joint`."""
    q_start = model.joint_q_start.numpy()
    qd_start = model.joint_qd_start.numpy()
    return slice(q_start[joint], q_start[joint + 1]), slice(
        qd_start[joint], qd_start[joint + 1]
    )


# --- tests -------------------------------------------------------------------


def test_model_covers_every_joint_type(test, device):
    """The fixture carries every joint type the integrator handles.

    FREE, REVOLUTE, PRISMATIC, BALL, D6, FIXED and DISTANCE.
    """
    model = _build_model(device)
    present = set(model.joint_type.numpy().tolist())
    for jtype in (
        JointType.FREE,
        JointType.REVOLUTE,
        JointType.PRISMATIC,
        JointType.BALL,
        JointType.D6,
        JointType.FIXED,
        JointType.DISTANCE,
    ):
        assert int(jtype) in present, f"{jtype!r} missing from the fixture"
    # The D6 joint was authored with five axes and must carry five coordinates.
    q_slice, qd_slice = _slices(model, _joint_index(model, JointType.D6))
    assert (
        q_slice.stop - q_slice.start == 5
        and qd_slice.stop - qd_slice.start == 5
    )


def test_one_step_matches_closed_form(test, device, jtype):
    """One step at a known velocity matches the closed form, per type."""
    model = _build_model(device)
    rng = np.random.default_rng(int(jtype) + 7)
    joint_q, joint_qd = _random_joint_state(model, rng)
    state_in, state_out = model.state(), model.state()
    state_in.joint_q.assign(joint_q)
    v = wp.array(joint_qd, dtype=wp.float32, device=device)
    integrate_positions(
        model, state_in, state_out, v, _no_kinematic_dofs(model), DT
    )

    expected = _expected_joint_q(model, joint_q, joint_qd, DT)
    q_slice, qd_slice = _slices(model, _joint_index(model, jtype))
    actual = state_out.joint_q.numpy().astype(np.float64)
    np.testing.assert_allclose(
        actual[q_slice], expected[q_slice], rtol=1e-6, atol=2e-6
    )
    if jtype != JointType.FIXED:
        assert not np.allclose(actual[q_slice], joint_q[q_slice]), (
            "a non-zero velocity must move the joint"
        )
    # The solved velocity is published unchanged.
    np.testing.assert_array_equal(
        state_out.joint_qd.numpy()[qd_slice], joint_qd[qd_slice]
    )
    # The input is not modified.
    np.testing.assert_array_equal(state_in.joint_q.numpy(), joint_q)


def test_all_joints_in_one_launch(test, device):
    """All joints integrated in one launch match the whole `joint_q`."""
    model = _build_model(device)
    rng = np.random.default_rng(99)
    joint_q, joint_qd = _random_joint_state(model, rng)
    state_in, state_out = model.state(), model.state()
    state_in.joint_q.assign(joint_q)
    v = wp.array(joint_qd, dtype=wp.float32, device=device)
    integrate_positions(
        model, state_in, state_out, v, _no_kinematic_dofs(model), DT
    )
    expected = _expected_joint_q(model, joint_q, joint_qd, DT)
    np.testing.assert_allclose(
        state_out.joint_q.numpy().astype(np.float64),
        expected,
        rtol=1e-6,
        atol=2e-6,
    )
    np.testing.assert_array_equal(state_out.joint_qd.numpy(), joint_qd)


def test_zero_velocity_is_identity(test, device):
    """Leave every coordinate unchanged when the solved velocity is zero."""
    model = _build_model(device)
    rng = np.random.default_rng(3)
    joint_q, _ = _random_joint_state(model, rng)
    state_in, state_out = model.state(), model.state()
    state_in.joint_q.assign(joint_q)
    v = wp.zeros(model.joint_dof_count, dtype=wp.float32, device=device)
    integrate_positions(
        model, state_in, state_out, v, _no_kinematic_dofs(model), DT
    )
    # Quaternions are renormalized, which may perturb the last float32 bit.
    np.testing.assert_allclose(
        state_out.joint_q.numpy(), joint_q, rtol=0.0, atol=2e-7
    )


def test_a_quaternion_off_unit_norm_is_renormalized(test, device):
    """BALL and FREE quaternions come out unit norm and keep their direction.

    Both start shorter than unit, as a hand-written `joint_q` might be, and
    the solved velocity is zero, so the step only has to renormalize.
    """
    model = _build_model(device)
    rng = np.random.default_rng(13)
    joint_q, _ = _random_joint_state(model, rng)
    ball_q, _ = _slices(model, _joint_index(model, JointType.BALL))
    free_q, _ = _slices(model, _joint_index(model, JointType.FREE))
    unit = joint_q.copy()
    for q_slice in (ball_q, free_q):
        joint_q[q_slice.stop - 4 : q_slice.stop] *= 0.9
    state_in, state_out = model.state(), model.state()
    state_in.joint_q.assign(joint_q)
    v = wp.zeros(model.joint_dof_count, dtype=wp.float32, device=device)
    integrate_positions(
        model, state_in, state_out, v, _no_kinematic_dofs(model), DT
    )
    out = state_out.joint_q.numpy()
    for q_slice in (ball_q, free_q):
        q = out[q_slice.stop - 4 : q_slice.stop]
        np.testing.assert_allclose(np.linalg.norm(q), 1.0, atol=1e-6)
        np.testing.assert_allclose(
            q, unit[q_slice.stop - 4 : q_slice.stop], atol=1e-6
        )


def test_quaternion_norm_does_not_drift(test, device):
    """BALL and FREE quaternions stay unit norm over 1e4 spin steps.

    With a constant ω the renormalized linear update is an exact rotation about
    ω by 2 atan(h |ω| / 2) per step, so the final orientation is also known in
    closed form.
    """
    model = _build_model(device)
    rng = np.random.default_rng(11)
    joint_q, _ = _random_joint_state(model, rng)
    joint_qd = np.zeros(model.joint_dof_count, dtype=np.float32)
    w = np.array([1.0, -2.0, 0.5])
    ball = _joint_index(model, JointType.BALL)
    free = _joint_index(model, JointType.FREE)
    ball_q, ball_qd = _slices(model, ball)
    free_q, free_qd = _slices(model, free)
    joint_qd[ball_qd] = w
    joint_qd[free_qd.start + 3 : free_qd.stop] = w

    state_a, state_b = model.state(), model.state()
    state_a.joint_q.assign(joint_q)
    v = wp.array(joint_qd, dtype=wp.float32, device=device)
    steps = 10_000
    dof_kinematic = _no_kinematic_dofs(model)
    with wp.ScopedCapture(device=device) as capture:
        integrate_positions(model, state_a, state_b, v, dof_kinematic, DT)
        integrate_positions(model, state_b, state_a, v, dof_kinematic, DT)
    for _ in range(steps // 2):
        wp.capture_launch(capture.graph)

    final = state_a.joint_q.numpy().astype(np.float64)
    angle = steps * 2.0 * np.arctan(0.5 * DT * np.linalg.norm(w))
    rotation = _quat_from_axis_angle(w, angle)
    for name, q_slice in (("ball", ball_q), ("free", free_q)):
        q0 = joint_q[q_slice][-4:].astype(np.float64)
        q_final = final[q_slice][-4:]
        assert abs(np.linalg.norm(q_final) - 1.0) < 1e-5, (
            f"{name} quaternion norm drifted to {np.linalg.norm(q_final)}"
        )
        expected = _quat_mul(rotation, q0)
        # q and -q are the same rotation.
        if np.dot(expected, q_final) < 0.0:
            expected = -expected
        # Float32 rounding accumulates over 1e4 steps; the check is that the
        # spin stays about the right axis, not bit-exactness.
        np.testing.assert_allclose(
            q_final, expected, atol=5e-3, err_msg=f"{name} orientation"
        )


def test_free_joint_round_trip_through_eval_fk(test, device):
    """A FREE joint's COM moves by h·v_com, checked via `eval_fk`.

    The integrator receives the COM twist and writes an origin pose; forward
    kinematics turns the pose back into `body_q` and the published `joint_qd`
    back into the COM twist `body_qd`. Both halves must agree with the input.
    """
    model = _build_model(device)
    rng = np.random.default_rng(23)
    joint_q, joint_qd = _random_joint_state(model, rng)
    free = _joint_index(model, JointType.FREE)
    body = int(model.joint_child.numpy()[free])
    com = model.body_com.numpy()[body].astype(np.float64)
    np.testing.assert_allclose(com, COM_OFFSET, atol=1e-6)
    q_slice, qd_slice = _slices(model, free)

    state_in, state_out = model.state(), model.state()
    state_in.joint_q.assign(joint_q)
    v = wp.array(joint_qd, dtype=wp.float32, device=device)
    integrate_positions(
        model, state_in, state_out, v, _no_kinematic_dofs(model), DT
    )
    newton.eval_fk(model, state_out.joint_q, state_out.joint_qd, state_out)

    body_q = state_out.body_q.numpy()[body].astype(np.float64)
    body_qd = state_out.body_qd.numpy()[body].astype(np.float64)
    pose_in = joint_q[q_slice].astype(np.float64)
    twist = joint_qd[qd_slice].astype(np.float64)

    # The FK pose is the integrated joint pose (identity joint frames).
    np.testing.assert_allclose(
        body_q, state_out.joint_q.numpy()[q_slice], rtol=1e-6, atol=1e-6
    )
    # COM advances by exactly dt * v_com, whatever the rotation does to the origin.
    com_in = pose_in[:3] + _quat_rotate(pose_in[3:], com)
    com_out = body_q[:3] + _quat_rotate(body_q[3:], com)
    np.testing.assert_allclose(
        com_out, com_in + DT * twist[:3], rtol=1e-6, atol=2e-6
    )
    # The origin does not: with a spin and an offset COM it moves differently.
    origin_shift = body_q[:3] - pose_in[:3]
    assert not np.allclose(origin_shift, DT * twist[:3], atol=1e-6), (
        "origin and COM must differ with an offset COM"
    )
    # The rotation is the linearized quaternion step.
    np.testing.assert_allclose(
        body_q[3:], _quat_step(pose_in[3:], twist[3:], DT), rtol=1e-6, atol=2e-6
    )
    # FK reads the published joint_qd back as the COM twist.
    np.testing.assert_allclose(body_qd, twist, rtol=1e-6, atol=1e-6)


def test_free_and_distance_child_anchors(test, device):
    """The COM advances correctly through rotated, offset joint anchors."""
    for jtype in (JointType.FREE, JointType.DISTANCE):
        for com in ((0.0, 0.0, 0.0), (0.2, -0.1, 0.3)):
            builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
            child = builder.add_link(
                com=com,
                mass=1.0,
                inertia=wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            )
            parent_anchor = wp.transform(
                (0.1, -0.2, 0.3),
                wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.7),
            )
            child_anchor = wp.transform(
                (0.3, 0.1, -0.2),
                wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.6),
            )
            if jtype == JointType.FREE:
                joint = builder.add_joint_free(
                    child=child,
                    parent_xform=parent_anchor,
                    child_xform=child_anchor,
                )
            else:
                joint = builder.add_joint_distance(
                    parent=-1,
                    child=child,
                    parent_xform=parent_anchor,
                    child_xform=child_anchor,
                    max_distance=2.0,
                )
            builder.add_articulation([joint])
            model = builder.finalize(device=device)
            before, after = model.state(), model.state()
            before.joint_qd.assign(
                np.array([0.4, -0.3, 0.2, 0.5, -0.4, 0.6], dtype=np.float32)
            )
            newton.eval_fk(model, before.joint_q, before.joint_qd, before)
            pose = before.body_q.numpy()[0]
            com_before = pose[:3] + _quat_rotate(pose[3:], np.asarray(com))
            velocity = before.body_qd.numpy()[0]
            integrate_positions(
                model,
                before,
                after,
                before.joint_qd,
                _no_kinematic_dofs(model),
                DT,
            )
            newton.eval_fk(model, after.joint_q, after.joint_qd, after)
            pose_after = after.body_q.numpy()[0]
            com_after = pose_after[:3] + _quat_rotate(
                pose_after[3:], np.asarray(com)
            )
            np.testing.assert_allclose(
                com_after, com_before + DT * velocity[:3], atol=2e-6
            )
            np.testing.assert_allclose(
                pose_after[3:],
                _quat_step(pose[3:], velocity[3:], DT),
                atol=2e-6,
            )


def test_body_f_is_carried_forward(test, device):
    """`body_f` is copied from the input state through the step."""
    model = _build_model(device)
    state_in, state_out = model.state(), model.state()
    rng = np.random.default_rng(5)
    body_f = rng.standard_normal((model.body_count, 6)).astype(np.float32)
    state_in.body_f.assign(body_f)
    v = wp.zeros(model.joint_dof_count, dtype=wp.float32, device=device)
    integrate_positions(
        model, state_in, state_out, v, _no_kinematic_dofs(model), DT
    )
    np.testing.assert_array_equal(state_out.body_f.numpy(), body_f)


def test_rejects_wrong_output_dtypes(test, device):
    """Raise `TypeError` for wrongly typed output state arrays.

    `joint_q` must be float32 and `body_q` a transform array.
    """
    model = _build_model(device)
    state_in = model.state()
    v = wp.zeros(model.joint_dof_count, dtype=wp.float32, device=device)
    bad_q = SimpleNamespace(
        joint_q=wp.zeros(
            model.joint_coord_count, dtype=wp.float64, device=device
        ),
        body_q=wp.zeros(model.body_count, dtype=wp.transform, device=device),
    )
    with test.assertRaisesRegex(TypeError, "float32 joint_q"):
        integrate_positions(
            model, state_in, bad_q, v, _no_kinematic_dofs(model), DT
        )
    bad_body = SimpleNamespace(
        joint_q=wp.zeros(
            model.joint_coord_count, dtype=wp.float32, device=device
        ),
        body_q=wp.zeros((model.body_count, 7), dtype=wp.float32, device=device),
    )
    with test.assertRaisesRegex(TypeError, "float32 joint_q"):
        integrate_positions(
            model, state_in, bad_body, v, _no_kinematic_dofs(model), DT
        )


devices = get_test_devices()

add_function_test(
    TestDrakeIntegrate,
    "test_model_covers_every_joint_type",
    test_model_covers_every_joint_type,
    devices=devices,
)
for _jtype in (
    JointType.FREE,
    JointType.REVOLUTE,
    JointType.PRISMATIC,
    JointType.BALL,
    JointType.D6,
    JointType.FIXED,
    JointType.DISTANCE,
):
    add_function_test(
        TestDrakeIntegrate,
        f"test_one_step_matches_closed_form_{_jtype.name.lower()}",
        test_one_step_matches_closed_form,
        devices=devices,
        jtype=_jtype,
    )
add_function_test(
    TestDrakeIntegrate,
    "test_all_joints_in_one_launch",
    test_all_joints_in_one_launch,
    devices=devices,
)
add_function_test(
    TestDrakeIntegrate,
    "test_zero_velocity_is_identity",
    test_zero_velocity_is_identity,
    devices=devices,
)
add_function_test(
    TestDrakeIntegrate,
    "test_quaternion_norm_does_not_drift",
    test_quaternion_norm_does_not_drift,
    devices=devices,
)
add_function_test(
    TestDrakeIntegrate,
    "test_a_quaternion_off_unit_norm_is_renormalized",
    test_a_quaternion_off_unit_norm_is_renormalized,
    devices=devices,
)
add_function_test(
    TestDrakeIntegrate,
    "test_free_joint_round_trip_through_eval_fk",
    test_free_joint_round_trip_through_eval_fk,
    devices=devices,
)
add_function_test(
    TestDrakeIntegrate,
    "test_free_and_distance_child_anchors",
    test_free_and_distance_child_anchors,
    devices=devices,
)
add_function_test(
    TestDrakeIntegrate,
    "test_body_f_is_carried_forward",
    test_body_f_is_carried_forward,
    devices=devices,
)
add_function_test(
    TestDrakeIntegrate,
    "test_rejects_wrong_output_dtypes",
    test_rejects_wrong_output_dtypes,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
