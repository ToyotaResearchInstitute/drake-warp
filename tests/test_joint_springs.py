"""Passive joint springs (`joint_stiffness`, `joint_rest_q`).

Each world holds a ball-jointed body, then a separate hinge carrying the
spring. The ball has four coordinates and three DOFs, so the hinge's
coordinate index differs from its DOF index, and each world gets its own rest
angle. Gravity is off and the hinge's COM is on its axis, so the hinge obeys
I q̈ = k (q_rest - q), integrated as

    (I + h² k) v_{n+1} = I v_n + h k (q_rest - q_n),   q_{n+1} = q_n + h v_{n+1},

with I the axial inertia plus armature.
"""

import unittest

import newton
import numpy as np
import warp as wp

from drake_warp import SolverDrake
from drake_warp.intake.support import check_supported_drive_parameters
from unittest_utils import add_function_test, get_test_devices


class TestJointSprings(unittest.TestCase):
    pass


H = 0.01
I_AXIS = 0.02  # Hinge body inertia about the x axis [kg·m²].
NUM_WORLDS = 3
# Per world: rest angle q_rest [rad] and initial angle q_0 [rad].
REST = np.array([0.4, -0.3, 0.0])
Q0 = np.array([0.1, 0.2, -0.5])


def _model(device, *, stiffness=0.0, ball_stiffness=0.0):
    """Return the replicated ball-plus-spring-hinge model.

    The ball joint is DOFs 0-2 and coordinates 0-3 of each world; the hinge
    is DOF 3 and coordinate 4.
    """
    w = newton.ModelBuilder()
    inertia = wp.mat33(I_AXIS, 0.0, 0.0, 0.0, 0.03, 0.0, 0.0, 0.0, 0.04)
    ball = w.add_link(
        xform=wp.transform(wp.vec3(2.0, 0.0, 0.0), wp.quat_identity()),
        mass=1.0,
        inertia=inertia,
    )
    j_ball = w.add_joint_ball(
        parent=-1,
        child=ball,
        parent_xform=wp.transform(wp.vec3(2.0, 0.0, 0.0), wp.quat_identity()),
    )
    w.add_articulation([j_ball])
    arm = w.add_link(mass=1.0, inertia=inertia)
    j_hinge = w.add_joint_revolute(
        parent=-1, child=arm, axis=wp.vec3(1.0, 0.0, 0.0)
    )
    w.add_articulation([j_hinge])
    scene = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    scene.replicate(w, NUM_WORLDS)
    model = scene.finalize(device=device)

    stiffness_np = np.zeros(model.joint_dof_count, dtype=np.float32)
    stiffness_np[3::4] = stiffness
    stiffness_np[0::4] = ball_stiffness
    model.joint_stiffness.assign(stiffness_np)
    rest = model.joint_rest_q.numpy()
    rest[4::5] = REST
    model.joint_rest_q.assign(rest)
    return model


def _hinge_inertia(model) -> float:
    return I_AXIS + float(model.joint_armature.numpy()[3])


def _reference(model, k: float, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Float64 implicit-Euler hinge angles and rates, [NUM_WORLDS] each."""
    inertia = _hinge_inertia(model)
    q, v = Q0.astype(np.float64), np.zeros(NUM_WORLDS)
    for _ in range(steps):
        v = (inertia * v + H * k * (REST - q)) / (inertia + H * H * k)
        q = q + H * v
    return q, v


def _states(model):
    state, output = model.state(), model.state()
    q = state.joint_q.numpy()
    q[4::5] = Q0
    state.joint_q.assign(q)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    return state, output


def test_spring_matches_implicit_euler(test, device):
    """Steps track the float64 implicit-Euler recurrence in every world.

    k = 2 N·m/rad runs about one period (ω = 10 rad/s). The stiff k makes
    h² k / I ≈ 5, where explicit Euler is unstable and implicit Euler damps
    each step by about 0.4, so it runs only a few steps before the motion
    falls below float32 resolution.
    """
    for k, steps in ((2.0, 60), (5.0 * I_AXIS / H**2, 4)):
        model = _model(device, stiffness=k)
        solver = SolverDrake(model)
        state, output = _states(model)
        control = model.control()
        for _ in range(steps):
            solver.step(state, output, control, None, H)
            state, output = output, state
        q_ref, v_ref = _reference(model, k, steps)
        np.testing.assert_allclose(
            state.joint_q.numpy()[4::5],
            q_ref,
            rtol=1e-4,
            atol=1e-6,
            err_msg=f"k={k}",
        )
        np.testing.assert_allclose(
            state.joint_qd.numpy()[3::4],
            v_ref,
            rtol=1e-4,
            atol=1e-6,
            err_msg=f"k={k}",
        )
        # The ball joint carries no spring and stays at rest.
        np.testing.assert_allclose(
            state.joint_qd.numpy().reshape(NUM_WORLDS, 4)[:, :3],
            0.0,
            atol=1e-6,
            err_msg=f"k={k}",
        )


def test_spring_is_not_an_effort_limited_drive(test, device):
    """A zero-gain drive with a zero effort limit does not clamp the spring."""
    k = 3.0
    model = _model(device, stiffness=k)
    modes = model.joint_target_mode.numpy()
    modes[3::4] = int(newton.JointTargetMode.POSITION)
    model.joint_target_mode.assign(modes)
    model.joint_target_ke.zero_()
    model.joint_target_kd.zero_()
    model.joint_effort_limit.zero_()
    solver = SolverDrake(model)
    state, output = _states(model)
    solver.step(state, output, model.control(), None, H)
    _, v_ref = _reference(model, k, 1)
    np.testing.assert_allclose(
        output.joint_qd.numpy()[3::4], v_ref, rtol=1e-4, atol=1e-7
    )


def test_spring_follows_live_edits_and_graph_replay(test, device):
    """A spring switched on by notification acts in a captured graph.

    The model starts with no stiffness, so the spring gate is off when the
    graph is captured. Rest coordinates are read live.
    """
    model = _model(device)
    solver = SolverDrake(model)
    state, output = _states(model)
    control = model.control()
    solver.step(state, output, control, None, H)
    np.testing.assert_allclose(output.joint_qd.numpy()[3::4], 0.0, atol=1e-7)

    with wp.ScopedCapture(device=device) as capture:
        solver.step(state, output, control, None, H)
    k = 4.0
    stiffness = model.joint_stiffness.numpy()
    stiffness[3::4] = k
    model.joint_stiffness.assign(stiffness)
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES)
    wp.capture_launch(capture.graph)
    _, v_ref = _reference(model, k, 1)
    np.testing.assert_allclose(
        output.joint_qd.numpy()[3::4], v_ref, rtol=1e-4, atol=1e-7
    )

    rest = model.joint_rest_q.numpy()
    rest[4::5] = Q0
    model.joint_rest_q.assign(rest)
    solver.notify_model_changed(
        newton.ModelFlags.JOINT_REFERENCE_POSE_PROPERTIES
    )
    wp.capture_launch(capture.graph)
    np.testing.assert_allclose(output.joint_qd.numpy()[3::4], 0.0, atol=1e-6)


def test_spring_is_excluded_from_joint_external_f(test, device):
    """The spring is the joint's own force, so f_ext on the hinge is zero.

    With no other load, the hinge's momentum change is all spring impulse;
    counting the spring as external would report I (v - v_n) / h ≠ 0.
    """
    model = _model(device, stiffness=3.0)
    solver = SolverDrake(model)
    observables = solver.observables({"joint_external_f"})
    state, output = _states(model)
    solver.step(
        state, output, model.control(), None, H, observables=observables
    )
    assert np.all(np.abs(output.joint_qd.numpy()[3::4][:2]) > 1e-3)
    np.testing.assert_allclose(
        observables.joint_external_f.numpy(), 0.0, atol=1e-4
    )


class TestJointSpringValidation(unittest.TestCase):
    def test_stiffness_on_a_ball_joint_is_rejected(self):
        with self.assertRaisesRegex(NotImplementedError, "joint_stiffness"):
            SolverDrake(_model("cpu", ball_stiffness=1.0))

    def test_stiffness_must_be_finite_and_nonnegative(self):
        model = _model("cpu", stiffness=1.0)
        for value in (-1.0, np.inf, np.nan):
            with self.subTest(value=value):
                model.joint_stiffness.fill_(value)
                with self.assertRaisesRegex(ValueError, "joint_stiffness"):
                    check_supported_drive_parameters(model)

    def test_rest_coordinates_must_be_finite(self):
        model = _model("cpu", stiffness=1.0)
        solver = SolverDrake(model)
        rest = model.joint_rest_q.numpy()
        rest[4] = np.nan
        model.joint_rest_q.assign(rest)
        with self.assertRaisesRegex(ValueError, "joint_rest_q"):
            solver.notify_model_changed(
                newton.ModelFlags.JOINT_REFERENCE_POSE_PROPERTIES
            )


devices = get_test_devices()
for _test in (
    test_spring_matches_implicit_euler,
    test_spring_is_not_an_effort_limited_drive,
    test_spring_follows_live_edits_and_graph_replay,
    test_spring_is_excluded_from_joint_external_f,
):
    add_function_test(TestJointSprings, _test.__name__, _test, devices=devices)


if __name__ == "__main__":
    unittest.main()
