"""Prescribed root-frame motion: a root `joint_X_p` rewritten between steps.

Newton animates a fixed-base articulation by rewriting its root joint's parent
transform (`example_robot_allegro_hand` does this every substep). The state
carries no velocity for that motion, so `dynamics/prescribed.py` differences
consecutive `joint_X_p` values into the base's twist and applies it to every
body of the articulation wherever a kinematic body's velocity enters the
contact law. The scene is a welded plate driven by its root transform,
carrying a free box.
"""

from __future__ import annotations

import unittest

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import SolverDrake
from drake_warp.dynamics.prescribed import (
    PrescribedRootMotion,
    world_rooted_articulations,
)
from drake_warp.params import DrakeParams
from unittest_utils import add_function_test, get_test_devices


class TestDrakePrescribedMotion(unittest.TestCase):
    """See the module docstring."""


PARAMS = DrakeParams(max_rigid_contacts=64)
DT = 1.0 / 400.0
PLATE_TOP = 0.22
BOX_HALF = 0.03
SPEED = 0.25  # plate speed along x [m/s]


def _setup(device, *, box_height=PLATE_TOP + BOX_HALF):
    scene = fixtures.animated_base_platform(device=device)
    model = scene.newton_model
    q = model.joint_q.numpy()
    q[2] = (
        box_height  # The box's FREE joint leads the coordinates: [x, y, z, quat].
    )
    model.joint_q.assign(q)
    solver = SolverDrake(model, config=PARAMS)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    pipeline = scene.collision_pipeline()
    contacts = pipeline.contacts()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    return scene, model, solver, state_0, state_1, control, pipeline, contacts


def _move_root(model, x: float) -> None:
    """Rewrite the x translation of the plate's root `joint_X_p`."""
    X = model.joint_X_p.numpy()
    X[0, 0] = x
    model.joint_X_p.assign(X)


def _roll(
    model,
    solver,
    state_0,
    state_1,
    control,
    pipeline,
    contacts,
    steps,
    *,
    speed=SPEED,
    t0=0,
):
    """Step `steps` times with the plate translating at `speed` m/s along x.

    Returns:
        `(state_0, state_1, plate_qd)`: the swapped states and the plate's
        `body_qd` after each step, shape [steps, 6].
    """
    plate_qd = []
    for n in range(steps):
        _move_root(model, speed * (t0 + n + 1) * DT)
        state_0.clear_forces()
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT)
        state_0, state_1 = state_1, state_0
        plate_qd.append(state_0.body_qd.numpy()[0].copy())
    return state_0, state_1, np.asarray(plate_qd)


def test_a_fixed_base_is_recognised_as_a_world_rooted_articulation(
    test, device
):
    """FIXED and FREE roots are world-rooted; KINEMATIC roots are not."""
    scene = fixtures.animated_base_platform(device=device)
    roots, body_root_joint = world_rooted_articulations(scene.newton_model)
    assert sorted(roots.tolist()) == [0, 1]
    assert body_root_joint.tolist() == [0, 1]

    # A KINEMATIC root carries its own prescribed velocity and is excluded.
    platform = fixtures.kinematic_platform(device=device)
    roots, body_root_joint = world_rooted_articulations(platform.newton_model)
    assert roots.tolist() == [1]  # The box's joint only.
    assert body_root_joint.tolist() == [-1, 1]


def test_a_translating_root_carries_its_load(test, device):
    """A translating root carries a resting box along.

    The plate's root transform translates at 0.25 m/s.

    Friction transmits the inferred root velocity to the box; without it the box
    keeps its world position while the plate moves out from under it.
    """
    _scene, model, solver, state_0, state_1, control, pipeline, contacts = (
        _setup(device)
    )
    steps = 400
    state_0, _, plate_qd = _roll(
        model, solver, state_0, state_1, control, pipeline, contacts, steps
    )

    plate_x = SPEED * steps * DT
    box_x = float(state_0.joint_q.numpy()[0])
    box_z = float(state_0.joint_q.numpy()[2])
    assert abs(box_x - plate_x) < 0.01, (
        f"box at x={box_x:.3f} did not ride along with the plate at x={plate_x:.3f}"
    )
    np.testing.assert_allclose(box_z, PLATE_TOP + BOX_HALF, atol=0.002)

    # The plate has no dofs, yet from the second step on (the first primes the
    # history) its reported velocity is the prescribed one.
    np.testing.assert_allclose(plate_qd[1:, 0], SPEED, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(plate_qd[1:, 1:], 0.0, atol=1e-6)


def test_a_rotating_root_reports_its_angular_velocity(test, device):
    """A rewritten root rotation reports an angular velocity.

    The velocity is about the root frame.
    """
    _scene, model, solver, state_0, state_1, control, pipeline, contacts = (
        _setup(device, box_height=1.0)
    )
    omega = 0.5  # Angular speed about z [rad/s].
    for n in range(4):
        X = model.joint_X_p.numpy()
        X[0, 3:7] = wp.quat_from_axis_angle(
            wp.vec3(0.0, 0.0, 1.0), omega * (n + 1) * DT
        )
        model.joint_X_p.assign(X)
        state_0.clear_forces()
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT)
        state_0, state_1 = state_1, state_0
    plate_qd = state_0.body_qd.numpy()[0]
    np.testing.assert_allclose(
        plate_qd[3:6], [0.0, 0.0, omega], rtol=1e-3, atol=1e-5
    )
    # The plate's COM sits on the root's z axis, so it has no linear velocity.
    np.testing.assert_allclose(plate_qd[0:3], 0.0, atol=1e-5)


def test_a_root_rotating_about_a_general_axis_reports_all_three_rates(
    test, device, alternate_quaternion_sign
):
    """A root turning about a skew axis reports ω times that unit axis.

    The axis has three different components, so each rate is checked
    separately. With `alternate_quaternion_sign` every other stored rotation is
    negated, which is the same rotation, so the stored quaternion's `w` changes
    sign from one rewrite to the next; the velocity must not.
    """
    _scene, model, solver, state_0, state_1, control, pipeline, contacts = (
        _setup(device, box_height=1.0)
    )
    omega = 2.0
    axis = np.array([1.0, 2.0, 3.0]) / np.sqrt(14.0)
    for n in range(4):
        q = np.array(
            wp.quat_from_axis_angle(
                wp.vec3(*axis.astype(np.float32)), omega * (n + 1) * DT
            )
        )
        if alternate_quaternion_sign and n % 2 == 0:
            q = -q
        X = model.joint_X_p.numpy()
        X[0, 3:7] = q
        model.joint_X_p.assign(X)
        state_0.clear_forces()
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT)
        state_0, state_1 = state_1, state_0
    plate_qd = state_0.body_qd.numpy()[0]
    np.testing.assert_allclose(
        plate_qd[3:6], omega * axis, rtol=1e-3, atol=1e-5
    )
    np.testing.assert_allclose(plate_qd[0:3], 0.0, atol=1e-5)


def test_the_first_step_infers_no_motion(test, device):
    """Treat a root rewrite before the first step as a pose with zero velocity.

    The first step primes the `joint_X_p` history, so only the next rewrite is
    differenced into a velocity.
    """
    _scene, model, solver, state_0, state_1, control, pipeline, contacts = (
        _setup(device, box_height=1.0)
    )
    _move_root(model, 0.3)  # A 0.3 m jump before the first step.
    state_0.clear_forces()
    pipeline.collide(state_0, contacts)
    solver.step(state_0, state_1, control, contacts, DT)
    np.testing.assert_allclose(state_1.body_qd.numpy()[0], 0.0, atol=1e-7)

    _move_root(model, 0.3 + SPEED * DT)
    state_1.clear_forces()
    solver.step(state_1, state_0, control, contacts, DT)
    np.testing.assert_allclose(state_0.body_qd.numpy()[0, 0], SPEED, rtol=1e-4)


def test_reset_reprimes_the_history(test, device):
    """The first root rewrite after `reset()` has zero velocity."""
    _scene, model, solver, state_0, state_1, control, pipeline, contacts = (
        _setup(device, box_height=1.0)
    )
    state_0, state_1, plate_qd = _roll(
        model, solver, state_0, state_1, control, pipeline, contacts, 3
    )
    np.testing.assert_allclose(plate_qd[-1, 0], SPEED, rtol=1e-4)

    solver.reset(state_0)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    _move_root(model, 5.0)  # A large jump, as after a randomized reset.
    state_0.clear_forces()
    pipeline.collide(state_0, contacts)
    solver.step(state_0, state_1, control, contacts, DT)
    np.testing.assert_allclose(state_1.body_qd.numpy()[0], 0.0, atol=1e-7)


def test_a_static_root_adds_nothing(test, device):
    """An unchanged `joint_X_p` infers zero velocity; the box rests."""
    _scene, model, solver, state_0, state_1, control, pipeline, contacts = (
        _setup(device)
    )
    state_0, _, plate_qd = _roll(
        model,
        solver,
        state_0,
        state_1,
        control,
        pipeline,
        contacts,
        200,
        speed=0.0,
    )
    np.testing.assert_allclose(plate_qd, 0.0, atol=0.0)
    q = state_0.joint_q.numpy()
    np.testing.assert_allclose(q[0:2], 0.0, atol=1e-4)
    np.testing.assert_allclose(q[2], PLATE_TOP + BOX_HALF, atol=0.002)


def test_prescribed_history_respects_world_mask(test, device):
    """False and selective reset masks preserve unselected roots.

    Their offsets are preserved too.
    """
    world = newton.ModelBuilder()
    body = world.add_link(
        mass=1.0, inertia=wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    )
    world.add_articulation([world.add_joint_fixed(parent=-1, child=body)])
    builder = newton.ModelBuilder()
    builder.replicate(world, 2)
    model = builder.finalize(device=device)
    motion = PrescribedRootMotion(model)
    state = model.state()
    with wp.ScopedCapture(device=device) as capture:
        motion.compute(state.body_q, DT)

    def compute():
        wp.capture_launch(capture.graph)

    compute()
    transforms = model.joint_X_p.numpy()
    transforms[:, 0] += DT * SPEED
    model.joint_X_p.assign(transforms)
    compute()
    previous = motion.prev_X_p.numpy().copy()
    offsets = motion.body_offset.numpy().copy()
    twists = motion.joint_twist.numpy().copy()
    primed = motion.primed.numpy().copy()
    motion.reset(wp.array([False, False, False], dtype=bool, device=device))
    np.testing.assert_array_equal(motion.prev_X_p.numpy(), previous)
    np.testing.assert_array_equal(motion.body_offset.numpy(), offsets)
    np.testing.assert_array_equal(motion.joint_twist.numpy(), twists)
    np.testing.assert_array_equal(motion.primed.numpy(), primed)
    motion.reset(wp.array([True, False, False], dtype=bool, device=device))
    np.testing.assert_array_equal(motion.body_offset.numpy()[1], offsets[1])
    np.testing.assert_array_equal(motion.joint_twist.numpy()[1], twists[1])
    transforms[:, 0] += DT * SPEED
    model.joint_X_p.assign(transforms)
    compute()
    np.testing.assert_allclose(motion.body_offset.numpy()[0], 0.0, atol=0.0)
    np.testing.assert_allclose(
        motion.body_offset.numpy()[1, 0], SPEED, rtol=1e-4
    )


def test_unpartitioned_root_reset_mask(test, device):
    """Reset the implicit world of an unpartitioned single-world model."""
    model = fixtures.parent_force_pendulum(device=device)
    np.testing.assert_array_equal(model.joint_world.numpy(), [-1])
    motion = PrescribedRootMotion(model)
    state = model.state()
    motion.compute(state.body_q, DT)
    transforms = model.joint_X_p.numpy()
    transforms[:, 0] += DT * SPEED
    model.joint_X_p.assign(transforms)
    motion.compute(state.body_q, DT)
    motion.reset(wp.array([True, False], dtype=bool, device=device))
    np.testing.assert_array_equal(motion.primed.numpy(), [0])
    np.testing.assert_allclose(motion.body_offset.numpy(), 0.0, atol=0.0)
    transforms[:, 0] += DT * SPEED
    model.joint_X_p.assign(transforms)
    motion.compute(state.body_q, DT)
    np.testing.assert_allclose(motion.body_offset.numpy(), 0.0, atol=0.0)


devices = get_test_devices()

for _name, _fn in (
    (
        "test_a_fixed_base_is_recognised_as_a_world_rooted_articulation",
        test_a_fixed_base_is_recognised_as_a_world_rooted_articulation,
    ),
    (
        "test_a_translating_root_carries_its_load",
        test_a_translating_root_carries_its_load,
    ),
    (
        "test_a_rotating_root_reports_its_angular_velocity",
        test_a_rotating_root_reports_its_angular_velocity,
    ),
    (
        "test_the_first_step_infers_no_motion",
        test_the_first_step_infers_no_motion,
    ),
    ("test_reset_reprimes_the_history", test_reset_reprimes_the_history),
    ("test_a_static_root_adds_nothing", test_a_static_root_adds_nothing),
    (
        "test_prescribed_history_respects_world_mask",
        test_prescribed_history_respects_world_mask,
    ),
    ("test_unpartitioned_root_reset_mask", test_unpartitioned_root_reset_mask),
):
    add_function_test(TestDrakePrescribedMotion, _name, _fn, devices=devices)
for _name, _flip in (
    (
        "test_a_root_rotating_about_a_general_axis_reports_all_three_rates",
        False,
    ),
    (
        "test_a_root_rotating_about_a_general_axis_reports_all_three_rates"
        "_with_alternating_quaternion_signs",
        True,
    ),
):
    add_function_test(
        TestDrakePrescribedMotion,
        _name,
        test_a_root_rotating_about_a_general_axis_reports_all_three_rates,
        devices=devices,
        alternate_quaternion_sign=_flip,
    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
