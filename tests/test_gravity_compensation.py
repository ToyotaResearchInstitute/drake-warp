"""Per-body gravity compensation through `mujoco:gravcomp`.

A fraction c scales the gravity force at the COM to (1 − c) m g. A body
with c = 1 has zero gravitational acceleration. DrakeWarp applies this
correction directly to the gravity wrench, independently of actuator limits.
"""

from __future__ import annotations

import unittest
from dataclasses import replace

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import SolverDrake
from drake_warp.intake.field_readers import body_gravity_compensation
from drake_warp.params import DrakeParams
from unittest_utils import add_function_test, get_test_devices


class TestDrakeGravityCompensation(unittest.TestCase):
    """See the module docstring."""


DT = 0.01
STEPS = 10
MAX_CONTACT = 8


def _fall_speed(scene, device, steps: int = STEPS) -> float:
    """Return the vertical velocity in m/s after `steps` unconstrained steps."""
    model = scene.newton_model
    solver = SolverDrake(
        model, config=replace(DrakeParams(), max_rigid_contacts=MAX_CONTACT)
    )
    state_in = scene.newton_state
    state_out = model.state()
    for _ in range(steps):
        state_in.clear_forces()
        solver.step(state_in, state_out, scene.newton_control, None, DT)
        state_in, state_out = state_out, state_in
    wp.synchronize_device(device)
    scene.newton_state = state_in
    return float(state_in.body_qd.numpy()[0][2])


def test_gravcomp_scales_the_gravity_wrench(test, device, fraction):
    """A body accelerates at (1 - gravcomp)·g, hovering at 1.0."""
    scene = fixtures.gravity_compensated_cube(fraction=fraction, device=device)
    g = float(scene.newton_model.gravity.numpy()[0][2])
    expected = (1.0 - fraction) * g * DT * STEPS
    np.testing.assert_allclose(
        _fall_speed(scene, device), expected, rtol=1e-06, atol=1e-05
    )


def test_full_compensation_leaves_the_body_where_it_started(test, device):
    """Hold a fully compensated body at its initial height over 200 steps."""
    scene = fixtures.gravity_compensated_cube(fraction=1.0, device=device)
    z_before = float(scene.newton_state.body_q.numpy()[0][2])
    _fall_speed(scene, device, steps=200)
    z_after = float(scene.newton_state.body_q.numpy()[0][2])
    np.testing.assert_allclose(z_after, z_before, rtol=1e-06, atol=1e-06)


def test_gravcomp_array_is_the_model_s_own(test, device):
    """Alias the model's `gravcomp` array rather than copying it.

    Domain randomization writes `gravcomp` in place, so a snapshot taken at
    construction would not follow those writes.
    """
    scene = fixtures.gravity_compensated_cube(fraction=0.5, device=device)
    model = scene.newton_model
    solver = SolverDrake(
        model, config=replace(DrakeParams(), max_rigid_contacts=MAX_CONTACT)
    )
    assert (
        solver.free_motion.model_body_gravcomp.ptr == model.mujoco.gravcomp.ptr
    )


def test_gravcomp_is_read_live_without_any_notify(test, device):
    """A `gravcomp` written mid-run applies next step without notify.

    Steps an uncompensated body, switches compensation on in place, and steps
    again: the velocity stops changing only if the kernel re-reads the array.
    """
    scene = fixtures.gravity_compensated_cube(fraction=0.0, device=device)
    model = scene.newton_model
    solver = SolverDrake(
        model, config=replace(DrakeParams(), max_rigid_contacts=MAX_CONTACT)
    )
    state_in = scene.newton_state
    state_out = model.state()

    def step_n(n):
        nonlocal state_in, state_out
        for _ in range(n):
            state_in.clear_forces()
            solver.step(state_in, state_out, scene.newton_control, None, DT)
            state_in, state_out = state_out, state_in
        wp.synchronize_device(device)
        return float(state_in.body_qd.numpy()[0][2])

    falling = step_n(STEPS)
    assert falling < -0.5  # The body is falling before compensation is enabled.

    model.mujoco.gravcomp.assign(np.ones_like(model.mujoco.gravcomp.numpy()))
    np.testing.assert_allclose(step_n(STEPS), falling, rtol=1e-06, atol=1e-06)


def test_a_model_without_the_mujoco_namespace_has_no_gravcomp(test, device):
    """Report no `gravcomp` array for a model without the `mujoco` namespace.

    Every model built directly from a `newton.ModelBuilder` takes this path.
    """
    scene = fixtures.free_cube(device=device)
    model = scene.newton_model
    assert body_gravity_compensation(model) is None

    solver = SolverDrake(
        model, config=replace(DrakeParams(), max_rigid_contacts=MAX_CONTACT)
    )
    assert solver.free_motion.model_body_gravcomp is None


def test_accessor_returns_none_for_an_object_with_no_namespace(test, _device):
    """Return `None` rather than raising for an object without the namespace."""
    assert body_gravity_compensation(newton.ModelBuilder()) is None


devices = get_test_devices()

add_function_test(
    TestDrakeGravityCompensation,
    "test_gravcomp_scales_the_gravity_wrench_0_0",
    test_gravcomp_scales_the_gravity_wrench,
    devices=devices,
    fraction=0.0,
)
add_function_test(
    TestDrakeGravityCompensation,
    "test_gravcomp_scales_the_gravity_wrench_0_25",
    test_gravcomp_scales_the_gravity_wrench,
    devices=devices,
    fraction=0.25,
)
add_function_test(
    TestDrakeGravityCompensation,
    "test_gravcomp_scales_the_gravity_wrench_1_0",
    test_gravcomp_scales_the_gravity_wrench,
    devices=devices,
    fraction=1.0,
)
add_function_test(
    TestDrakeGravityCompensation,
    "test_full_compensation_leaves_the_body_where_it_started",
    test_full_compensation_leaves_the_body_where_it_started,
    devices=devices,
)
add_function_test(
    TestDrakeGravityCompensation,
    "test_gravcomp_array_is_the_model_s_own",
    test_gravcomp_array_is_the_model_s_own,
    devices=devices,
)
add_function_test(
    TestDrakeGravityCompensation,
    "test_gravcomp_is_read_live_without_any_notify",
    test_gravcomp_is_read_live_without_any_notify,
    devices=devices,
)
add_function_test(
    TestDrakeGravityCompensation,
    "test_a_model_without_the_mujoco_namespace_has_no_gravcomp",
    test_a_model_without_the_mujoco_namespace_has_no_gravcomp,
    devices=devices,
)
add_function_test(
    TestDrakeGravityCompensation,
    "test_accessor_returns_none_for_an_object_with_no_namespace",
    test_accessor_returns_none_for_an_object_with_no_namespace,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
