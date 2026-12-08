"""Joint-state resets, velocity warm starts, and prescribed-pose history."""

import unittest

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import SolverDrake
from drake_warp.params import DrakeParams
from unittest_utils import add_function_test, get_test_devices


class TestDrakeSolverReset(unittest.TestCase):
    """See the module docstring."""


DT = 1.0 / 240.0


def _sim(device, num_worlds=2):
    """Return a `two_cubes` model, its solver and a `step(n)` closure."""
    scene = fixtures.two_cubes(num_worlds=num_worlds, device=device)
    model = scene.newton_model
    solver = SolverDrake(model, config=DrakeParams(max_rigid_contacts=64))
    state_0 = scene.newton_state
    state_1 = model.state()
    pipeline = scene.collision_pipeline()
    contacts = pipeline.contacts()
    control = scene.newton_control

    def step(n=1):
        """Advance `n` ≥ 0 steps and return the current input state."""
        nonlocal state_0, state_1
        for _ in range(n):
            state_0.clear_forces()
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, DT)
            state_0, state_1 = state_1, state_0
        return state_0

    return model, solver, step


def _poison(solver, worlds=None):
    """Write NaN into the warm start of `worlds`, as divergence does.

    `None` selects all worlds.
    """
    v = solver.convex_solve.v_flat.numpy()
    n = solver.dof_per_env
    if worlds is None:
        v[:] = np.nan
    else:
        for w in worlds:
            v[w * n : (w + 1) * n] = np.nan
    solver.convex_solve.v_flat.assign(v)


def _per_world(arr, num_worlds):
    return np.asarray(arr).reshape(num_worlds, -1)


def _world_mask(device, num_worlds, selected):
    """Return Newton's reset mask: one per world plus global (-1)."""
    mask = np.zeros(num_worlds + 1, dtype=bool)
    mask[list(selected)] = True
    return wp.array(mask, dtype=wp.bool, device=device)


# ---------------------------------------------------------------------------
# The warm start.
# ---------------------------------------------------------------------------


def test_warm_start_is_the_previous_step_solution(test, device):
    """The converged `v_flat` warm-starts the next solve."""
    _model, solver, step = _sim(device)
    state = step(5)
    np.testing.assert_array_equal(
        solver.convex_solve.v_flat.numpy(), state.joint_qd.numpy()
    )


def test_fresh_solver_warm_starts_from_the_model_defaults(test, device):
    """A never-stepped solver warm-starts from `model.joint_qd`."""
    scene = fixtures.free_cube(num_worlds=2, device=device)
    model = scene.newton_model
    model.joint_qd.assign(np.arange(model.joint_dof_count, dtype=np.float32))
    solver = SolverDrake(model, config=DrakeParams(max_rigid_contacts=64))
    np.testing.assert_array_equal(
        solver.convex_solve.v_flat.numpy(), model.joint_qd.numpy()
    )


def test_reset_runtime_state_reseeds_every_world(test, device):
    """`reset_runtime_state()` restores the construction state.

    The warm start is included.
    """
    model, solver, step = _sim(device)
    step(4)
    assert not np.allclose(
        solver.convex_solve.v_flat.numpy(), model.joint_qd.numpy()
    )

    solver.reset_runtime_state()

    assert solver.last_solve_result is None
    np.testing.assert_array_equal(
        solver.convex_solve.v_flat.numpy(), model.joint_qd.numpy()
    )


# ---------------------------------------------------------------------------
# What `reset` writes.
# ---------------------------------------------------------------------------


def test_reset_restores_the_model_defaults(test, device):
    """Reset restores every world's joint state and warm start.

    Both come from the model defaults.
    """
    model, solver, step = _sim(device)
    state = step(10)
    assert not np.allclose(state.joint_q.numpy(), model.joint_q.numpy())

    solver.reset(state)

    np.testing.assert_array_equal(state.joint_q.numpy(), model.joint_q.numpy())
    np.testing.assert_array_equal(
        state.joint_qd.numpy(), model.joint_qd.numpy()
    )
    np.testing.assert_array_equal(
        solver.convex_solve.v_flat.numpy(), model.joint_qd.numpy()
    )


def test_reset_only_touches_the_selected_worlds(test, device):
    """Reset changes only the worlds selected by the mask."""
    model, solver, step = _sim(device, num_worlds=3)
    state = step(10)
    q_before = state.joint_q.numpy().copy()
    qd_before = state.joint_qd.numpy().copy()
    v_before = solver.convex_solve.v_flat.numpy().copy()

    solver.reset(state, _world_mask(device, 3, [0, 2]))

    q = _per_world(state.joint_q.numpy(), 3)
    qd = _per_world(state.joint_qd.numpy(), 3)
    v = _per_world(solver.convex_solve.v_flat.numpy(), 3)
    q_default = _per_world(model.joint_q.numpy(), 3)
    qd_default = _per_world(model.joint_qd.numpy(), 3)
    for w in (0, 2):
        np.testing.assert_array_equal(q[w], q_default[w])
        np.testing.assert_array_equal(qd[w], qd_default[w])
        np.testing.assert_array_equal(v[w], qd_default[w])
    np.testing.assert_array_equal(q[1], _per_world(q_before, 3)[1])
    np.testing.assert_array_equal(qd[1], _per_world(qd_before, 3)[1])
    np.testing.assert_array_equal(v[1], _per_world(v_before, 3)[1])


def test_state_flags_select_the_joint_quantity_but_never_the_warm_start(
    test, device
):
    """Reset re-seeds the warm start for any `StateFlags`.

    The warm start comes from the state's joint velocity.

    With `JOINT_Q` alone the velocity is untouched and the warm start re-seeds
    from it; with `NONE` a host that authored the state itself gets the same
    re-seed without any joint quantity being rewritten.
    """
    model, solver, step = _sim(device)
    state = step(10)
    qd_before = state.joint_qd.numpy().copy()

    solver.reset(state, flags=newton.StateFlags.JOINT_Q)

    np.testing.assert_array_equal(state.joint_q.numpy(), model.joint_q.numpy())
    np.testing.assert_array_equal(state.joint_qd.numpy(), qd_before)
    np.testing.assert_array_equal(solver.convex_solve.v_flat.numpy(), qd_before)

    step(1)
    solver.reset(state, flags=newton.StateFlags.NONE)
    np.testing.assert_array_equal(
        solver.convex_solve.v_flat.numpy(), state.joint_qd.numpy()
    )


def test_reset_requires_a_state_and_a_canonical_mask(test, device):
    """Reject a missing state and a mask of wrong length or dtype."""
    _model, solver, step = _sim(device)
    state = step(0)
    with test.assertRaises(ValueError):
        solver.reset(None)
    with test.assertRaises(ValueError):
        solver.reset(state, wp.zeros(7, dtype=wp.bool, device=device))
    with test.assertRaises(TypeError):
        solver.reset(state, wp.zeros(3, dtype=wp.int32, device=device))


# ---------------------------------------------------------------------------
# Isaac Lab's reset path: a diverged world must recover.
# ---------------------------------------------------------------------------


def test_nan_warm_start_survives_a_state_rewrite(test, device):
    """A state rewrite without `reset()` keeps a NaN warm start.

    This is the control case for the recovery tests below: the NaN lives in
    `v_flat`, not in the state, so the reset hook must clear it.
    """
    model, solver, step = _sim(device)
    step(3)
    _poison(solver)
    state = step(1)
    assert not np.isfinite(state.joint_qd.numpy()).all()

    state.joint_q.assign(model.joint_q.numpy())
    state.joint_qd.assign(model.joint_qd.numpy())
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    state = step(3)

    assert not np.isfinite(state.joint_qd.numpy()).all()


def test_reset_recovers_a_nan_world(test, device):
    """`reset()` recovers a world whose warm start holds NaN."""
    model, solver, step = _sim(device)
    step(3)
    _poison(solver)
    state = step(1)
    assert not np.isfinite(state.joint_qd.numpy()).all()

    solver.reset(state)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    state = step(5)

    assert np.isfinite(state.joint_q.numpy()).all()
    assert np.isfinite(state.joint_qd.numpy()).all()


def test_reset_recovers_only_the_masked_world(test, device):
    """Reset recovers only the masked NaN world.

    An unmasked diverged world stays diverged.

    This checks both that worlds do not couple through the solve and that the
    mask restricts what is cleared.
    """
    model, solver, step = _sim(device)
    step(3)
    _poison(solver)
    state = step(1)
    assert not np.isfinite(state.joint_qd.numpy()).all()

    solver.reset(state, _world_mask(device, 2, [0]))
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    state = step(5)

    qd = _per_world(state.joint_qd.numpy(), 2)
    q = _per_world(state.joint_q.numpy(), 2)
    assert np.isfinite(qd[0]).all() and np.isfinite(q[0]).all()
    assert not np.isfinite(qd[1]).all()


def test_reset_is_a_valid_start_for_a_settling_stack(test, device):
    """After `reset()`, the stack settles as from a fresh start.

    A warm start left at zero or at a stale velocity still converges, so this
    checks that the re-seed is correct and not merely finite.
    """
    model, solver, step = _sim(device, num_worlds=2)
    state = step(60)
    settled = state.joint_q.numpy().copy()

    solver.reset(state)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    state = step(60)

    np.testing.assert_allclose(
        state.joint_q.numpy(), settled, rtol=0, atol=2e-4
    )


def test_finite_state_rewrite_matches_fresh_solver_after_reset(test, device):
    """Reseed a rewritten world eagerly and on captured reset/step replay."""
    scene = fixtures.free_cube(num_worlds=2, device=device)
    model = scene.newton_model
    model.gravity.zero_()
    solver = SolverDrake(model)
    fresh = SolverDrake(model)
    state = model.state()
    actual, expected = model.state(), model.state()
    mask = _world_mask(device, 2, [0])
    solver.step(state, actual, None, None, DT)
    with wp.ScopedCapture(device=device) as capture:
        solver.reset(state, mask, flags=newton.StateFlags.NONE)
        solver.step(state, actual, None, None, DT)
    for replay, velocity in (
        (False, [3, -2, 1, 0.4, -0.3, 0.2]),
        (True, [-1, 2, -3, -0.2, 0.3, -0.4]),
    ):
        velocity = np.asarray(velocity, dtype=np.float32)
        qd = state.joint_qd.numpy()
        qd[:6] = velocity
        state.joint_qd.assign(qd)
        if replay:
            wp.capture_launch(capture.graph)
        else:
            solver.reset(state, mask, flags=newton.StateFlags.NONE)
            solver.step(state, actual, None, None, DT)
        fresh.reset(state, flags=newton.StateFlags.NONE)
        fresh.step(state, expected, None, None, DT)
        np.testing.assert_allclose(
            actual.joint_qd.numpy(),
            expected.joint_qd.numpy(),
            rtol=1e-5,
            atol=1e-6,
        )
        np.testing.assert_array_equal(state.joint_qd.numpy()[:6], velocity)
        test.assertLessEqual(
            int(solver.last_solve_result.newton_iterations_env.numpy()[0]), 4
        )


devices = get_test_devices()

add_function_test(
    TestDrakeSolverReset,
    "test_warm_start_is_the_previous_step_solution",
    test_warm_start_is_the_previous_step_solution,
    devices=devices,
)
add_function_test(
    TestDrakeSolverReset,
    "test_fresh_solver_warm_starts_from_the_model_defaults",
    test_fresh_solver_warm_starts_from_the_model_defaults,
    devices=devices,
)
add_function_test(
    TestDrakeSolverReset,
    "test_reset_runtime_state_reseeds_every_world",
    test_reset_runtime_state_reseeds_every_world,
    devices=devices,
)
add_function_test(
    TestDrakeSolverReset,
    "test_reset_restores_the_model_defaults",
    test_reset_restores_the_model_defaults,
    devices=devices,
)
add_function_test(
    TestDrakeSolverReset,
    "test_reset_only_touches_the_selected_worlds",
    test_reset_only_touches_the_selected_worlds,
    devices=devices,
)
add_function_test(
    TestDrakeSolverReset,
    "test_state_flags_select_the_joint_quantity_but_never_the_warm_start",
    test_state_flags_select_the_joint_quantity_but_never_the_warm_start,
    devices=devices,
)
add_function_test(
    TestDrakeSolverReset,
    "test_reset_requires_a_state_and_a_canonical_mask",
    test_reset_requires_a_state_and_a_canonical_mask,
    devices=devices,
)
add_function_test(
    TestDrakeSolverReset,
    "test_nan_warm_start_survives_a_state_rewrite",
    test_nan_warm_start_survives_a_state_rewrite,
    devices=devices,
    # The test provokes a SolverDrake warning (a fallback, an iteration cap or
    # a dropped contact), so the output check is disabled.
    check_output=False,
)
add_function_test(
    TestDrakeSolverReset,
    "test_reset_recovers_a_nan_world",
    test_reset_recovers_a_nan_world,
    devices=devices,
    # The test provokes a SolverDrake warning (a fallback, an iteration cap or
    # a dropped contact), so the output check is disabled.
    check_output=False,
)
add_function_test(
    TestDrakeSolverReset,
    "test_reset_recovers_only_the_masked_world",
    test_reset_recovers_only_the_masked_world,
    devices=devices,
    # The test provokes a SolverDrake warning (a fallback, an iteration cap or
    # a dropped contact), so the output check is disabled.
    check_output=False,
)
add_function_test(
    TestDrakeSolverReset,
    "test_reset_is_a_valid_start_for_a_settling_stack",
    test_reset_is_a_valid_start_for_a_settling_stack,
    devices=devices,
)

add_function_test(
    TestDrakeSolverReset,
    "test_finite_state_rewrite_matches_fresh_solver_after_reset",
    test_finite_state_rewrite_matches_fresh_solver_after_reset,
    devices=devices,
)

if __name__ == "__main__":
    unittest.main(verbosity=2)
