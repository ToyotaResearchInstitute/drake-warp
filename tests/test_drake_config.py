"""Test each `DrakeParams` field through the public `SolverDrake.step` path.

Each test changes one field and observes its effect (or, where the field is
consumed there, the patch stage's) on a spinning cube sliding on four corner
contacts: friction fallback, Newton tolerance, Jacobi shift, Cholesky tile
width and contact budget. The line-search fields use a box falling onto the
ground, whose first Newton direction gives the search an interior root to
find. The `__post_init__` range checks are covered field by field.
`max_rigid_contacts` resolution (default, model capacity, explicit) is covered
by `test_contact_budget.py`; only the dropping behaviour is checked here.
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


class TestDrakeConfig(unittest.TestCase):
    """Test each `DrakeParams` field."""

    def test_step_rejects_invalid_dt_before_accessing_state(self):
        """Invalid step sizes cannot launch work or mutate solver history."""
        solver = SolverDrake.__new__(SolverDrake)
        for dt in (
            0.0,
            -0.01,
            float("nan"),
            float("inf"),
            float("-inf"),
            1e-100,
            1e100,
            10**1000,
            True,
            "0.01",
            None,
        ):
            with self.subTest(dt=dt):
                with self.assertRaisesRegex(ValueError, "dt must be"):
                    solver.step(None, None, None, None, dt)

    def test_scalar_settings_must_survive_float32_conversion(self):
        fields = (
            "contact_stiffness",
            "contact_dissipation",
            "contact_stiction_tolerance",
            "contact_sigma",
            "contact_friction_fallback",
            "contact_mu_dynamic_ratio",
            "beta",
            "hessian_jacobi_shift",
            "newton_tolerance",
            "line_search_tolerance",
            "line_search_alpha_max",
        )
        for name in fields:
            for value in (1e-100, 1e100, 10**1000):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        DrakeParams(**{name: value})
        # This policy rejects loss of range, not ordinary precision rounding.
        self.assertEqual(DrakeParams(beta=0.1).beta, 0.1)
        self.assertEqual(
            DrakeParams(contact_dissipation=0).contact_dissipation, 0
        )

    def test_config_options_are_keyword_only(self):
        """Require keyword arguments for the configuration."""
        with self.assertRaises(TypeError):
            SolverDrake.Config(1.0e5)
        self.assertEqual(
            SolverDrake.Config(contact_stiffness=123.0).contact_stiffness, 123.0
        )

    def test_post_init_rejects_out_of_range_values(self):
        """Raise `ValueError` for any value outside its range."""
        cases = (
            ("contact_stiffness", 0.0),
            ("contact_stiffness", -1.0),
            ("contact_stiction_tolerance", 0.0),
            ("contact_sigma", 0.0),
            ("newton_tolerance", 0.0),
            ("line_search_tolerance", 0.0),
            ("line_search_alpha_max", 0.0),
            ("contact_mu_dynamic_ratio", 0.0),
            ("contact_mu_dynamic_ratio", 1.5),
            ("contact_dissipation", -1.0),
            ("contact_friction_fallback", -0.1),
            ("beta", -0.1),
            ("hessian_jacobi_shift", -1.0e-6),
            ("newton_max_iterations", 0),
            ("line_search_max_iterations", 0),
            ("cholesky_block_size", 0),
            ("cholesky_block_size", -8),
        )
        for name, value in cases:
            with self.subTest(field=name, value=value):
                with self.assertRaises(ValueError) as caught:
                    DrakeParams(**{name: value})
                self.assertIn(name, str(caught.exception))

    def test_post_init_rejects_nonfinite_and_invalid_types(self):
        """Reject nonfinite, fractional, boolean and singular values.

        Covers nonfinite scalars, fractional counts, booleans and singular
        regularization.
        """
        float_fields = (
            "contact_stiffness",
            "contact_dissipation",
            "contact_stiction_tolerance",
            "contact_sigma",
            "contact_mu_dynamic_ratio",
            "contact_friction_fallback",
            "beta",
            "hessian_jacobi_shift",
            "newton_tolerance",
            "line_search_alpha_max",
            "line_search_tolerance",
        )
        integer_fields = (
            "newton_max_iterations",
            "line_search_max_iterations",
            "max_rigid_contacts",
            "cholesky_block_size",
        )
        for name in float_fields:
            for value in (
                float("inf"),
                float("-inf"),
                float("nan"),
                True,
                "1",
                None,
            ):
                with self.subTest(field=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        SolverDrake.Config(**{name: value})
        for name in integer_fields:
            for value in (1.5, 1.0, True, float("inf"), float("nan"), "1"):
                with self.subTest(field=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        SolverDrake.Config(**{name: value})
        for name, value in (("beta", 0.0), ("cholesky_block_size", 65)):
            with self.subTest(field=name, value=value):
                with self.assertRaisesRegex(ValueError, name):
                    SolverDrake.Config(**{name: value})

    def test_post_init_accepts_boundary_values(self):
        """Accept the closed ends of each range.

        Zero where non-negative, and one for the friction ratio.
        """
        config = DrakeParams(
            contact_mu_dynamic_ratio=1.0,
            contact_dissipation=0.0,
            contact_friction_fallback=0.0,
            beta=1.0e-6,
            hessian_jacobi_shift=0.0,
            cholesky_block_size=None,
            max_rigid_contacts=None,
        )
        self.assertEqual(config.contact_mu_dynamic_ratio, 1.0)
        self.assertEqual(config.hessian_jacobi_shift, 0.0)


MAX_CONTACT = 8
DT = 0.005

CUBE_HALF = 0.02
CUBE_Z = 0.019  # 1 mm penetration of the bottom face.
CUBE_XY = (0.35, 0.0)


def _config(**overrides):
    return replace(DrakeParams(), max_rigid_contacts=MAX_CONTACT, **overrides)


def _cube_scene(device, *, num_worlds=1):
    """Build a free cube per world, 1 mm deep, sliding and spinning."""
    loaded = fixtures.free_cube(
        device=device,
        rigid_contact_max=MAX_CONTACT * num_worlds,
        num_worlds=num_worlds,
    )
    state = loaded.newton_state
    joint_q = state.joint_q.numpy()
    joint_qd = state.joint_qd.numpy()
    for env in range(num_worlds):
        joint_q[env * 7 : env * 7 + 7] = [*CUBE_XY, CUBE_Z, 0.0, 0.0, 0.0, 1.0]
        joint_qd[env * 6 : env * 6 + 6] = [0.4, -0.2, 0.1, 3.0, -2.0, -0.2]
    state.joint_q.assign(joint_q)
    state.joint_qd.assign(joint_qd)
    return loaded


def _corner_entries(model, num_worlds, *, ground_shape=None):
    """Build 4 bottom-face corner contacts per world.

    Shape0 is `ground_shape`, by default the ground plane.
    """
    ground, cube_shapes = fixtures.find_shapes(model)
    if ground_shape is None:
        ground_shape = ground
    entries = []
    for env in range(num_worlds):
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
    return entries


def _run(device, config, *, steps=1, num_worlds=1):
    """Step the sliding cube on its corners; return `(solver, state)`."""
    loaded = _cube_scene(device, num_worlds=num_worlds)
    model = loaded.newton_model
    solver = SolverDrake(model, config=config)
    contacts = fixtures.make_contacts(
        device, MAX_CONTACT * num_worlds, _corner_entries(model, num_worlds)
    )
    state_in, state_out = loaded.newton_state, model.state()
    for _ in range(steps):
        solver.step(state_in, state_out, loaded.newton_control, contacts, DT)
        state_in, state_out = state_out, state_in
    return solver, state_in


def _counts(solver):
    """Return per-world Newton trips, line-search trips and convergence.

    The result is `(newton_iterations, line_search_iterations, converged)` of
    the last solve.
    """
    result = solver.last_solve_result
    return (
        result.newton_iterations_env.numpy().copy(),
        result.line_search_iterations_env.numpy().copy(),
        result.converged_env.numpy().copy(),
    )


BOX_HALF = 0.1
BOX_GAP = 0.01  # Bottom face above the ground at the start of the step.
BOX_VZ = -3.0


def _falling_box_scene(device, *, num_worlds):
    """Build a falling 8 kg box per world, `BOX_GAP` above the ground.

    It falls at `BOX_VZ`.
    """
    world = newton.ModelBuilder()
    body = world.add_body(
        xform=wp.transform(
            wp.vec3(0.0, 0.0, BOX_HALF + BOX_GAP), wp.quat_identity()
        )
    )
    world.add_shape_box(
        body,
        hx=BOX_HALF,
        hy=BOX_HALF,
        hz=BOX_HALF,
        cfg=newton.ModelBuilder.ShapeConfig(density=1000.0, mu=0.5),
    )
    scene = newton.ModelBuilder()
    scene.replicate(world, num_worlds, spacing=(1.0, 1.0, 0.0))
    scene.add_ground_plane()
    model = scene.finalize(device=device)
    state = model.state()
    joint_qd = state.joint_qd.numpy()
    joint_qd[2::6] = BOX_VZ
    state.joint_qd.assign(joint_qd)
    return model, state, model.control()


def _box_corner_entries(model, state, num_worlds):
    """Build 4 ground contacts per world on the box's bottom corners.

    The corners are `BOX_GAP` above the ground.
    """
    ground, box_shapes = fixtures.find_shapes(model)
    body_q = state.body_q.numpy()
    entries = []
    for env in range(num_worlds):
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                local = (sx * BOX_HALF, sy * BOX_HALF, -BOX_HALF)
                world = (
                    body_q[env, 0] + local[0],
                    body_q[env, 1] + local[1],
                    0.0,
                )
                entries.append(
                    (ground, box_shapes[env], world, local, (0.0, 0.0, 1.0))
                )
    return entries


def _run_drop(device, config, *, num_worlds=2):
    """Step the falling box once onto its corners; return `(solver, state)`.

    The free-motion warm start ends the step 5 mm deep, so the contact is
    active at the start of the Newton direction and switches off part-way
    along it: the cost has a kink there and an interior minimum below it,
    which the cubic Hermite guess misses and the root find must locate.
    """
    model, state_in, control = _falling_box_scene(device, num_worlds=num_worlds)
    solver = SolverDrake(model, config=config)
    entries = _box_corner_entries(model, state_in, num_worlds)
    contacts = fixtures.make_contacts(device, MAX_CONTACT * num_worlds, entries)
    state_out = model.state()
    solver.step(state_in, state_out, control, contacts, DT)
    return solver, state_out


def _first_line_search(device, **overrides):
    """Return per-world `(trips, status, alpha)` of the first line search.

    Capping Newton at one iteration leaves that iteration's search in the
    result. `status` is the solve's terminal status, so a clean search the cap
    stops reads -4, while a saturated one keeps -5. The cap prints a warning,
    so the callers run with output checking off.
    """
    solver, _ = _run_drop(device, _config(newton_max_iterations=1, **overrides))
    result = solver.last_solve_result
    return (
        result.line_search_iterations_env.numpy().copy(),
        result.ls_status.numpy().copy(),
        result.alpha.numpy().copy(),
    )


# --- contact_friction_fallback ------------------------------------------------


def test_contact_friction_fallback_is_the_smallest_positive_mu_or_the_config(
    test, device
):
    """The fallback is the model's smallest positive friction.

    It is the model's smallest positive `shape_material_mu`, and the config
    value only when there is none.
    """
    loaded = fixtures.free_cube(device=device, rigid_contact_max=MAX_CONTACT)
    model = loaded.newton_model
    mu = model.shape_material_mu.numpy()
    assert np.any(mu > 0.0)

    solver = SolverDrake(model, config=_config(contact_friction_fallback=0.3))
    np.testing.assert_allclose(
        solver.contact.resolved_friction, np.min(mu[mu > 0.0]), rtol=1e-6
    )

    model.shape_material_mu.zero_()
    solver = SolverDrake(model, config=_config(contact_friction_fallback=0.3))
    test.assertEqual(solver.contact.resolved_friction, 0.3)


def test_contact_friction_fallback_reaches_a_contact_without_a_shape(
    test, device
):
    """A contact with no shape on one side combines the fallback friction.

    The fallback is combined with the cube's own friction.

    The fallback is resolved at construction, so the model is made material-free
    first; the cube's friction is then written back in place, which the kernels
    read live, and a contact with `shape0 = -1` pairs it with the fallback under
    the harmonic-mean rule.
    """
    loaded = _cube_scene(device)
    model = loaded.newton_model
    model.shape_material_mu.zero_()
    solver = SolverDrake(model, config=_config(contact_friction_fallback=0.3))
    test.assertEqual(solver.contact.resolved_friction, 0.3)

    _, cube_shapes = fixtures.find_shapes(model)
    mu = model.shape_material_mu.numpy()
    mu[cube_shapes[0]] = 0.5
    model.shape_material_mu.assign(mu)

    contacts = fixtures.make_contacts(
        device, MAX_CONTACT, _corner_entries(model, 1, ground_shape=-1)
    )
    solver.dynamics.compute(loaded.newton_state, loaded.newton_control, DT)
    solver.body_pair_constraints.build(
        BodyPairBuildContext(contacts=contacts, dt=DT)
    )
    data = solver.contact.data
    test.assertEqual(int(data.env_pair_total.numpy()[0]), 4)
    np.testing.assert_allclose(
        data.pair_mu.numpy()[0, :4], 2.0 * 0.3 * 0.5 / (0.3 + 0.5), rtol=1e-6
    )


# --- newton_tolerance -----------------------------------------------------------


def test_newton_tolerance_scales_the_stopping_test_and_the_work(test, device):
    """`newton_tolerance` scales the stop test and the Newton work.

    Each world's threshold scales with it, and a tighter tolerance takes more
    Newton iterations.
    """
    loose, _ = _run(device, _config(newton_tolerance=1.0e-2), num_worlds=2)
    # 1e-6 is about the tightest tolerance this f32 scene converges to; below
    # it the solve stagnates at the step floor.
    tight, _ = _run(device, _config(newton_tolerance=1.0e-6), num_worlds=2)

    # The threshold is `tol * (‖D A 𝟙‖ + momentum scale)`, and the free-motion
    # momentum `r`, the same in both runs, dominates the scale of this scene.
    ratio = (
        tight.convex_solve.scaled_tolerance.numpy()
        / loose.convex_solve.scaled_tolerance.numpy()
    )
    np.testing.assert_allclose(ratio, 1.0e-4, rtol=1e-4)

    it_loose, _, conv_loose = _counts(loose)
    it_tight, _, conv_tight = _counts(tight)
    assert np.all(conv_loose == 1) and np.all(conv_tight == 1)
    assert np.all(it_tight >= it_loose)
    assert np.any(it_tight > it_loose)


# --- line_search_max_iterations / line_search_tolerance -------------------------


def test_line_search_max_iterations_caps_the_trips_per_newton_step(
    test, device
):
    """`line_search_max_iterations=1` stops the root find after one trip.

    Without the cap the search converges.

    On the falling box the first Newton direction overshoots the contact into
    separation, so the cost along it has an interior minimum that takes the
    uncapped search several trips to find.
    """
    trips_free, status_free, alpha_free = _first_line_search(device)
    trips_capped, status_capped, alpha_capped = _first_line_search(
        device, line_search_max_iterations=1
    )

    # Uncapped: a converged root (status 0) after more than one trip.
    assert np.all(status_free == 0)
    assert np.all(trips_free >= 3)
    # Capped: exactly one trip, reported as saturated, returning the bracket's
    # descending end rather than the root.
    assert np.all(status_capped == -5)
    assert np.all(trips_capped == 1)
    assert np.all(alpha_capped < alpha_free)

    # The inexact step costs Newton iterations, not the solution.
    free, state_free = _run_drop(device, _config())
    capped, state_capped = _run_drop(
        device, _config(line_search_max_iterations=1)
    )
    it_free, _, conv_free = _counts(free)
    it_capped, ls_capped, conv_capped = _counts(capped)
    assert np.all(conv_free == 1) and np.all(conv_capped == 1)
    assert np.all(ls_capped <= it_capped)
    assert np.all(it_capped > it_free)
    np.testing.assert_allclose(
        state_capped.joint_qd.numpy(),
        state_free.joint_qd.numpy(),
        rtol=1e-4,
        atol=1e-5,
    )


def test_line_search_tolerance_changes_the_trip_count(test, device):
    """A tighter `line_search_tolerance` takes more trips.

    The tolerance is tightened from 1e-1 to 1e-7.

    On the falling box the first Newton direction has an interior root, so the
    trip count is set by how far the Newton-with-bisection iteration has to
    narrow the bracket. The lower end is the tightest tolerance the f32 step
    can resolve; below it the search saturates.
    """
    trips_loose, status_loose, _ = _first_line_search(
        device, line_search_tolerance=1.0e-1
    )
    trips_tight, status_tight, _ = _first_line_search(
        device, line_search_tolerance=1.0e-7
    )

    # Neither search saturates (-5). The loose one does not finish the solve in
    # its single Newton iteration, which the cap reports as -4.
    assert np.all(status_loose != -5) and np.all(status_tight != -5)
    assert np.all(trips_loose >= 1)
    assert np.all(trips_tight > trips_loose)
    assert np.all(trips_tight < DrakeParams().line_search_max_iterations)


# --- hessian_jacobi_shift ---------------------------------------------------------


def test_hessian_jacobi_shift_changes_the_newton_direction(test, device):
    """Take a different first Newton step under a larger `hessian_jacobi_shift`.

    Capped at one iteration, the two runs differ only in the direction the
    shifted factorization produced. The cap prints a warning, so output
    checking is off for this test.
    """
    _, one_small = _run(
        device, _config(newton_max_iterations=1, hessian_jacobi_shift=1.0e-6)
    )
    _, one_large = _run(
        device, _config(newton_max_iterations=1, hessian_jacobi_shift=0.5)
    )
    assert not np.allclose(
        one_small.joint_qd.numpy(),
        one_large.joint_qd.numpy(),
        rtol=1e-4,
        atol=1e-6,
    )


def _assert_shift_reaches_the_same_minimizer(test, device, shift, **overrides):
    """Assert a `shift` reaches the unshifted velocity, no faster.

    It must take at least as many Newton iterations as the unshifted solve.
    """
    small, full_small = _run(device, _config(hessian_jacobi_shift=1.0e-6))
    large, full_large = _run(
        device, _config(hessian_jacobi_shift=shift, **overrides)
    )
    it_small, _, conv_small = _counts(small)
    it_large, _, conv_large = _counts(large)
    assert np.all(conv_small == 1) and np.all(conv_large == 1)
    assert np.all(it_large >= it_small)
    np.testing.assert_allclose(
        full_large.joint_qd.numpy(),
        full_small.joint_qd.numpy(),
        rtol=1e-2,
        atol=1e-4,
    )


def test_hessian_jacobi_shift_small_shift_reaches_the_same_minimizer(
    test, device
):
    """`hessian_jacobi_shift=1e-3` reaches the same minimizer.

    It takes more Newton iterations than the default shift.
    """
    _assert_shift_reaches_the_same_minimizer(test, device, 1.0e-3)


def test_hessian_jacobi_shift_large_shift_reaches_the_same_minimizer(
    test, device
):
    """`hessian_jacobi_shift=0.1` reaches the same minimizer, slowly.

    It takes hundreds of Newton iterations.

    The heavily damped direction moves the soft modes of the Jacobi-scaled
    Hessian by a small fraction of the Newton step, so the step size and the
    float32 cost difference both look converged while ‖D ∇ℓ‖ is still far
    from its threshold. The stop test
    (`solve/assembly.py::update_active_conditional`) must therefore keep
    iterating until the gradient or the predicted decrease is within tolerance;
    the default 100-iteration cap is raised so it can.
    """
    _assert_shift_reaches_the_same_minimizer(
        test, device, 0.1, newton_max_iterations=5000
    )


# --- cholesky_block_size ------------------------------------------------------


def test_cholesky_block_size_routes_to_the_same_solution(
    test, device, block_size
):
    """An explicit `cholesky_block_size` gives the default's velocities.

    This holds whichever assembly path the block size routes to.
    """
    _, reference = _run(device, _config(), steps=3, num_worlds=2)
    solver, routed = _run(
        device, _config(cholesky_block_size=block_size), steps=3, num_worlds=2
    )
    test.assertEqual(solver.convex_solve.block_solver.block_size, block_size)
    np.testing.assert_allclose(
        routed.joint_qd.numpy(),
        reference.joint_qd.numpy(),
        rtol=1e-4,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        routed.joint_q.numpy(), reference.joint_q.numpy(), rtol=1e-5, atol=1e-6
    )


# --- max_rigid_contacts -------------------------------------------------------


def test_max_rigid_contacts_larger_budget_keeps_the_contacts_a_smaller_one_drops(
    test, device
):
    """A contact budget of 4 keeps all four corners; a budget of 2 keeps two.

    The normal response follows the kept contacts.

    The dropped contacts are reported with a warning, so output checking is
    off for this test.
    """
    small, state_small = _run(
        device, replace(DrakeParams(), max_rigid_contacts=2)
    )
    large, state_large = _run(
        device, replace(DrakeParams(), max_rigid_contacts=4)
    )
    test.assertEqual(int(small.contact.data.env_pair_total.numpy()[0]), 2)
    test.assertEqual(int(large.contact.data.env_pair_total.numpy()[0]), 4)

    # Each 1 mm-deep corner pushes up; twice the contacts, a larger upward velocity.
    vz_small = float(state_small.joint_qd.numpy()[2])
    vz_large = float(state_large.joint_qd.numpy()[2])
    assert vz_large > vz_small > 0.0


devices = get_test_devices()

for _name, _fn in (
    (
        "test_contact_friction_fallback_is_the_smallest_positive_mu_or_the_config",
        test_contact_friction_fallback_is_the_smallest_positive_mu_or_the_config,
    ),
    (
        "test_contact_friction_fallback_reaches_a_contact_without_a_shape",
        test_contact_friction_fallback_reaches_a_contact_without_a_shape,
    ),
    (
        "test_newton_tolerance_scales_the_stopping_test_and_the_work",
        test_newton_tolerance_scales_the_stopping_test_and_the_work,
    ),
    (
        "test_hessian_jacobi_shift_small_shift_reaches_the_same_minimizer",
        test_hessian_jacobi_shift_small_shift_reaches_the_same_minimizer,
    ),
    (
        "test_hessian_jacobi_shift_large_shift_reaches_the_same_minimizer",
        test_hessian_jacobi_shift_large_shift_reaches_the_same_minimizer,
    ),
):
    add_function_test(TestDrakeConfig, _name, _fn, devices=devices)

# These provoke a solver warning on purpose (a Newton iteration cap, a dropped
# contact), which the output check would otherwise report as a failure.
for _name, _fn in (
    (
        "test_line_search_max_iterations_caps_the_trips_per_newton_step",
        test_line_search_max_iterations_caps_the_trips_per_newton_step,
    ),
    (
        "test_line_search_tolerance_changes_the_trip_count",
        test_line_search_tolerance_changes_the_trip_count,
    ),
    (
        "test_hessian_jacobi_shift_changes_the_newton_direction",
        test_hessian_jacobi_shift_changes_the_newton_direction,
    ),
    (
        "test_max_rigid_contacts_larger_budget_keeps_the_contacts_a_smaller_one_drops",
        test_max_rigid_contacts_larger_budget_keeps_the_contacts_a_smaller_one_drops,
    ),
):
    add_function_test(
        TestDrakeConfig, _name, _fn, devices=devices, check_output=False
    )

for _block_size in (2, 4, 8, 16):
    add_function_test(
        TestDrakeConfig,
        f"test_cholesky_block_size_routes_to_the_same_solution_{_block_size}",
        test_cholesky_block_size_routes_to_the_same_solution,
        devices=devices,
        block_size=_block_size,
    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
