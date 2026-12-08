"""Prescribed motion of bodies flagged `BodyFlags.KINEMATIC`.

Kinematic joints retain the input position and velocity. Their applied forces
and constraint impulses vanish from the solve. Each tree must be entirely
dynamic or entirely kinematic so the mass matrix separates the two.

After a body flag changes, `notify_model_changed(BODY_PROPERTIES)` updates
the derived DOF masks, Jacobian layout, patch roles and prescribed roots.
A captured step uses these updates on its next replay.
"""

from __future__ import annotations

import unittest

import newton
import numpy as np
import warp as wp
from newton import BodyFlags, ModelFlags

import fixtures
from drake_warp import SolverDrake
from drake_warp.intake.maps import (
    Layout,
    body_dof_maps,
    kinematic_body_flags,
    kinematic_dof_flags,
)
from drake_warp.intake.mimic import mimic_coupler_rows
from drake_warp.intake.support import (
    _check_supported_kinematic_bodies,
    check_supported_topology,
)
from drake_warp.params import DrakeParams
from unittest_utils import add_function_test, get_test_devices


class TestDrakeKinematicBodies(unittest.TestCase):
    """See the module docstring."""


PARAMS = DrakeParams(max_rigid_contacts=64)
DT = 1.0 / 240.0

SLAB_TOP = 0.22  # slab centre 0.20 + half-thickness 0.02
BOX_HALF = 0.03


def _roll(scene, solver, steps, *, dt=DT, body_f=None):
    """Step `solver` through Newton's collision pipeline.

    Returns the `joint_q` history.
    """
    model = scene.newton_model
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    pipeline = scene.collision_pipeline()
    contacts = pipeline.contacts()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

    history = []
    for _ in range(steps):
        state_0.clear_forces()
        if body_f is not None:
            state_0.body_f.assign(body_f)
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, dt)
        state_0, state_1 = state_1, state_0
        history.append(state_0.joint_q.numpy().copy())
    return history


def _z(q, body):
    """Return the z coordinate of a FREE joint's body.

    Each body owns 7 consecutive coordinates.
    """
    return q[7 * body + 2]


# ---------------------------------------------------------------------------
# What the flag buys
# ---------------------------------------------------------------------------


def test_a_kinematic_platform_holds_its_load(test, device):
    """A box lands on a kinematic slab rather than falling with it to the floor.

    The same scene is built with and without the flag; without it the slab is a
    free body and both bodies fall.
    """
    scene = fixtures.kinematic_platform(device=device)
    held = _roll(scene, SolverDrake(scene.newton_model, config=PARAMS), 200)[-1]
    np.testing.assert_allclose(_z(held, 0), 0.2, rtol=1e-06, atol=1e-09)
    np.testing.assert_allclose(
        _z(held, 1), SLAB_TOP + BOX_HALF, rtol=1e-06, atol=0.002
    )

    loose = fixtures.kinematic_platform(kinematic=False, device=device)
    fallen = _roll(loose, SolverDrake(loose.newton_model, config=PARAMS), 200)[
        -1
    ]
    assert _z(fallen, 0) < 0.05  # slab on the floor
    assert _z(fallen, 1) < 0.10  # box on the slab, on the floor


def test_gravity_does_not_move_a_kinematic_body(test, device):
    """A kinematic body's pose stays bitwise constant under gravity."""
    scene = fixtures.kinematic_platform(box_height=1.0, device=device)
    history = _roll(scene, SolverDrake(scene.newton_model, config=PARAMS), 60)
    start = history[0][:7]
    for q in history:
        np.testing.assert_array_equal(q[:7], start)


def test_a_kinematic_body_ignores_the_load_it_carries(test, device):
    """A kinematic slab's velocity stays exactly zero through a box impact.

    A large-mass approximation of the slab would show recoil at the impact.
    """
    scene = fixtures.kinematic_platform(box_height=0.55, device=device)
    model = scene.newton_model
    solver = SolverDrake(model, config=PARAMS)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    pipeline = scene.collision_pipeline()
    contacts = pipeline.contacts()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

    impact_speed = 0.0
    for _ in range(200):
        state_0.clear_forces()
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT)
        state_0, state_1 = state_1, state_0
        qd = state_0.joint_qd.numpy()
        impact_speed = max(impact_speed, abs(float(qd[8])))
        np.testing.assert_array_equal(qd[:6], np.zeros(6, dtype=qd.dtype))

    assert impact_speed > 2.0, "the box never actually hit the slab"


def test_a_kinematic_body_ignores_an_applied_force(test, device):
    """A force applied through `state.body_f` does not move a kinematic body."""
    scene = fixtures.kinematic_platform(box_height=1.0, device=device)
    model = scene.newton_model
    push = np.zeros((model.body_count, 6), dtype=np.float32)
    push[0, :3] = (500.0, -300.0, 900.0)
    body_f = wp.array(push, dtype=wp.spatial_vector, device=device)

    history = _roll(scene, SolverDrake(model, config=PARAMS), 60, body_f=body_f)
    np.testing.assert_array_equal(history[-1][:7], history[0][:7])


def test_a_prescribed_velocity_is_kept_exactly(test, device):
    """A prescribed velocity is returned unchanged from every step.

    The slab is given a sideways velocity under a resting box and drags it by
    friction, so the constraint solve is engaged throughout. The caller never
    advances the slab's pose, so the slab stays in place while the box slides
    across it.
    """
    scene = fixtures.kinematic_platform(
        box_height=SLAB_TOP + BOX_HALF, device=device
    )
    model = scene.newton_model
    solver = SolverDrake(model, config=PARAMS)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    pipeline = scene.collision_pipeline()
    contacts = pipeline.contacts()

    drive = state_0.joint_qd.numpy()
    drive[0] = 0.25  # slab COM velocity, x [m/s]
    state_0.joint_qd.assign(drive)
    drive_q = state_0.joint_q.numpy()[:7].copy()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

    steps = 240
    for _ in range(steps):
        state_0.clear_forces()
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT)
        state_0, state_1 = state_1, state_0
        np.testing.assert_allclose(
            float(state_0.joint_qd.numpy()[0]), 0.25, rtol=1e-06, atol=0.0
        )

    q = state_0.joint_q.numpy()
    np.testing.assert_array_equal(q[:7], drive_q)
    assert q[7] > 0.5 * 0.25 * steps * DT, (
        "the box was not dragged along by the slab"
    )


def test_a_kinematic_body_on_a_scalar_joint_still_carries_its_load(
    test, device
):
    """A kinematic body on a prismatic joint carries a box by friction.

    A body on a scalar joint has spatial velocity `J v`, which reads as zero
    through the cleared constraint Jacobian block, so `body_dof_maps` keeps a
    second, uncleared view of the layout for the velocity read.
    """
    speed = 0.25
    scene = fixtures.kinematic_slider(speed=speed, device=device)
    model = scene.newton_model
    solver = SolverDrake(model, config=PARAMS)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    pipeline = scene.collision_pipeline()
    contacts = pipeline.contacts()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

    steps = 240
    for _ in range(steps):
        state_0.clear_forces()
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT)
        state_0, state_1 = state_1, state_0
        np.testing.assert_allclose(
            float(state_0.joint_qd.numpy()[0]), speed, rtol=1e-06, atol=0.0
        )

    q = state_0.joint_q.numpy()
    travel = speed * steps * DT
    # The stage's pose is the caller's to advance and this caller does not.
    np.testing.assert_array_equal(q[0], 0.0)
    # The box starts at rest and is accelerated by friction alone, so it lags;
    # what matters is that it is carried at all and ends up moving with the stage.
    assert q[1] > 0.5 * travel, "the box was not carried by the stage"
    np.testing.assert_allclose(
        float(state_0.joint_qd.numpy()[1]), speed, rtol=1e-06, atol=0.01
    )


def test_the_prescribed_velocity_is_reseeded_before_every_solve(test, device):
    """A prescribed dof does not inherit the `v_flat` warm start.

    The kinematic dof's warm start is set to NaN; without the reseed the first
    Newton iterate would linearize the contact about that value and the NaN
    would reach the whole world through the line search reduction.
    """
    speed = 0.25
    scene = fixtures.kinematic_slider(speed=speed, device=device)
    model = scene.newton_model
    solver = SolverDrake(model, config=PARAMS)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    pipeline = scene.collision_pipeline()
    contacts = pipeline.contacts()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

    for step in range(20):
        state_0.clear_forces()
        if step == 10:
            v = solver.convex_solve.v_flat.numpy()
            v[0] = np.nan
            solver.convex_solve.v_flat.assign(v)
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT)
        state_0, state_1 = state_1, state_0
        qd = state_0.joint_qd.numpy()
        assert np.isfinite(qd).all(), f"step {step}"
        np.testing.assert_allclose(
            float(qd[0]), speed, rtol=1e-06, atol=0.0, err_msg=f"step {step}"
        )


# ---------------------------------------------------------------------------
# How it is represented
# ---------------------------------------------------------------------------


def test_a_kinematic_body_takes_no_impulse_but_keeps_its_velocity(test, device):
    """How a kinematic body appears in the dof maps and pair table.

    `body_dof_maps` clears both `body_cols` and `body_src_row_start`, keeping
    the `body_src_row_start < 0 <=> body_cols == 0` invariant the packed-`J`
    readers rely on. The body stays body A of its patches by index rather than
    collapsing to the anchored -1 of a welded body, so `v_AcBc_W` sees it move.
    """
    scene = fixtures.kinematic_platform(device=device)
    model = scene.newton_model
    solver = SolverDrake(model, config=PARAMS)
    patches = solver.contact
    maps = body_dof_maps(model, patches.free_motion, Layout.of(model))

    assert maps.body_cols.numpy()[0] == 0
    assert maps.body_src_row_start.numpy()[0] == -1
    assert maps.body_cols.numpy()[1] == 6  # the dynamic box keeps its block

    # Every body pair that owns a DOF has an id, but only pairs with a dynamic
    # body are live. The slab-ground pair is inert while the slab is kinematic
    # since neither body can take an impulse.
    a_local = patches.pair_body_a_local.numpy()
    b_local = patches.pair_body_b_local.numpy()
    table = patches.body_pair_to_pair_id.numpy()
    live = {int(pid) for pid in table if pid >= 0}
    roles = {(int(a_local[pid]), int(b_local[pid])) for pid in live}
    assert roles == {(0, 1), (-1, 1)}, (
        "expected the slab (0) as A of the slab-box patch and the ground as A of "
        "the ground-box one, with the box (1) as B of both"
    )
    assert patches.num_pairs == 3 and len(live) == 2, (
        "the slab-ground pair should exist but be inert"
    )


def test_the_dof_mask_covers_exactly_the_kinematic_joint(test, device):
    """The body and dof masks cover exactly the kinematic body's joint."""
    scene = fixtures.kinematic_platform(device=device)
    model = scene.newton_model
    np.testing.assert_array_equal(kinematic_body_flags(model), [True, False])
    np.testing.assert_array_equal(kinematic_dof_flags(model), [1] * 6 + [0] * 6)


def test_a_model_without_kinematic_bodies_is_untouched(test, device):
    """Without the flag, masks are empty and Jacobian blocks kept."""
    scene = fixtures.two_cubes(device=device)
    model = scene.newton_model
    assert not kinematic_body_flags(model).any()
    assert not kinematic_dof_flags(model).any()
    _check_supported_kinematic_bodies(model)  # does not raise

    solver = SolverDrake(model, config=PARAMS)
    maps = body_dof_maps(model, solver.free_motion, Layout.of(model))
    assert (maps.body_cols.numpy() > 0).all()


def test_every_world_gets_its_own_kinematic_platform(test, device):
    """Each replicated world's slab holds its own box without moving."""
    scene = fixtures.kinematic_platform(num_worlds=3, device=device)
    q = _roll(scene, SolverDrake(scene.newton_model, config=PARAMS), 200)[-1]
    for world in range(3):
        np.testing.assert_allclose(
            _z(q, 2 * world),
            0.2,
            rtol=1e-06,
            atol=1e-09,
            err_msg=f"world {world}",
        )
        np.testing.assert_allclose(
            _z(q, 2 * world + 1),
            SLAB_TOP + BOX_HALF,
            rtol=0,
            atol=0.002,
            err_msg=f"world {world}",
        )


# ---------------------------------------------------------------------------
# What is refused
# ---------------------------------------------------------------------------


def test_a_dynamic_body_on_a_kinematic_parent_is_refused(test, device):
    """A dynamic body parented to a kinematic one is refused."""
    model = fixtures.kinematic_mixed_articulation(device=device)
    with test.assertRaisesRegex(
        NotImplementedError, "parented to a kinematic one"
    ):
        check_supported_topology(model)
    with test.assertRaisesRegex(
        NotImplementedError, "parented to a kinematic one"
    ):
        SolverDrake(model, config=PARAMS)


def test_a_mimic_onto_a_kinematic_joint_is_refused(test, device):
    """A mimic constraint involving a kinematic body's joint is refused."""
    model = fixtures.kinematic_mimic_model(device=device)
    _rows, rejects = mimic_coupler_rows(model, Layout.of(model))
    assert len(rejects) == 1
    assert "kinematic body" in rejects[0]
    with test.assertRaisesRegex(NotImplementedError, "kinematic body"):
        SolverDrake(model, config=PARAMS)


# ---------------------------------------------------------------------------
# Toggling the flag at runtime
# ---------------------------------------------------------------------------

TOGGLE_STEPS = 60
TOGGLE_PUSH = 10.0  # N along x on a 1 kg body


def _set_kinematic(model, body, kinematic):
    """Rewrite one body's flag in the model arrays in place."""
    flags = model.body_flags.numpy()
    flags[body] = int(BodyFlags.KINEMATIC if kinematic else BodyFlags.DYNAMIC)
    model.body_flags.assign(flags)


def _pushed_sphere(device, *, kinematic):
    """Build a unit-mass sphere in zero gravity and a `body_f` push.

    The push is along x.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    body = builder.add_body(
        mass=1.0, is_kinematic=kinematic, label="toggle_body"
    )
    builder.add_shape_sphere(body, radius=0.1)
    model = builder.finalize(device=device)
    push = np.zeros((1, 6), dtype=np.float32)
    push[0, 0] = TOGGLE_PUSH
    return model, body, wp.array(push, dtype=wp.spatial_vector, device=device)


def _push_steps(model, solver, state_0, state_1, body_f, steps):
    """Step `steps` times under `body_f` and return the swapped states."""
    for _ in range(steps):
        state_0.clear_forces()
        state_0.body_f.assign(body_f)
        solver.step(state_0, state_1, None, None, DT)
        state_0, state_1 = state_1, state_0
    return state_0, state_1


def _fresh_continuation(model, state, body_f, steps):
    """Step a solver built against the model's current flags from `state`."""
    solver = SolverDrake(model, config=PARAMS)
    state_0, state_1 = model.state(), model.state()
    state_0.assign(state)
    state_0, _ = _push_steps(model, solver, state_0, state_1, body_f, steps)
    return state_0


def test_a_body_turned_dynamic_responds_to_forces(test, device):
    """A body toggled from kinematic to dynamic accelerates under the push.

    The reference is a solver built against the toggled model and stepped from
    the same state; the notified solver must agree with it exactly.
    """
    model, body, body_f = _pushed_sphere(device, kinematic=True)
    solver = SolverDrake(model, config=PARAMS)
    state_0, state_1 = model.state(), model.state()
    state_0, state_1 = _push_steps(
        model, solver, state_0, state_1, body_f, TOGGLE_STEPS
    )
    np.testing.assert_array_equal(
        state_0.body_q.numpy()[body, :3], np.zeros(3, dtype=np.float32)
    )

    _set_kinematic(model, body, False)
    solver.notify_model_changed(ModelFlags.BODY_PROPERTIES)
    reference = _fresh_continuation(model, state_0, body_f, TOGGLE_STEPS)
    state_0, state_1 = _push_steps(
        model, solver, state_0, state_1, body_f, TOGGLE_STEPS
    )

    x = float(state_0.body_q.numpy()[body, 0])
    assert x > 0.05, f"the body stayed put after being turned dynamic (x = {x})"
    np.testing.assert_array_equal(
        state_0.body_q.numpy(), reference.body_q.numpy()
    )
    np.testing.assert_array_equal(
        state_0.joint_qd.numpy(), reference.joint_qd.numpy()
    )


def test_a_body_turned_kinematic_holds_its_pose_and_velocity(test, device):
    """A body toggled from dynamic to kinematic keeps its pose and velocity.

    The body is moving at the toggle. A kinematic body's `joint_q` and
    `joint_qd` are the caller's to write, so both are carried through unchanged,
    matching a solver built against the toggled model.
    """
    model, body, body_f = _pushed_sphere(device, kinematic=False)
    solver = SolverDrake(model, config=PARAMS)
    state_0, state_1 = model.state(), model.state()
    state_0, state_1 = _push_steps(
        model, solver, state_0, state_1, body_f, TOGGLE_STEPS
    )
    q_before = state_0.joint_q.numpy().copy()
    qd_before = state_0.joint_qd.numpy().copy()
    assert q_before[0] > 0.05 and qd_before[0] > 0.2, (
        "the dynamic phase did not move the body"
    )

    _set_kinematic(model, body, True)
    solver.notify_model_changed(ModelFlags.BODY_PROPERTIES)
    reference = _fresh_continuation(model, state_0, body_f, TOGGLE_STEPS)
    state_0, state_1 = _push_steps(
        model, solver, state_0, state_1, body_f, TOGGLE_STEPS
    )

    np.testing.assert_array_equal(state_0.joint_q.numpy(), q_before)
    np.testing.assert_array_equal(state_0.joint_qd.numpy(), qd_before)
    np.testing.assert_array_equal(
        state_0.body_q.numpy(), reference.body_q.numpy()
    )
    np.testing.assert_array_equal(
        state_0.body_qd.numpy(), reference.body_qd.numpy()
    )


def test_a_toggled_platform_lands_on_the_ground_it_could_not_touch(
    test, device
):
    """A slab toggled to dynamic collides with the ground.

    While the slab is kinematic its pair with the ground is inert; after the
    toggle that pair must become live.
    """
    scene = fixtures.kinematic_platform(device=device)
    model = scene.newton_model
    solver = SolverDrake(model, config=PARAMS)
    _roll(scene, solver, TOGGLE_STEPS)

    _set_kinematic(model, 0, False)
    solver.notify_model_changed(ModelFlags.BODY_PROPERTIES)
    q = _roll(scene, solver, 200)[-1]
    assert 0.0 < _z(q, 0) < 0.05, (
        f"the slab did not come to rest on the floor (z = {_z(q, 0)})"
    )
    np.testing.assert_allclose(
        _z(q, 1), _z(q, 0) + 0.02 + BOX_HALF, rtol=0, atol=0.005
    )


def test_a_falling_slab_turned_kinematic_stops_and_carries_its_load(
    test, device
):
    """A falling slab toggled kinematic stops and catches the box."""
    scene = fixtures.kinematic_platform(
        kinematic=False, box_height=0.6, device=device
    )
    model = scene.newton_model
    solver = SolverDrake(model, config=PARAMS)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    pipeline = scene.collision_pipeline()
    contacts = pipeline.contacts()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

    def roll(steps):
        nonlocal state_0, state_1
        for _ in range(steps):
            state_0.clear_forces()
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, DT)
            state_0, state_1 = state_1, state_0

    roll(20)
    q = state_0.joint_q.numpy()
    assert q[2] < 0.2, "the slab was not falling"
    # The slab's velocity is prescribed to zero along with the flag so it reads
    # as stationary to the box.
    qd = state_0.joint_qd.numpy()
    qd[:6] = 0.0
    state_0.joint_qd.assign(qd)
    _set_kinematic(model, 0, True)
    solver.notify_model_changed(ModelFlags.BODY_PROPERTIES)
    held = state_0.joint_q.numpy()[:7].copy()

    roll(200)
    q = state_0.joint_q.numpy()
    np.testing.assert_array_equal(q[:7], held)
    np.testing.assert_allclose(
        _z(q, 1), held[2] + 0.02 + BOX_HALF, rtol=0, atol=0.005
    )


def test_the_derived_tables_follow_the_flag(test, device):
    """The notify rewrites every table derived from the flag in place."""
    scene = fixtures.kinematic_platform(device=device)
    model = scene.newton_model
    solver = SolverDrake(model, config=PARAMS)
    dyn = solver.dynamics
    contact = solver.contact
    arrays = (
        solver.free_motion.dof_kinematic,
        dyn.body_cols,
        dyn.body_src_row_start,
        contact.body_pair_to_pair_id,
        contact.pair_body_a_local,
        dyn.prescribed.body_root_joint,
    )
    pointers = [a.ptr for a in arrays]

    def ground_slab_pair_live():
        dim = contact.patch_table_dim
        return (
            int(contact.body_pair_to_pair_id.numpy()[(-1 + 1) * dim + (0 + 1)])
            >= 0
        )

    np.testing.assert_array_equal(
        solver.free_motion.dof_kinematic.numpy(), [1] * 6 + [0] * 6
    )
    assert dyn.body_cols.numpy()[0] == 0
    assert not ground_slab_pair_live()
    assert dyn.prescribed.body_root_joint.numpy()[0] == -1

    _set_kinematic(model, 0, False)
    solver.notify_model_changed(ModelFlags.BODY_PROPERTIES)
    np.testing.assert_array_equal(
        solver.free_motion.dof_kinematic.numpy(), [0] * 12
    )
    assert dyn.body_cols.numpy()[0] == 6
    assert (
        dyn.body_src_row_start.numpy()[0]
        == dyn.velocity_src_row_start.numpy()[0]
    )
    assert ground_slab_pair_live()
    assert dyn.prescribed.body_root_joint.numpy()[0] == 0

    _set_kinematic(model, 0, True)
    solver.notify_model_changed(ModelFlags.BODY_PROPERTIES)
    np.testing.assert_array_equal(
        solver.free_motion.dof_kinematic.numpy(), [1] * 6 + [0] * 6
    )
    assert dyn.body_cols.numpy()[0] == 0
    assert not ground_slab_pair_live()
    assert dyn.prescribed.body_root_joint.numpy()[0] == -1

    # No array is reallocated, so a captured graph keeps pointing at live data.
    assert [a.ptr for a in arrays] == pointers


def test_a_toggle_takes_effect_inside_a_captured_graph(test, device):
    """A toggle takes effect in a captured graph without re-capture."""
    model, body, body_f = _pushed_sphere(device, kinematic=True)
    solver = SolverDrake(model, config=PARAMS)
    state_0, state_1 = model.state(), model.state()
    state_0.body_f.assign(body_f)

    with wp.ScopedDevice(device):
        with wp.ScopedCapture(device=device) as capture:
            solver.step(state_0, state_1, None, None, DT)
            state_0.assign(state_1)
    graph = capture.graph

    for _ in range(TOGGLE_STEPS):
        wp.capture_launch(graph)
    np.testing.assert_array_equal(
        state_0.body_q.numpy()[body, :3], np.zeros(3, dtype=np.float32)
    )

    _set_kinematic(model, body, False)
    solver.notify_model_changed(ModelFlags.BODY_PROPERTIES)
    for _ in range(TOGGLE_STEPS):
        wp.capture_launch(graph)
    x_dynamic = float(state_0.body_q.numpy()[body, 0])
    assert x_dynamic > 0.05, (
        f"the replayed graph ignored the toggle (x = {x_dynamic})"
    )

    _set_kinematic(model, body, True)
    solver.notify_model_changed(ModelFlags.BODY_PROPERTIES)
    for _ in range(TOGGLE_STEPS):
        wp.capture_launch(graph)
    assert float(state_0.body_q.numpy()[body, 0]) == x_dynamic


def test_a_toggle_that_parents_a_dynamic_body_to_a_kinematic_one_is_refused(
    test, device
):
    """The notify re-applies the construction-time parenting rule."""
    w = newton.ModelBuilder()
    base = w.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity())
    )
    arm = w.add_link(
        xform=wp.transform(wp.vec3(0.5, 0.0, 1.0), wp.quat_identity())
    )
    j0 = w.add_joint_revolute(-1, base, axis=(0.0, 0.0, 1.0))
    j1 = w.add_joint_revolute(base, arm, axis=(0.0, 0.0, 1.0))
    w.add_articulation([j0, j1])
    model = w.finalize(device=device)
    solver = SolverDrake(model, config=PARAMS)

    _set_kinematic(model, base, True)
    with test.assertRaisesRegex(
        NotImplementedError, "parented to a kinematic one"
    ):
        solver.notify_model_changed(ModelFlags.BODY_PROPERTIES)


def test_limits_hold_beside_a_kinematic_dof_in_every_world(test, device):
    """Two limited sliders next to a kinematic one still stop at their limits.

    Each world lists its dofs as [slider, slider, kinematic], so the flag of dof
    i differs from the flag of dof N - i for the second slider and for the
    kinematic one. A row build that looks a dof's flag up at the wrong place
    skips the slider's limit and lets it fall through. Three worlds, since the
    flag array is indexed per world.
    """
    num_worlds, lower = 3, -0.1
    cfg = newton.ModelBuilder.JointDofConfig
    w = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    shape = fixtures.ShapeConfig(density=500.0, has_shape_collision=False)
    for x in (0.0, 0.5):
        link = w.add_link(
            xform=wp.transform(wp.vec3(x, 0.0, 1.0), wp.quat_identity())
        )
        w.add_shape_box(link, hx=0.05, hy=0.05, hz=0.05, cfg=shape)
        joint = w.add_joint_prismatic(
            -1,
            link,
            axis=cfg(
                axis=(0.0, 0.0, 1.0),
                limit_lower=lower,
                limit_upper=0.1,
                limit_ke=1.0e4,
                limit_kd=1.0e1,
            ),
            parent_xform=wp.transform(wp.vec3(x, 0.0, 1.0), wp.quat_identity()),
        )
        w.add_articulation([joint])
    stage = w.add_link(
        xform=wp.transform(wp.vec3(1.0, 0.0, 1.0), wp.quat_identity()),
        is_kinematic=True,
    )
    w.add_shape_box(stage, hx=0.05, hy=0.05, hz=0.05, cfg=shape)
    w.add_articulation(
        [
            w.add_joint_prismatic(
                -1,
                stage,
                axis=(1.0, 0.0, 0.0),
                parent_xform=wp.transform(
                    wp.vec3(1.0, 0.0, 1.0), wp.quat_identity()
                ),
            )
        ]
    )
    scene = newton.ModelBuilder()
    scene.replicate(w, num_worlds, spacing=(0.0, 3.0, 0.0))
    model = scene.finalize(device=device)

    solver = SolverDrake(model, config=DrakeParams(max_rigid_contacts=8))
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    control = model.control()
    for _ in range(300):
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, 0.01)
        state_0, state_1 = state_1, state_0
    wp.synchronize_device(device)

    q = state_0.joint_q.numpy().reshape(num_worlds, 3)
    np.testing.assert_allclose(q[:, :2], lower, atol=5e-3)
    np.testing.assert_allclose(q[:, 2], 0.0, atol=1e-6)


devices = get_test_devices()

add_function_test(
    TestDrakeKinematicBodies,
    "test_a_kinematic_platform_holds_its_load",
    test_a_kinematic_platform_holds_its_load,
    devices=devices,
)
add_function_test(
    TestDrakeKinematicBodies,
    "test_gravity_does_not_move_a_kinematic_body",
    test_gravity_does_not_move_a_kinematic_body,
    devices=devices,
)
add_function_test(
    TestDrakeKinematicBodies,
    "test_a_kinematic_body_ignores_the_load_it_carries",
    test_a_kinematic_body_ignores_the_load_it_carries,
    devices=devices,
)
add_function_test(
    TestDrakeKinematicBodies,
    "test_a_kinematic_body_ignores_an_applied_force",
    test_a_kinematic_body_ignores_an_applied_force,
    devices=devices,
)
add_function_test(
    TestDrakeKinematicBodies,
    "test_a_prescribed_velocity_is_kept_exactly",
    test_a_prescribed_velocity_is_kept_exactly,
    devices=devices,
)
add_function_test(
    TestDrakeKinematicBodies,
    "test_a_kinematic_body_on_a_scalar_joint_still_carries_its_load",
    test_a_kinematic_body_on_a_scalar_joint_still_carries_its_load,
    devices=devices,
)
add_function_test(
    TestDrakeKinematicBodies,
    "test_the_prescribed_velocity_is_reseeded_before_every_solve",
    test_the_prescribed_velocity_is_reseeded_before_every_solve,
    devices=devices,
)
add_function_test(
    TestDrakeKinematicBodies,
    "test_a_kinematic_body_takes_no_impulse_but_keeps_its_velocity",
    test_a_kinematic_body_takes_no_impulse_but_keeps_its_velocity,
    devices=devices,
)
add_function_test(
    TestDrakeKinematicBodies,
    "test_the_dof_mask_covers_exactly_the_kinematic_joint",
    test_the_dof_mask_covers_exactly_the_kinematic_joint,
    devices=devices,
)
add_function_test(
    TestDrakeKinematicBodies,
    "test_a_model_without_kinematic_bodies_is_untouched",
    test_a_model_without_kinematic_bodies_is_untouched,
    devices=devices,
)
add_function_test(
    TestDrakeKinematicBodies,
    "test_every_world_gets_its_own_kinematic_platform",
    test_every_world_gets_its_own_kinematic_platform,
    devices=devices,
)
add_function_test(
    TestDrakeKinematicBodies,
    "test_a_dynamic_body_on_a_kinematic_parent_is_refused",
    test_a_dynamic_body_on_a_kinematic_parent_is_refused,
    devices=devices,
)
add_function_test(
    TestDrakeKinematicBodies,
    "test_a_mimic_onto_a_kinematic_joint_is_refused",
    test_a_mimic_onto_a_kinematic_joint_is_refused,
    devices=devices,
)
add_function_test(
    TestDrakeKinematicBodies,
    "test_a_body_turned_dynamic_responds_to_forces",
    test_a_body_turned_dynamic_responds_to_forces,
    devices=devices,
)
add_function_test(
    TestDrakeKinematicBodies,
    "test_a_body_turned_kinematic_holds_its_pose_and_velocity",
    test_a_body_turned_kinematic_holds_its_pose_and_velocity,
    devices=devices,
)
add_function_test(
    TestDrakeKinematicBodies,
    "test_a_toggled_platform_lands_on_the_ground_it_could_not_touch",
    test_a_toggled_platform_lands_on_the_ground_it_could_not_touch,
    devices=devices,
)
add_function_test(
    TestDrakeKinematicBodies,
    "test_a_falling_slab_turned_kinematic_stops_and_carries_its_load",
    test_a_falling_slab_turned_kinematic_stops_and_carries_its_load,
    devices=devices,
)
add_function_test(
    TestDrakeKinematicBodies,
    "test_the_derived_tables_follow_the_flag",
    test_the_derived_tables_follow_the_flag,
    devices=devices,
)
add_function_test(
    TestDrakeKinematicBodies,
    "test_a_toggle_takes_effect_inside_a_captured_graph",
    test_a_toggle_takes_effect_inside_a_captured_graph,
    devices=devices,
)
add_function_test(
    TestDrakeKinematicBodies,
    "test_a_toggle_that_parents_a_dynamic_body_to_a_kinematic_one_is_refused",
    test_a_toggle_that_parents_a_dynamic_body_to_a_kinematic_one_is_refused,
    devices=devices,
)

add_function_test(
    TestDrakeKinematicBodies,
    "test_limits_hold_beside_a_kinematic_dof_in_every_world",
    test_limits_hold_beside_a_kinematic_dof_in_every_world,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
