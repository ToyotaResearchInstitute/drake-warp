# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Modified for DrakeWarp.

"""The reaction observables `body_qdd` and `body_parent_f`.

The static-pendulum, centrifugal and applied-force cases use the scenes and
reference values from Newton's `tests/test_parent_force.py` at 7db1044d.
Additional cases check accelerations against finite differences, contact loads
on both bodies, observable selection and graph replay.
"""

from __future__ import annotations

import unittest

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import SolverDrake
from drake_warp.params import DrakeParams
from unittest_utils import add_function_test, get_test_devices


class TestDrakeBodyReactions(unittest.TestCase):
    """See the module docstring."""


DT = 0.005
GRAVITY = 9.81
# A resting scene is one whose fastest body moves below `REST_SPEED`, checked
# every `REST_CHECK_EVERY` steps. On the CPU the ground box's speed stays below
# 1e-4 from step 541 and its acceleration below the test tolerance from step 545.
REST_SPEED = 1.0e-4
REST_CHECK_EVERY = 10


def _states(model):
    """Two states with body_q/body_qd from joint_q/qd."""
    state_in, state_out = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)
    return state_in, state_out


def _observables(solver, *kinds):
    """A container requesting the reaction observables named by `kinds`."""
    return solver.observables(kinds=set(kinds))


def _settle(
    solver,
    model,
    state_in,
    state_out,
    *,
    steps,
    dt,
    observables=None,
    pipeline=None,
    contacts=None,
    rest_speed=None,
):
    """Step through Newton's collision pipeline, writing `observables`.

    Runs `steps` steps and writes `observables` on every one. With
    `rest_speed` [m/s, rad/s], `steps` is a timeout instead: stepping stops once
    the largest body speed is below `rest_speed` at two checks `REST_CHECK_EVERY`
    steps apart, and the call fails if the scene is still moving after `steps`.
    A scene that starts at rest passes at the second check whatever happens
    in the steps before it, so use it only for one that has to come to rest.

    `pipeline` and `contacts` default to a new collision pipeline for `model`.
    """
    if pipeline is None:
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()
    quiet = 0
    for step in range(1, steps + 1):
        pipeline.collide(state_in, contacts)
        solver.step(
            state_in, state_out, None, contacts, dt, observables=observables
        )
        state_in, state_out = state_out, state_in
        if rest_speed is None or step % REST_CHECK_EVERY:
            continue
        at_rest = np.abs(state_in.body_qd.numpy()).max() < rest_speed
        quiet = quiet + 1 if at_rest else 0
        if quiet == 2:
            return
    assert rest_speed is None, f"still moving after {steps} steps"


def test_static_pendulum_reaction_is_the_weight(test, device, parent_xform):
    """A pendulum at rest reports a joint reaction of m·g and no moment.

    Repeated over three anchor transforms because `body_parent_f` is referenced
    to the child's COM in world axes; a reaction left at the joint anchor or in
    a joint frame agrees only at the origin.
    """
    model = fixtures.parent_force_pendulum(
        parent_xform=parent_xform, device=device
    )
    state_in, state_out = _states(model)

    solver = SolverDrake(model)
    observables = _observables(solver, "body_parent_f")
    solver.step(state_in, state_out, None, None, DT, observables=observables)

    parent_f = observables.body_parent_f.numpy()[0]
    weight = float(model.body_mass.numpy()[0]) * GRAVITY
    np.testing.assert_allclose(parent_f[:3], [0.0, 0.0, weight], rtol=1e-4)
    np.testing.assert_allclose(parent_f[3:6], [0.0, 0.0, 0.0], atol=1e-2)


def test_spinning_pendulum_reaction_adds_the_centripetal_term(test, device):
    """A pendulum swept about +Z at 5 rad/s pulls its joint inward.

    The expected inward force is the centripetal m ω² r. Velocity products enter
    `body_parent_f` through the gyroscopic term ω × (I ω) and through the bias
    acceleration, neither of which the static case exercises.
    """
    radius, omega = 1.0, 5.0
    model = fixtures.parent_force_pendulum(
        joint_axis=(0.0, 0.0, 1.0),
        child_offset=(-radius, 0.0, 0.0),
        device=device,
    )
    state_in, state_out = model.state(), model.state()
    state_in.joint_qd.assign([omega])
    newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)

    solver = SolverDrake(model)
    observables = _observables(solver, "body_parent_f")
    # The warm start is seeded from the model's default velocities and carried
    # across steps, so a velocity written directly to the state needs `reset()`
    # to be seen. StateFlags.NONE keeps the authored state and re-seeds the
    # warm start from it.
    solver.reset(state_in, flags=newton.StateFlags.NONE)
    solver.step(state_in, state_out, None, None, DT, observables=observables)

    parent_f = observables.body_parent_f.numpy()[0]
    mass = float(model.body_mass.numpy()[0])
    np.testing.assert_allclose(
        parent_f[:3],
        [-mass * omega**2 * radius, 0.0, mass * GRAVITY],
        rtol=1e-4,
    )
    np.testing.assert_allclose(parent_f[3:6], [0.0, 0.0, 0.0], atol=1e-2)


def test_tip_wrench_arrives_whole_at_the_base(
    test, device, dof, magnitude, expected_lin, expected_ang
):
    """`State.body_f` on the far link appears in the base joint's reaction.

    Link 1's wrench must reach link 0 shifted by the two metres between their
    COMs, so a missing shift shows in the moment and a missing subtree gather
    in the force.
    """
    model = fixtures.parent_force_two_link(device=device)
    state_in, state_out = _states(model)

    body_f = np.zeros((2, 6), dtype=np.float32)
    body_f[1, dof] = magnitude
    state_in.body_f.assign(body_f.flatten())

    solver = SolverDrake(model)
    observables = _observables(solver, "body_parent_f")
    solver.step(state_in, state_out, None, None, DT, observables=observables)

    parent_f = observables.body_parent_f.numpy()[0]
    total_weight = float(model.body_mass.numpy().sum()) * GRAVITY
    expected = list(expected_lin)
    expected[2] = total_weight
    np.testing.assert_allclose(parent_f[:3], expected, rtol=1e-4)
    np.testing.assert_allclose(parent_f[3:6], expected_ang, atol=1e-2)


def test_free_fall_body_qdd_is_gravity(test, device):
    """A released body reports `body_qdd == g`, as `SensorIMU` expects.

    `SensorIMU` then reads zero specific force.

    The sensor computes `spatial_top(body_qdd) - gravity`, so reporting the
    proper acceleration (zero) instead of the coordinate one would leave a
    free-falling IMU reading `+g`.
    """
    scene = fixtures.free_cube(device=device, num_worlds=1)
    model = scene.newton_model
    state_in, state_out = _states(model)

    solver = SolverDrake(model)
    observables = _observables(solver, "body_qdd", "body_parent_f")
    solver.step(
        state_in, state_out, None, None, 1.0e-3, observables=observables
    )

    body_qdd = observables.body_qdd.numpy()[0]
    gravity = model.gravity.numpy()[0]
    np.testing.assert_allclose(body_qdd[:3], gravity, rtol=1e-5)
    np.testing.assert_allclose(body_qdd[3:6], [0.0, 0.0, 0.0], atol=1e-4)
    # Nothing is transmitted through a free joint in free fall, so the
    # backward-pass residual this reports for a root is zero.
    np.testing.assert_allclose(
        observables.body_parent_f.numpy()[0], np.zeros(6), atol=1e-3
    )


def test_body_qdd_is_the_derivative_of_body_qd(test, device, scene_name):
    """`body_qdd` matches a finite difference of `body_qd` across a step.

    `body_qdd` is built as the bias acceleration plus J v̇ rather than by
    differencing, so the two are independent; agreement to f32 round-off checks
    the Jacobian contraction and the bias term, including on a branching tree
    where a body's acceleration depends on every ancestor's dof.
    `closure_onto_a_branching_body` covers the ancestor walk past a loop
    closure. Run without contacts and after a warm-up.
    """
    scene = getattr(fixtures, scene_name)(device=device, num_worlds=1)
    model = scene.newton_model
    state_in, state_out = model.state(), model.state()
    state_in.joint_q.assign(scene.newton_state.joint_q)
    state_in.joint_qd.assign(scene.newton_state.joint_qd)
    newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)

    solver = SolverDrake(model)
    observables = _observables(solver, "body_qdd")
    dt = 1.0e-4
    for _ in range(20):
        solver.step(state_in, state_out, None, None, dt)
        state_in, state_out = state_out, state_in

    body_qd_before = state_in.body_qd.numpy().copy()
    solver.step(state_in, state_out, None, None, dt, observables=observables)
    finite_difference = (state_out.body_qd.numpy() - body_qd_before) / dt

    # f32 round-off scaled by the accelerations in play: a body hanging off a
    # near-rigid closure swings hard enough that the difference quotient
    # carries cancellation.
    scale = max(float(np.abs(finite_difference).max()), 1.0)
    np.testing.assert_allclose(
        observables.body_qdd.numpy(), finite_difference, atol=1e-5 * scale
    )


def test_ground_contact_unloads_the_supporting_joint(test, device):
    """A box resting on the ground leaves its prismatic joint carrying no load.

    Without the contact term the joint would report the full m·g, so the
    assertion is relative to the weight.
    """
    model = fixtures.sliding_box_on_ground(device=device)
    state_in, state_out = _states(model)

    solver = SolverDrake(model)
    observables = _observables(solver, "body_parent_f", "body_qdd")
    _settle(
        solver,
        model,
        state_in,
        state_out,
        steps=1500,
        dt=1.0 / 500.0,
        observables=observables,
        rest_speed=REST_SPEED,
    )

    weight = float(model.body_mass.numpy()[0]) * GRAVITY
    parent_f = observables.body_parent_f.numpy()[0]
    assert abs(parent_f[2]) < 1.0e-3 * weight, (parent_f, weight)
    np.testing.assert_allclose(
        observables.body_qdd.numpy()[0], np.zeros(6), atol=1e-2
    )


def test_contact_f_carries_the_resting_weight(test, device):
    """`contact_f` on a box at rest sums to its weight along the normal.

    The forces are written on Newton's body0 (shape0's body) about its center of
    mass; the ground is a static shape, so every row is the force the box
    receives, whichever side of the pair it was reported on.
    """
    model = fixtures.sliding_box_on_ground(device=device)
    state_in, state_out = _states(model)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()

    solver = SolverDrake(model)
    observables = solver.observables(kinds={"contact_f"}, contacts=contacts)
    _settle(
        solver,
        model,
        state_in,
        state_out,
        steps=1500,
        dt=1.0 / 500.0,
        observables=observables,
        pipeline=pipeline,
        contacts=contacts,
        rest_speed=REST_SPEED,
    )

    count = int(contacts.rigid_contact_count.numpy()[0])
    assert count > 0
    shape0 = contacts.rigid_contact_shape0.numpy()[:count]
    shape_body = model.shape_body.numpy()
    sign = np.where(shape_body[shape0] >= 0, 1.0, -1.0)
    contact_f = observables.contact_f.numpy()[:count]
    weight = float(model.body_mass.numpy()[0]) * GRAVITY
    np.testing.assert_allclose(
        float((sign * contact_f[:, 2]).sum()), weight, rtol=1e-3
    )
    np.testing.assert_allclose(observables.contact_f.numpy()[count:], 0.0)


def test_contact_f_reports_each_row_on_its_body0(test, device, ground_first):
    """`contact_f` rows are the force on body0 and its moment about body0's COM.

    Hand-written contacts put the ground first or second in each pair, so body0
    is the ground (no moment is reported on it) or the cube (the moment is the
    arm from its COM to the contact point crossed with the force). Three worlds
    of two bodies each, with the cube moved off the world origin and by a
    different amount in each world, because the local body index and the
    contact arm both depend on where the cube is.
    """
    num_worlds, half, corners = 3, 0.02, 4
    per_world_contacts = 16  # `max_rigid_contacts` is per world
    scene = fixtures.two_cubes(device=device, num_worlds=num_worlds)
    model = scene.newton_model
    ground, cube_shapes = fixtures.find_shapes(model)
    # The lower cube is the first body of each world and starts at the origin
    # of its free joint's coordinates.
    body_world = model.body_world.numpy()
    lower = [int(np.nonzero(body_world == w)[0][0]) for w in range(num_worlds)]
    coords_per_world = int(model.joint_coord_count) // num_worlds
    assert model.body_count == 2 * num_worlds

    joint_q = model.joint_q.numpy()
    centers = []
    for env in range(num_worlds):
        q = joint_q[env * coords_per_world : env * coords_per_world + 7]
        q[:2] += (0.3, 0.1 * (env + 1))
        q[2] = half - 0.001  # the bottom face is 1 mm below the ground
        centers.append(q[:3].copy())
    model.joint_q.assign(joint_q)
    state_in, state_out = _states(model)

    entries = []
    for env in range(num_worlds):
        cube = cube_shapes[lower[env]]
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                local = (sx * half, sy * half, -half)
                on_ground = (
                    centers[env][0] + local[0],
                    centers[env][1] + local[1],
                    0.0,
                )
                if ground_first:
                    entries.append(
                        (ground, cube, on_ground, local, (0.0, 0.0, 1.0))
                    )
                else:
                    entries.append(
                        (cube, ground, local, on_ground, (0.0, 0.0, -1.0))
                    )
    contacts = fixtures.make_contacts(
        device, per_world_contacts * num_worlds, entries
    )

    solver = SolverDrake(
        model, config=DrakeParams(max_rigid_contacts=per_world_contacts)
    )
    observables = solver.observables(kinds={"contact_f"}, contacts=contacts)
    solver.step(
        state_in, state_out, None, contacts, DT, observables=observables
    )
    contact_f = observables.contact_f.numpy()
    count = len(entries)
    force, moment = contact_f[:count, :3], contact_f[:count, 3:]

    # The ground pushes the cube up; body0 receives the reaction.
    sign = -1.0 if ground_first else 1.0
    assert np.all(sign * force[:, 2] > 0.0), force
    np.testing.assert_array_equal(contact_f[count:], 0.0)

    if ground_first:
        # The ground is body -1: it carries no COM to take a moment about.
        np.testing.assert_array_equal(moment, 0.0)
        return
    tol = 2.0e-3 * float(np.abs(force).max())
    expected = np.zeros_like(moment)
    for row, (_s0, _s1, _local, on_ground, _n) in enumerate(entries):
        arm = np.asarray(on_ground) - centers[row // corners]
        expected[row] = np.cross(arm, force[row])
    np.testing.assert_allclose(moment, expected, atol=tol)
    # The check has teeth only if the expected moments are well above `tol`.
    assert float(np.abs(expected).max()) > 5.0 * tol, (expected, tol)


def test_joint_external_f_reads_every_branch_of_a_tree(test, device):
    """Hinges in three two-link branches report their own gravity torques.

    Each branch hangs off one fixed root as two point masses on horizontal
    arms, so its inner hinge must resist m·g·(a + (a + b)) and its outer hinge
    m·g·b about their axes. The branches put three joints on each tree level
    and the sweep walks the levels from the leaves, so a thread that reads the
    wrong slot of a level processes some joint out of order and the parent
    misses its child's force. Two worlds, since the level table is indexed per
    articulation.
    """
    inner = (0.1, 0.2, 0.3)
    outer = (0.05, 0.15, 0.25)
    mass = 2.0
    w = newton.ModelBuilder(gravity=(0.0, 0.0, -GRAVITY))
    inertia = wp.mat33(np.eye(3) * 0.01)
    root = w.add_link(mass=mass, inertia=inertia)
    joints = [w.add_joint_fixed(-1, root)]
    for a, b in zip(inner, outer, strict=True):
        parent, x = root, 0.0
        for arm in (a, b):
            x += arm
            link = w.add_link(
                xform=wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()),
                mass=mass,
                inertia=inertia,
            )
            joints.append(
                w.add_joint_revolute(
                    parent=parent,
                    child=link,
                    axis=(0.0, 1.0, 0.0),
                    parent_xform=wp.transform_identity(),
                    child_xform=wp.transform(
                        wp.vec3(-arm, 0.0, 0.0), wp.quat_identity()
                    ),
                )
            )
            parent = link
    w.add_articulation(joints)
    scene = newton.ModelBuilder()
    scene.replicate(w, 2, spacing=(2.0, 2.0, 0.0))
    model = scene.finalize(device=device)
    state_in, state_out = _states(model)

    solver = SolverDrake(model)
    observables = solver.observables(kinds={"joint_external_f"})
    solver.step(state_in, state_out, None, None, DT, observables=observables)

    expected = []
    for a, b in zip(inner, outer, strict=True):
        expected += [mass * GRAVITY * (2.0 * a + b), mass * GRAVITY * b]
    np.testing.assert_allclose(
        observables.joint_external_f.numpy().reshape(2, 6),
        np.tile(expected, (2, 1)),
        rtol=1e-3,
    )
    # The expected values are positive: gravity on a mass at +x about +y. The
    # inner hinges, which carry the whole branch, do turn that way when free.
    inner_qd = state_out.joint_qd.numpy().reshape(2, 6)[:, ::2]
    assert np.all(inner_qd > 0.0), inner_qd


def test_two_dynamic_body_patch_reports_zero_net_reaction(
    test, device, leading_cube, upper_offset_x=0.0
):
    """Stacked free cubes at rest report a zero backward-pass sum on both roots.

    Every body is its own free root, so `body_parent_f` is the residual
    balancing gravity against contacts. The lower cube is the A body of the
    cube-on-cube patch, whose wrench is shifted from B's COM to A's and negated.
    Three worlds, because the contact wrench is indexed per world
    (`env * bodies_per_env + patch_body_*_local`) and that arithmetic is the
    identity at one world. With `leading_cube` the stacked pair starts at local
    body 1, so the A-body index is nonzero as well. With `upper_offset_x` the
    upper cube's weight acts at a horizontal distance from the lower cube's
    COM, so the shift from B's COM to A's adds a torque to A's reaction and the
    residual vanishes only if that lever arm is included.
    """
    scene = fixtures.two_cubes(
        device=device,
        num_worlds=3,
        leading_cube=leading_cube,
        upper_offset_x=upper_offset_x,
    )
    model = scene.newton_model
    state_in, state_out = _states(model)

    solver = SolverDrake(model)
    observables = _observables(solver, "body_parent_f")
    _settle(
        solver,
        model,
        state_in,
        state_out,
        # The cubes start at rest in contact, so a rest check would not tell
        # when the contact transient is over. That transient ends by step 4 and
        # the load is steady by step 10; the reaction stays below the test
        # tolerance from there on.
        steps=100,
        dt=1.0 / 500.0,
        observables=observables,
    )

    upper_weight = float(model.body_mass.numpy().min()) * GRAVITY
    assert observables.body_parent_f.numpy().shape[0] == model.body_count
    parent_f = observables.body_parent_f.numpy()
    assert np.abs(parent_f).max() < 1.0e-3 * upper_weight, (
        parent_f,
        upper_weight,
    )


def test_a_step_without_observables_skips_the_reactions(test, device):
    """A step without requested observables skips the reaction pass.

    This covers both no container and a container selecting nothing.
    """
    model = fixtures.parent_force_two_link(device=device)
    state_in, state_out = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_in)

    solver = SolverDrake(model)
    assert solver.supported_observables == {
        "body_qdd",
        "body_parent_f",
        "contact_f",
        "joint_external_f",
    }
    solver.step(state_in, state_out, None, None, DT)
    assert np.isfinite(state_out.joint_q.numpy()).all()

    observables = _observables(solver, "body_parent_f")
    observables.body_parent_f.fill_(wp.spatial_vector(-1.0))
    solver.step(
        state_in,
        state_out,
        None,
        None,
        DT,
        observables=observables.select(set()),
    )
    np.testing.assert_array_equal(
        observables.body_parent_f.numpy(), np.full((model.body_count, 6), -1.0)
    )


def test_deprecated_state_attributes_mirror_the_observables(test, device):
    """Write reaction arrays attached to the state as well as observables."""
    model = fixtures.parent_force_two_link(device=device)
    state_in, state_out = _states(model)
    state_out.body_parent_f = wp.zeros_like(state_out.body_qd)
    state_out.body_qdd = wp.zeros_like(state_out.body_qd)

    solver = SolverDrake(model)
    solver.step(state_in, state_out, None, None, DT)
    legacy_parent_f = state_out.body_parent_f.numpy().copy()
    legacy_qdd = state_out.body_qdd.numpy().copy()
    total_weight = float(model.body_mass.numpy().sum()) * GRAVITY
    np.testing.assert_allclose(
        legacy_parent_f[0, :3], [0.0, 0.0, total_weight], rtol=1e-4
    )

    observables = _observables(solver, "body_parent_f", "body_qdd")
    solver.step(state_in, state_out, None, None, DT, observables=observables)
    np.testing.assert_allclose(
        observables.body_parent_f.numpy(), legacy_parent_f, rtol=0, atol=1e-5
    )
    np.testing.assert_allclose(
        observables.body_qdd.numpy(), legacy_qdd, rtol=0, atol=1e-5
    )
    np.testing.assert_array_equal(
        state_out.body_parent_f.numpy(), observables.body_parent_f.numpy()
    )
    np.testing.assert_array_equal(
        state_out.body_qdd.numpy(), observables.body_qdd.numpy()
    )


def test_graph_capture_matches_eager(test, device):
    """The reaction pass replays from a graph like eager stepping."""

    def run(graph_capture: bool):
        model = fixtures.parent_force_two_link(device=device)
        state_in, state_out = _states(model)
        state_in.body_f.assign(
            np.array(
                [[0.0] * 6, [0.0, 7.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32
            ).flatten()
        )
        solver = SolverDrake(model)
        observables = _observables(solver, "body_parent_f", "body_qdd")
        if not graph_capture:
            for _ in range(8):
                solver.step(
                    state_in, state_out, None, None, DT, observables=observables
                )
                state_in.assign(state_out)
        else:
            with wp.ScopedCapture(device=device) as capture:
                solver.step(
                    state_in, state_out, None, None, DT, observables=observables
                )
                state_in.assign(state_out)
            solver.reset_runtime_state()
            for _ in range(8):
                wp.capture_launch(capture.graph)
        return (
            observables.body_parent_f.numpy().copy(),
            observables.body_qdd.numpy().copy(),
        )

    parent_f_eager, body_qdd_eager = run(False)
    parent_f_graph, body_qdd_graph = run(True)

    np.testing.assert_allclose(
        parent_f_graph, parent_f_eager, rtol=0, atol=1e-4
    )
    np.testing.assert_allclose(
        body_qdd_graph, body_qdd_eager, rtol=0, atol=1e-4
    )


def test_spinning_asymmetric_body_reports_the_gyroscopic_moment(test, device):
    """A box spun off a principal axis loads its hinge with ω × (I ω).

    The hinge sits at the box's COM and gravity is off, so no force acts on the
    COM and the reaction moment is the gyroscopic term alone. The axis lies in
    the xy-plane, off both principal axes of a box whose inertia differs in x
    and y, so ω × (I ω) is nonzero (along z) and the isotropic cubes of the
    other cases would report none.
    """
    omega = 4.0
    axis = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    link = builder.add_link()
    builder.add_shape_box(link, hx=0.1, hy=0.2, hz=0.3)
    joint = builder.add_joint_revolute(
        -1, link, axis=wp.vec3(*axis), parent_xform=wp.transform_identity()
    )
    builder.add_articulation([joint], label="spinner")
    model = builder.finalize(device=device)

    state_in, state_out = model.state(), model.state()
    state_in.joint_qd.assign([omega])
    newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)

    solver = SolverDrake(model)
    observables = _observables(solver, "body_parent_f")
    solver.reset(state_in, flags=newton.StateFlags.NONE)
    solver.step(state_in, state_out, None, None, DT, observables=observables)

    inertia = model.body_inertia.numpy()[0].astype(np.float64)
    w = omega * axis
    expected = np.cross(w, inertia @ w)
    assert abs(expected[2]) > 0.1, expected
    parent_f = observables.body_parent_f.numpy()[0]
    np.testing.assert_allclose(parent_f[:3], np.zeros(3), atol=1e-3)
    np.testing.assert_allclose(parent_f[3:6], expected, rtol=1e-3, atol=1e-4)


def test_gravity_compensated_free_fall_reports_no_reaction(
    test, device, fraction
):
    """A partly compensated free body falls at (1 - gravcomp)·g unloaded.

    The solver cancels `fraction` of the weight, so the body accelerates at
    (1 - fraction)·g and nothing is transmitted through its free joint. The
    reaction pass must use that same reduced gravity: with the full weight, or
    any other share, it would report the difference as a root load.
    """
    scene = fixtures.gravity_compensated_cube(fraction=fraction, device=device)
    model = scene.newton_model
    state_in, state_out = _states(model)

    solver = SolverDrake(model)
    observables = _observables(solver, "body_qdd", "body_parent_f")
    solver.step(
        state_in, state_out, None, None, 1.0e-3, observables=observables
    )

    weight = float(model.body_mass.numpy()[0]) * GRAVITY
    gravity = model.gravity.numpy()[0]
    np.testing.assert_allclose(
        observables.body_qdd.numpy()[0][:3],
        (1.0 - fraction) * gravity,
        rtol=1e-4,
        atol=1e-6,
    )
    parent_f = observables.body_parent_f.numpy()[0]
    assert np.abs(parent_f).max() < 1.0e-3 * weight, (parent_f, weight)


devices = get_test_devices()

add_function_test(
    TestDrakeBodyReactions,
    "test_static_pendulum_reaction_is_the_weight_origin",
    test_static_pendulum_reaction_is_the_weight,
    devices=devices,
    parent_xform=None,
)
add_function_test(
    TestDrakeBodyReactions,
    "test_static_pendulum_reaction_is_the_weight_translated",
    test_static_pendulum_reaction_is_the_weight,
    devices=devices,
    parent_xform=wp.transform(wp.vec3(5.0, 3.0, -2.0), wp.quat_identity()),
)
add_function_test(
    TestDrakeBodyReactions,
    "test_static_pendulum_reaction_is_the_weight_rotated",
    test_static_pendulum_reaction_is_the_weight,
    devices=devices,
    parent_xform=wp.transform(
        wp.vec3(1.0, 2.0, 3.0),
        wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), wp.pi * 0.5),
    ),
)
add_function_test(
    TestDrakeBodyReactions,
    "test_spinning_pendulum_reaction_adds_the_centripetal_term",
    test_spinning_pendulum_reaction_adds_the_centripetal_term,
    devices=devices,
)
add_function_test(
    TestDrakeBodyReactions,
    "test_spinning_asymmetric_body_reports_the_gyroscopic_moment",
    test_spinning_asymmetric_body_reports_the_gyroscopic_moment,
    devices=devices,
)
add_function_test(
    TestDrakeBodyReactions,
    "test_tip_wrench_arrives_whole_at_the_base_linear_force",
    test_tip_wrench_arrives_whole_at_the_base,
    devices=devices,
    dof=1,
    magnitude=10.0,
    expected_lin=(0.0, -10.0, None),
    expected_ang=(-20.0, 0.0, 0.0),
)
add_function_test(
    TestDrakeBodyReactions,
    "test_tip_wrench_arrives_whole_at_the_base_torque",
    test_tip_wrench_arrives_whole_at_the_base,
    devices=devices,
    dof=3,
    magnitude=5.0,
    expected_lin=(0.0, 0.0, None),
    expected_ang=(-5.0, 0.0, 0.0),
)
add_function_test(
    TestDrakeBodyReactions,
    "test_free_fall_body_qdd_is_gravity",
    test_free_fall_body_qdd_is_gravity,
    devices=devices,
)
add_function_test(
    TestDrakeBodyReactions,
    "test_body_qdd_is_the_derivative_of_body_qd_free_cube",
    test_body_qdd_is_the_derivative_of_body_qd,
    devices=devices,
    scene_name="free_cube",
)
add_function_test(
    TestDrakeBodyReactions,
    "test_body_qdd_is_the_derivative_of_body_qd_multi_joints",
    test_body_qdd_is_the_derivative_of_body_qd,
    devices=devices,
    scene_name="multi_joints",
)
add_function_test(
    TestDrakeBodyReactions,
    "test_body_qdd_is_the_derivative_of_body_qd_branching_tree",
    test_body_qdd_is_the_derivative_of_body_qd,
    devices=devices,
    scene_name="branching_tree",
)
add_function_test(
    TestDrakeBodyReactions,
    "test_body_qdd_is_the_derivative_of_body_qd_closure_onto_a_branching_body",
    test_body_qdd_is_the_derivative_of_body_qd,
    devices=devices,
    scene_name="closure_onto_a_branching_body",
)
add_function_test(
    TestDrakeBodyReactions,
    "test_ground_contact_unloads_the_supporting_joint",
    test_ground_contact_unloads_the_supporting_joint,
    devices=devices,
)
add_function_test(
    TestDrakeBodyReactions,
    "test_two_dynamic_body_patch_reports_zero_net_reaction",
    test_two_dynamic_body_patch_reports_zero_net_reaction,
    devices=devices,
    leading_cube=False,
)
add_function_test(
    TestDrakeBodyReactions,
    "test_two_dynamic_body_patch_reports_zero_net_reaction_with_a_leading_cube",
    test_two_dynamic_body_patch_reports_zero_net_reaction,
    devices=devices,
    leading_cube=True,
)
add_function_test(
    TestDrakeBodyReactions,
    "test_two_dynamic_body_patch_reports_zero_net_reaction_with_an_offset_upper_cube",
    test_two_dynamic_body_patch_reports_zero_net_reaction,
    devices=devices,
    leading_cube=False,
    upper_offset_x=0.01,
)
add_function_test(
    TestDrakeBodyReactions,
    "test_contact_f_carries_the_resting_weight",
    test_contact_f_carries_the_resting_weight,
    devices=devices,
)
for ground_first in (True, False):
    add_function_test(
        TestDrakeBodyReactions,
        "test_contact_f_reports_each_row_on_its_body0"
        f"_{'ground' if ground_first else 'cube'}_first",
        test_contact_f_reports_each_row_on_its_body0,
        devices=devices,
        ground_first=ground_first,
    )
add_function_test(
    TestDrakeBodyReactions,
    "test_joint_external_f_reads_every_branch_of_a_tree",
    test_joint_external_f_reads_every_branch_of_a_tree,
    devices=devices,
)
add_function_test(
    TestDrakeBodyReactions,
    "test_a_step_without_observables_skips_the_reactions",
    test_a_step_without_observables_skips_the_reactions,
    devices=devices,
)
add_function_test(
    TestDrakeBodyReactions,
    "test_deprecated_state_attributes_mirror_the_observables",
    test_deprecated_state_attributes_mirror_the_observables,
    devices=devices,
)
add_function_test(
    TestDrakeBodyReactions,
    "test_graph_capture_matches_eager",
    test_graph_capture_matches_eager,
    devices=devices,
)
add_function_test(
    TestDrakeBodyReactions,
    "test_gravity_compensated_free_fall_reports_no_reaction_half",
    test_gravity_compensated_free_fall_reports_no_reaction,
    devices=devices,
    fraction=0.5,
)
add_function_test(
    TestDrakeBodyReactions,
    "test_gravity_compensated_free_fall_reports_no_reaction_quarter",
    test_gravity_compensated_free_fall_reports_no_reaction,
    devices=devices,
    fraction=0.25,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
