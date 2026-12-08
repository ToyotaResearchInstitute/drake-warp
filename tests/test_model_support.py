"""Models `intake.support` refuses, and near-misses it must accept.

Each unsupported feature raises `NotImplementedError` at construction, since a
limit that is authored and then dropped produces no error until the physics
diverges. The accepting cases matter as much: `intake/support.py` classifies
loop closures on a duplicate `joint_child`, not on `joint_articulation == -1`,
because a standalone root without an articulation simulates correctly.
"""

from __future__ import annotations

import unittest

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import SolverDrake
from drake_warp.dynamics.free_motion import FreeMotion
from drake_warp.intake.support import (
    check_supported_constraints,
    check_supported_topology,
)
from drake_warp.intake.tree import (
    interior_loop_joints,
    loop_closure_joints,
    tree_articulation_joints,
)
from drake_warp.params import DrakeParams
from unittest_utils import add_function_test, get_test_devices


class TestDrakeModelSupport(unittest.TestCase):
    """See the module docstring."""


PARAMS = DrakeParams(max_rigid_contacts=16)


# ---------------------------------------------------------------------------
# Limits DrakeWarp cannot enforce.
# ---------------------------------------------------------------------------


def test_ball_limit_raises(test, device):
    """A limited BALL joint is refused with its index and limits named."""
    model = fixtures.ball_joint_model(limit=0.4, device=device)
    with test.assertRaisesRegex(
        NotImplementedError, "cannot enforce joint limits"
    ) as excinfo:
        SolverDrake(model, config=PARAMS)
    message = str(excinfo.exception)
    assert "BALL" in message
    assert "joint 0" in message
    assert "-0.4" in message and "0.4" in message


def test_ball_limit_lists_every_limited_dof(test, device):
    """The BALL limit error reports all three limited dofs."""
    model = fixtures.ball_joint_model(limit=0.4, device=device)
    with test.assertRaises(NotImplementedError) as excinfo:
        check_supported_constraints(model)
    message = str(excinfo.exception)
    for dof in range(3):
        assert f"dof {dof}" in message


def test_unlimited_ball_constructs(test, device):
    """An unlimited BALL joint constructs.

    `add_joint_ball` leaves the limits at +/-MAXVAL, which is not a limit.
    """
    model = fixtures.ball_joint_model(limit=None, device=device)
    check_supported_constraints(model)  # must not raise
    SolverDrake(model, config=PARAMS)


def test_distance_limit_raises(test, device):
    """A limited DISTANCE joint is refused."""
    model = fixtures.distance_joint_model(limited=True, device=device)
    with test.assertRaisesRegex(
        NotImplementedError, "cannot enforce joint limits"
    ) as excinfo:
        SolverDrake(model, config=PARAMS)
    assert "DISTANCE" in str(excinfo.exception)


def test_unlimited_distance_constructs(test, device):
    """An unlimited DISTANCE joint constructs.

    Negative min/max is Newton's "no limit" for a distance joint, and without
    its range a DISTANCE joint is a FREE joint.
    """
    model = fixtures.distance_joint_model(limited=False, device=device)
    check_supported_constraints(model)  # must not raise
    SolverDrake(model, config=PARAMS)


def test_default_distance_bounds_are_a_real_limit(test, device):
    """`add_joint_distance()`'s default range is a real limit, refused.

    The default (-1.0, 1.0) is treated as a 1 m limit.
    """
    w = newton.ModelBuilder()
    parent = w.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01))
    w.add_shape_sphere(parent, radius=0.05)
    child = w.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01))
    w.add_shape_sphere(child, radius=0.05)
    w.add_articulation(
        [
            w.add_joint_free(child=parent),
            w.add_joint_distance(parent=parent, child=child),
        ]
    )
    with test.assertRaises(NotImplementedError):
        check_supported_constraints(w.finalize(device=device))


def test_free_joint_limit_raises(test, device):
    """A limited FREE joint is refused."""
    model = fixtures.free_joint_limited_model(device=device)
    with test.assertRaisesRegex(
        NotImplementedError, "cannot enforce joint limits"
    ) as excinfo:
        SolverDrake(model, config=PARAMS)
    assert "FREE" in str(excinfo.exception)


def test_free_joint_position_target_is_rejected(test, device):
    """A nonzero position gain must not silently discard a FREE actuator."""
    model = fixtures.free_cube(device=device).newton_model
    model.joint_target_mode.fill_(int(newton.JointTargetMode.POSITION))
    model.joint_target_ke.fill_(150.0)
    with test.assertRaisesRegex(NotImplementedError, "scalar coordinates"):
        SolverDrake(model, config=PARAMS)
    model.joint_target_mode.fill_(int(newton.JointTargetMode.VELOCITY))
    check_supported_constraints(model)
    SolverDrake(model, config=PARAMS)


# ---------------------------------------------------------------------------
# Velocity limits DrakeWarp cannot enforce.
#
# `joint_velocity_limit` defaults to 1e6 rather than the +/-MAXVAL sentinel the
# position limits use, so these checks key on their own sentinel.
# ---------------------------------------------------------------------------


def _set_velocity_limit(model, value, dofs=None):
    """Write `value` into `joint_velocity_limit` (all or given dofs)."""
    vmax = model.joint_velocity_limit.numpy().copy()
    if dofs is None:
        vmax[:] = value
    else:
        vmax[list(dofs)] = value
    model.joint_velocity_limit.assign(vmax)
    return model


def test_free_joint_velocity_limit_raises(test, device):
    """A FREE joint velocity limit is refused, listing every dof.

    A FREE joint's `joint_qd` is in the joint parent frame while the solver's v
    is the COM twist in world axes, so a per-component bound is not the one
    authored.
    """
    scene = fixtures.free_cube(device=device, rigid_contact_max=16)
    _set_velocity_limit(scene.newton_model, 3.0)
    with test.assertRaisesRegex(
        NotImplementedError, "cannot enforce these joint velocity limits"
    ) as e:
        SolverDrake(scene.newton_model, config=PARAMS)
    message = str(e.exception)
    assert "FREE" in message
    assert "joint 0" in message
    for dof in range(6):
        assert f"dof {dof}" in message


def test_ball_joint_velocity_limit_raises(test, device):
    """A velocity limit on a BALL joint is refused."""
    model = fixtures.ball_joint_model(limit=None, device=device)
    _set_velocity_limit(model, 3.0)
    with test.assertRaisesRegex(
        NotImplementedError, "cannot enforce these joint velocity limits"
    ) as e:
        check_supported_constraints(model)
    assert "BALL" in str(e.exception)


def test_negative_velocity_limit_raises(test, device):
    """A negative velocity limit is refused.

    |v| ≤ v_max with v_max < 0 has an empty feasible set, so the two near-rigid
    penalties would pull the dof in opposite directions.
    """
    scene = fixtures.multi_joints(device=device, rigid_contact_max=32)
    _set_velocity_limit(scene.newton_model, -1.0, dofs=[0])
    with test.assertRaisesRegex(
        NotImplementedError, "negative joint_velocity_limit"
    ) as e:
        SolverDrake(scene.newton_model, config=PARAMS)
    assert "dof 0" in str(e.exception)


def test_zero_velocity_limit_constructs(test, device):
    """A zero velocity limit constructs; v_max = 0 locks the dof."""
    scene = fixtures.multi_joints(device=device, rigid_contact_max=32)
    _set_velocity_limit(scene.newton_model, 0.0, dofs=[0])
    check_supported_constraints(scene.newton_model)  # must not raise
    SolverDrake(scene.newton_model, config=DrakeParams(max_rigid_contacts=32))


def test_default_velocity_limit_constructs(test, device):
    """The default 1e6 velocity limit counts as unlimited.

    Including on a FREE joint.

    `add_joint_free` fills all six dofs with 1e6, so keying on the position
    sentinel (0.5e10) would refuse every model with a floating base.
    """
    scene = fixtures.free_cube(device=device, rigid_contact_max=16)
    assert np.all(scene.newton_model.joint_velocity_limit.numpy() == 1.0e6)
    check_supported_constraints(scene.newton_model)  # must not raise
    SolverDrake(scene.newton_model, config=PARAMS)


# ---------------------------------------------------------------------------
# Topology DrakeWarp cannot represent.
# ---------------------------------------------------------------------------


def test_a_body_no_tree_sweep_reaches_is_refused(test, device):
    """A model with no articulation is refused with a helpful message.

    The message names the unswept bodies and the fix.

    A maximal-coordinate asset finalizes to this shape; without the check the
    solver would build and step with every body frozen in place.
    """
    model = fixtures.unarticulated_model(device=device)
    assert int(model.articulation_count) == 0, (
        "fixture no longer lacks articulations"
    )
    with test.assertRaisesRegex(
        NotImplementedError, "generalized coordinates"
    ) as excinfo:
        SolverDrake(model, config=PARAMS)
    message = str(excinfo.exception)
    assert "body 0" in message and "body 1" in message
    assert "add_joint_free" in message and "add_articulation" in message


def test_an_articulated_model_is_not_mistaken_for_an_unswept_one(test, device):
    """A model with a standalone root joint constructs.

    `standalone_root_model` has a joint outside every articulation, but
    `articulation_start` covers its index, so the tree sweep reaches it.
    """
    model = fixtures.standalone_root_model(device=device)
    SolverDrake(model, config=PARAMS)  # must not raise


def test_unstateable_loop_closure_raises(test, device):
    """A D6 loop closure with no holonomic equivalent is refused.

    The message names both joints, the dof counts and the supported types.
    """
    model = fixtures.loop_closure_model(closure="d6", device=device)
    with test.assertRaisesRegex(
        NotImplementedError, "closing joint types are supported"
    ) as excinfo:
        SolverDrake(model, config=PARAMS)
    message = str(excinfo.exception)
    assert "joint 2" in message and "joint 1" in message
    # The dof counts distinguish this D6 from the two-angular-dof universal shape that is accepted.
    assert "D6 with 1 linear and 0 angular dofs" in message
    for supported in ("FIXED", "REVOLUTE", "BALL", "DISTANCE", "universal"):
        assert supported in message


def test_a_universal_closure_with_parallel_axes_is_refused(test, device):
    """A universal closure whose two axes are parallel is refused.

    The twist row is a_A · a_B with gradient a_B × a_A, which vanishes for
    parallel axes, so the row would be inert and the joint would act as a ball.
    """
    model = fixtures.loop_closure_model(
        closure="universal_parallel", device=device
    )
    with test.assertRaisesRegex(
        NotImplementedError, "closing joint types are supported"
    ) as excinfo:
        SolverDrake(model, config=PARAMS)
    assert "parallel axes" in str(excinfo.exception)


def test_unstateable_loop_closure_is_refused_before_any_buffer_is_built(
    test, device
):
    """`FreeMotion`, built first by `SolverDrake`, checks topology.

    A model that breaks the tree walk also breaks every index map derived from
    it.
    """
    model = fixtures.loop_closure_model(closure="d6", device=device)
    with test.assertRaisesRegex(
        NotImplementedError, "closing joint types are supported"
    ):
        FreeMotion(model)


def test_a_stateable_loop_closure_is_taken_out_of_the_tree(
    test, device, closure, field
):
    """A supported loop closure becomes a constraint row.

    It also leaves the articulation's joint range.

    Left in the tree it would claim a second 6-row strip of `J` for a body that
    already has one. The closure types remove different dof counts (FIXED 0,
    REVOLUTE 1, universal 2, BALL 3, DISTANCE 6), so each is checked.
    """
    model = fixtures.loop_closure_model(closure=closure, device=device)
    closures = loop_closure_joints(model)
    assert [(c.joint, c.owner, c.parent, c.child) for c in closures] == [
        (2, 1, 0, 1)
    ]
    assert interior_loop_joints(model) == []
    # Articulation 1 spans joints [1, 3) in the model; the tree view keeps only joint 1.
    assert model.articulation_start.numpy().tolist() == [0, 1, 3]
    first, joints = tree_articulation_joints(model)
    assert first.tolist() == [0, 1]
    assert joints.tolist() == [1, 1]

    solver = SolverDrake(model, config=PARAMS)
    assert solver.body_pair_constraints[field].rows() == 1
    assert solver.free_motion.joint_is_tree.numpy().tolist() == [1, 1, 0]


def test_standalone_root_has_no_loop_closure(test, device):
    """A standalone root joint is not classified as a loop closure.

    Its `joint_articulation` is -1, so that field cannot be the classifier.
    """
    model = fixtures.standalone_root_model(device=device)
    assert loop_closure_joints(model) == []
    assert int(model.joint_articulation.numpy()[1]) == -1


def test_standalone_root_constructs_and_simulates(test, device):
    """A standalone root constructs and its body falls with the articulated one.

    Both bodies are free, so both must fall the same distance.
    """
    model = fixtures.standalone_root_model(device=device)
    solver = SolverDrake(model, config=PARAMS)
    state_0, state_1 = model.state(), model.state()
    for _ in range(100):
        state_0.clear_forces()
        solver.step(state_0, state_1, model.control(), None, 0.005)
        state_0, state_1 = state_1, state_0
    wp.synchronize_device(device)

    z = state_0.body_q.numpy()[:, 2]
    np.testing.assert_allclose(z[0], z[1], rtol=1e-06, atol=1e-05)
    assert z[0] < -1.0  # Fell, rather than staying at the origin.


def test_in_tree_fixed_joint_constructs(test, device):
    """An in-tree FIXED joint is not classified as a loop closure.

    `pendulum_pd` anchors itself to the world this way.
    """
    model = fixtures.in_tree_fixed_model(device=device)
    assert loop_closure_joints(model) == []
    check_supported_topology(model)  # must not raise
    SolverDrake(model, config=PARAMS)


def test_rod_raises(test, device):
    """A ROD joint is refused by `check_supported_topology`."""
    scene = fixtures.free_cube(device=device, rigid_contact_max=16)
    model = scene.newton_model
    joint_type = model.joint_type.numpy()
    joint_type[0] = int(newton.JointType.ROD)
    model.joint_type.assign(joint_type)
    with test.assertRaisesRegex(NotImplementedError, "ROD"):
        check_supported_topology(model)


# ---------------------------------------------------------------------------
# Supported models pass both checks.
# ---------------------------------------------------------------------------


def test_working_fixtures_are_not_refused(test, device, fixture_name):
    """Supported fixtures pass both support checks.

    `multi_joints` carries FIXED world anchors and free boxes alongside a
    limited prismatic joint, so it exercises every near-miss at once.
    """
    scene = getattr(fixtures, fixture_name)(device=device)
    model = scene.newton_model
    check_supported_topology(model)
    check_supported_constraints(model)


devices = get_test_devices()

add_function_test(
    TestDrakeModelSupport,
    "test_ball_limit_raises",
    test_ball_limit_raises,
    devices=devices,
)
add_function_test(
    TestDrakeModelSupport,
    "test_ball_limit_lists_every_limited_dof",
    test_ball_limit_lists_every_limited_dof,
    devices=devices,
)
add_function_test(
    TestDrakeModelSupport,
    "test_unlimited_ball_constructs",
    test_unlimited_ball_constructs,
    devices=devices,
)
add_function_test(
    TestDrakeModelSupport,
    "test_distance_limit_raises",
    test_distance_limit_raises,
    devices=devices,
)
add_function_test(
    TestDrakeModelSupport,
    "test_unlimited_distance_constructs",
    test_unlimited_distance_constructs,
    devices=devices,
)
add_function_test(
    TestDrakeModelSupport,
    "test_default_distance_bounds_are_a_real_limit",
    test_default_distance_bounds_are_a_real_limit,
    devices=devices,
)
add_function_test(
    TestDrakeModelSupport,
    "test_free_joint_limit_raises",
    test_free_joint_limit_raises,
    devices=devices,
)
add_function_test(
    TestDrakeModelSupport,
    "test_free_joint_position_target_is_rejected",
    test_free_joint_position_target_is_rejected,
    devices=devices,
)
add_function_test(
    TestDrakeModelSupport,
    "test_free_joint_velocity_limit_raises",
    test_free_joint_velocity_limit_raises,
    devices=devices,
)
add_function_test(
    TestDrakeModelSupport,
    "test_ball_joint_velocity_limit_raises",
    test_ball_joint_velocity_limit_raises,
    devices=devices,
)
add_function_test(
    TestDrakeModelSupport,
    "test_negative_velocity_limit_raises",
    test_negative_velocity_limit_raises,
    devices=devices,
)
add_function_test(
    TestDrakeModelSupport,
    "test_zero_velocity_limit_constructs",
    test_zero_velocity_limit_constructs,
    devices=devices,
)
add_function_test(
    TestDrakeModelSupport,
    "test_default_velocity_limit_constructs",
    test_default_velocity_limit_constructs,
    devices=devices,
)
add_function_test(
    TestDrakeModelSupport,
    "test_a_body_no_tree_sweep_reaches_is_refused",
    test_a_body_no_tree_sweep_reaches_is_refused,
    devices=devices,
)
add_function_test(
    TestDrakeModelSupport,
    "test_an_articulated_model_is_not_mistaken_for_an_unswept_one",
    test_an_articulated_model_is_not_mistaken_for_an_unswept_one,
    devices=devices,
)
add_function_test(
    TestDrakeModelSupport,
    "test_unstateable_loop_closure_raises",
    test_unstateable_loop_closure_raises,
    devices=devices,
)
add_function_test(
    TestDrakeModelSupport,
    "test_a_universal_closure_with_parallel_axes_is_refused",
    test_a_universal_closure_with_parallel_axes_is_refused,
    devices=devices,
)
add_function_test(
    TestDrakeModelSupport,
    "test_unstateable_loop_closure_is_refused_before_any_buffer_is_built",
    test_unstateable_loop_closure_is_refused_before_any_buffer_is_built,
    devices=devices,
)
add_function_test(
    TestDrakeModelSupport,
    "test_a_stateable_loop_closure_is_taken_out_of_the_tree_fixed_weld",
    test_a_stateable_loop_closure_is_taken_out_of_the_tree,
    devices=devices,
    closure="fixed",
    field="weld",
)
add_function_test(
    TestDrakeModelSupport,
    "test_a_stateable_loop_closure_is_taken_out_of_the_tree_revolute_hinge",
    test_a_stateable_loop_closure_is_taken_out_of_the_tree,
    devices=devices,
    closure="revolute",
    field="hinge",
)
add_function_test(
    TestDrakeModelSupport,
    "test_a_stateable_loop_closure_is_taken_out_of_the_tree_ball_ball",
    test_a_stateable_loop_closure_is_taken_out_of_the_tree,
    devices=devices,
    closure="ball",
    field="ball",
)
add_function_test(
    TestDrakeModelSupport,
    "test_a_stateable_loop_closure_is_taken_out_of_the_tree_universal_universal",
    test_a_stateable_loop_closure_is_taken_out_of_the_tree,
    devices=devices,
    closure="universal",
    field="universal",
)
add_function_test(
    TestDrakeModelSupport,
    "test_a_stateable_loop_closure_is_taken_out_of_the_tree_distance_distance",
    test_a_stateable_loop_closure_is_taken_out_of_the_tree,
    devices=devices,
    closure="distance",
    field="distance",
)
add_function_test(
    TestDrakeModelSupport,
    "test_standalone_root_has_no_loop_closure",
    test_standalone_root_has_no_loop_closure,
    devices=devices,
)
add_function_test(
    TestDrakeModelSupport,
    "test_standalone_root_constructs_and_simulates",
    test_standalone_root_constructs_and_simulates,
    devices=devices,
)
add_function_test(
    TestDrakeModelSupport,
    "test_in_tree_fixed_joint_constructs",
    test_in_tree_fixed_joint_constructs,
    devices=devices,
)
add_function_test(
    TestDrakeModelSupport,
    "test_rod_raises",
    test_rod_raises,
    devices=devices,
)
add_function_test(
    TestDrakeModelSupport,
    "test_working_fixtures_are_not_refused_pendulum_pd",
    test_working_fixtures_are_not_refused,
    devices=devices,
    fixture_name="pendulum_pd",
)
add_function_test(
    TestDrakeModelSupport,
    "test_working_fixtures_are_not_refused_multi_joints",
    test_working_fixtures_are_not_refused,
    devices=devices,
    fixture_name="multi_joints",
)
add_function_test(
    TestDrakeModelSupport,
    "test_working_fixtures_are_not_refused_d6_pendulums",
    test_working_fixtures_are_not_refused,
    devices=devices,
    fixture_name="d6_pendulums",
)
add_function_test(
    TestDrakeModelSupport,
    "test_working_fixtures_are_not_refused_free_cube",
    test_working_fixtures_are_not_refused,
    devices=devices,
    fixture_name="free_cube",
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
