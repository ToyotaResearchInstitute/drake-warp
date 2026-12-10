"""CUDA-graph replay of `SolverDrake.step()` against eager stepping.

Each scene is rolled out twice from the same initial state: once by calling
collide and step in a Python loop, and once by capturing one collide + step +
state swap into a CUDA graph and replaying it, the way the examples run. The
two rollouts must agree bitwise. The collision pipeline runs in its
deterministic mode and the solver's reductions run in a fixed order, so a
replay that reads a stale buffer, bakes a host-side count into a launch or
skips the state swap shows up as a difference in `joint_q` / `joint_qd`.

Scenes: a pile of boxes (contact-heavy), the four-bar linkage closed by a
revolute and by a ball joint (holonomic constraints), a kinematic slab carrying
a box (prescribed motion) and a PD-driven pendulum pushed into its joint limit.
"""

from __future__ import annotations

import unittest

import newton
import numpy as np
import warp as wp
from newton.tests.utils.basics import build_boxes_fourbar

import fixtures
from drake_warp import SolverDrake
from unittest_utils import add_function_test, get_test_devices


class TestDrakeGraphCapture(unittest.TestCase):
    """See the module docstring."""


DT = 1.0 / 240.0
STEPS = 120
# The box pile's per-step cost on the CPU is highest while it falls and lands
# (steps 10-40), and CPU launches run serially, so only the CUDA variant can
# expose a scheduling-dependent order. The CPU variant covers the first 30
# steps: contacts from step 1 and the impact, where the pile's speed peaks at
# step 21. A host-side gate on the contact count (thresholds 690 and 703),
# read once at capture, first differs from eager stepping at step 23.
PILE_STEPS_CPU = 30

ShapeConfig = newton.ModelBuilder.ShapeConfig


def _rollout(
    model,
    pipeline,
    *,
    device,
    graph: bool,
    target_q: float | None = None,
    steps: int = STEPS,
):
    """Step a fresh solver `steps` times, eagerly or by graph replay.

    Returns the final `(joint_q, joint_qd)` as NumPy copies.
    """
    solver = SolverDrake(model)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    if target_q is not None:
        targets = control.joint_target_q.numpy()
        targets[:] = target_q
        control.joint_target_q.assign(targets)
    contacts = pipeline.contacts()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

    def one_step():
        state_0.clear_forces()
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT)

    if graph:
        with wp.ScopedCapture(device=device) as capture:
            one_step()
            state_0.assign(state_1)
        for _ in range(steps):
            wp.capture_launch(capture.graph)
    else:
        for _ in range(steps):
            one_step()
            state_0, state_1 = state_1, state_0
    wp.synchronize_device(device)
    return state_0.joint_q.numpy().copy(), state_0.joint_qd.numpy().copy()


def _assert_graph_matches_eager(
    model, pipeline, *, device, target_q=None, steps=STEPS
):
    """Roll out eagerly and by replay, compare, and return the eager result."""
    q_eager, qd_eager = _rollout(
        model,
        pipeline,
        device=device,
        graph=False,
        target_q=target_q,
        steps=steps,
    )
    q_graph, qd_graph = _rollout(
        model,
        pipeline,
        device=device,
        graph=True,
        target_q=target_q,
        steps=steps,
    )
    np.testing.assert_array_equal(q_graph, q_eager)
    np.testing.assert_array_equal(qd_graph, qd_eager)
    return q_eager, qd_eager


# ---------------------------------------------------------------------------
# Scenes
# ---------------------------------------------------------------------------


def _box_pile(device):
    """Twenty-four boxes in four jittered layers over a ground plane."""
    builder = newton.ModelBuilder()
    rng = np.random.default_rng(3)
    cfg = ShapeConfig(density=500.0, mu=0.6)
    for layer in range(4):
        for i in range(3):
            for j in range(2):
                x = 0.11 * i + 0.01 * rng.uniform(-1.0, 1.0)
                y = 0.11 * j + 0.01 * rng.uniform(-1.0, 1.0)
                pos = wp.vec3(x, y, 0.06 + 0.11 * layer)
                body = builder.add_body(
                    xform=wp.transform(pos, wp.quat_identity())
                )
                builder.add_shape_box(body, hx=0.05, hy=0.05, hz=0.05, cfg=cfg)
    builder.add_ground_plane()
    model = builder.finalize(device=device)
    return model, newton.CollisionPipeline(
        model, deterministic=wp.DeterministicMode.RUN_TO_RUN
    )


def _pile_steps(device):
    """Rollout length for the box pile: `STEPS` on CUDA, fewer on the CPU."""
    return STEPS if wp.get_device(device).is_cuda else PILE_STEPS_CPU


def _fourbar(device):
    """The four-bar on a free base, falling 0.3 m, first hinge spinning."""
    builder = build_boxes_fourbar(floatingbase=True, ground=True, z_offset=0.3)
    model = builder.finalize(device=device)
    # Spin the first hinge so the loop closure carries load while the linkage falls.
    qd = model.joint_qd.numpy()
    qd[int(model.joint_qd_start.numpy()[1])] = 2.0
    model.joint_qd.assign(qd)
    return model, newton.CollisionPipeline(
        model, deterministic=wp.DeterministicMode.RUN_TO_RUN
    )


SLAB_SPEED = 0.25


def _kinematic_slab(device):
    """A kinematic slab sliding at `SLAB_SPEED` under a box resting on it."""
    scene = fixtures.kinematic_platform(
        box_height=0.22 + 0.03, device=device, rigid_contact_max=64
    )
    model = scene.newton_model
    qd = model.joint_qd.numpy()
    qd[0] = SLAB_SPEED
    model.joint_qd.assign(qd)
    return model, newton.CollisionPipeline(
        model,
        rigid_contact_max=64,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
    )


HINGE_LIMIT = 1.2


def _limited_pendulum(device):
    """A PD pendulum limited to `+-HINGE_LIMIT`, above a ground."""
    builder = newton.ModelBuilder()
    anchor = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity())
    )
    builder.add_shape_box(
        anchor,
        hx=0.02,
        hy=0.02,
        hz=0.02,
        cfg=ShapeConfig(has_shape_collision=False),
    )
    arm = builder.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.75), wp.quat_identity())
    )
    builder.add_shape_box(
        arm, hx=0.02, hy=0.02, hz=0.25, cfg=ShapeConfig(density=1000.0)
    )
    j_anchor = builder.add_joint_fixed(
        parent=-1,
        child=anchor,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
    )
    j_hinge = builder.add_joint_revolute(
        parent=anchor,
        child=arm,
        axis=wp.vec3(1.0, 0.0, 0.0),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.25), wp.quat_identity()),
        limit_lower=-HINGE_LIMIT,
        limit_upper=HINGE_LIMIT,
        limit_ke=1000.0,
        limit_kd=10.0,
        target_ke=60.0,
        target_kd=8.0,
        actuator_mode=newton.JointTargetMode.POSITION,
    )
    builder.add_articulation([j_anchor, j_hinge], label="limited_pendulum")
    builder.add_ground_plane()
    model = builder.finalize(device=device)
    return model, newton.CollisionPipeline(
        model, deterministic=wp.DeterministicMode.RUN_TO_RUN
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_graph_matches_eager_on_box_pile(test, device):
    """Graph replay on a 24-box pile matches eager stepping bitwise.

    Several hundred contacts fall into a few hundred patches, so the pair order
    within a patch, and every per-patch sum, must come from the sorted pair
    scatter rather than from launch scheduling.
    """
    model, pipeline = _box_pile(device)
    q, _qd = _assert_graph_matches_eager(
        model, pipeline, device=device, steps=_pile_steps(device)
    )
    # The pile has fallen: the bottom layer rests on the ground and every layer
    # above it closed the gap it started with.
    z = q[2::7]
    assert z.min() > 0.04
    assert z[:6].max() < 0.06
    assert z.max() < 0.37


def test_step_is_reproducible_on_box_pile(test, device):
    """Two eager rollouts of the 24-box pile match bitwise.

    The collision pipeline is deterministic here, so any difference comes from
    the solve.
    """
    model, pipeline = _box_pile(device)
    steps = _pile_steps(device)
    q_first, qd_first = _rollout(
        model, pipeline, device=device, graph=False, steps=steps
    )
    q_second, qd_second = _rollout(
        model, pipeline, device=device, graph=False, steps=steps
    )
    np.testing.assert_array_equal(q_second, q_first)
    np.testing.assert_array_equal(qd_second, qd_first)


def _check_fourbar(test, device):
    """Assert graph replay on the four-bar matches eager bitwise."""
    model, pipeline = _fourbar(device)
    q, _qd = _assert_graph_matches_eager(model, pipeline, device=device)
    # The linkage fell to the ground and its hinges turned, so the closure was loaded.
    q_start = model.joint_q.numpy()
    assert q_start[2] - q[2] > 0.25
    hinge_dofs = model.joint_q_start.numpy()[1:4]
    assert np.abs(q[hinge_dofs] - q_start[hinge_dofs]).max() > 0.05


def test_graph_matches_eager_on_fourbar(test, device):
    """Graph replay on the four-bar matches eager stepping bitwise."""
    _check_fourbar(test, device)


def test_graph_matches_eager_on_kinematic_slab(test, device):
    """Graph replay on a kinematic slab matches eager stepping bitwise."""
    model, pipeline = _kinematic_slab(device)
    q, qd = _assert_graph_matches_eager(model, pipeline, device=device)
    # The slab kept its prescribed velocity and friction brought the box up to it.
    np.testing.assert_allclose(qd[0], SLAB_SPEED, rtol=1e-6, atol=0.0)
    np.testing.assert_allclose(qd[6], SLAB_SPEED, rtol=0.0, atol=0.02)
    assert q[7] > 0.5 * SLAB_SPEED * STEPS * DT


def test_graph_matches_eager_on_limited_pendulum(test, device):
    """Graph replay on a limited pendulum matches eager bitwise.

    The pendulum is driven into its joint limit.
    """
    model, pipeline = _limited_pendulum(device)
    # A target far past the limit, so the limit constraint is what holds the arm.
    q, qd = _assert_graph_matches_eager(
        model, pipeline, device=device, target_q=3.0
    )
    np.testing.assert_allclose(q[0], HINGE_LIMIT, rtol=0.0, atol=0.01)
    assert abs(qd[0]) < 0.05


devices = get_test_devices()

for _name, _fn in (
    (
        "test_graph_matches_eager_on_box_pile",
        test_graph_matches_eager_on_box_pile,
    ),
    (
        "test_step_is_reproducible_on_box_pile",
        test_step_is_reproducible_on_box_pile,
    ),
    (
        "test_graph_matches_eager_on_fourbar",
        test_graph_matches_eager_on_fourbar,
    ),
    (
        "test_graph_matches_eager_on_kinematic_slab",
        test_graph_matches_eager_on_kinematic_slab,
    ),
    (
        "test_graph_matches_eager_on_limited_pendulum",
        test_graph_matches_eager_on_limited_pendulum,
    ),
):
    add_function_test(TestDrakeGraphCapture, _name, _fn, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
