"""The `joint_external_f` observable: the load transmitted through a joint.

A horizontal pendulum of mass m with its COM at distance L from a hinge
about x carries the gravity torque -m g L about the hinge. Whatever holds
it still, M (v - v_n) / h ≈ 0, so the observable reports the load from
everything except the joint's own drive and friction:

- held by its PD drive or by joint dry friction: f_ext = -m g L;
- resting on its joint limit, which is a load from outside the joint:
  f_ext ≈ 0.

A free body in free fall reports f_ext = m g_z on its vertical DOF, with or
without an applied `joint_f`, which f_ext excludes.
"""

from __future__ import annotations

import unittest

import newton
import numpy as np
import warp as wp

from drake_warp import DrakeParams, SolverDrake
from unittest_utils import add_function_test, get_test_devices


class TestJointExternalForce(unittest.TestCase):
    """See the module docstring."""


MASS = 0.8  # [kg]
ARM = 0.3  # COM distance from the hinge, L [m]
G = 9.81  # [m/s²]
DT = 1.0 / 200.0
KIND = SolverDrake.ObservableKind.JOINT_EXTERNAL_F
PARAMS = DrakeParams(max_rigid_contacts=8)


def _pendulum(
    *,
    drive: bool = False,
    friction: float = 0.0,
    limit: bool = False,
    num_worlds: int = 1,
    device=None,
) -> newton.Model:
    """A box on a hinge about x, its COM at +y·L, horizontal at q = 0."""
    w = newton.ModelBuilder(gravity=(0.0, 0.0, -G))
    body = w.add_link()
    w.add_shape_box(
        body,
        xform=wp.transform(wp.vec3(0.0, ARM, 0.0), wp.quat_identity()),
        hx=0.02,
        hy=0.02,
        hz=0.02,
        cfg=newton.ModelBuilder.ShapeConfig(
            density=MASS / 0.04**3, has_shape_collision=False
        ),
    )
    kwargs = {}
    if drive:
        kwargs.update(
            target_ke=5.0e4,
            target_kd=500.0,
            actuator_mode=newton.JointTargetMode.POSITION,
        )
    if limit:
        kwargs.update(limit_lower=0.0, limit_upper=1.0)
    joint = w.add_joint_revolute(
        parent=-1,
        child=body,
        axis=wp.vec3(1.0, 0.0, 0.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        friction=friction,
        **kwargs,
    )
    w.add_articulation([joint])
    scene = newton.ModelBuilder(gravity=(0.0, 0.0, -G))
    scene.replicate(w, num_worlds)
    return scene.finalize(device=device)


def _settle(model, steps, *, joint_f=None, graph=False):
    """Step from rest and return the last step's `joint_external_f`."""
    solver = SolverDrake(model, config=PARAMS)
    observables = solver.observables({KIND})
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    if joint_f is not None:
        control.joint_f.assign(np.asarray(joint_f, dtype=np.float32))
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

    def step(a, b):
        solver.step(a, b, control, None, DT, observables=observables)

    if graph:
        with wp.ScopedCapture(device=model.device) as capture:
            step(state_0, state_1)
            step(state_1, state_0)
        for _ in range(steps // 2):
            wp.capture_launch(capture.graph)
    else:
        for _ in range(steps):
            step(state_0, state_1)
            state_0, state_1 = state_1, state_0
    return observables.joint_external_f.numpy(), state_0.joint_q.numpy()


def test_a_driven_joint_reports_the_gravity_torque(test, device):
    """The drive's holding torque is internal, so f_ext = -m g L."""
    model = _pendulum(drive=True, device=device)
    f_ext, q = _settle(model, 400)
    test.assertLess(abs(q[0]), 1e-3)
    np.testing.assert_allclose(
        f_ext[0], -MASS * G * ARM * np.cos(q[0]), rtol=1e-3
    )


def test_a_joint_in_stiction_reports_the_gravity_torque(test, device):
    """Joint friction holding the load is internal too."""
    model = _pendulum(friction=2.0 * MASS * G * ARM, device=device)
    f_ext, q = _settle(model, 200)
    test.assertLess(abs(q[0]), 1e-3, "friction should hold the pendulum")
    np.testing.assert_allclose(
        f_ext[0], -MASS * G * ARM * np.cos(q[0]), rtol=1e-3
    )


def test_a_joint_on_its_limit_reports_no_load(test, device):
    """The limit reacts the gravity torque from outside the joint."""
    model = _pendulum(limit=True, device=device)
    f_ext, q = _settle(model, 400)
    test.assertLess(abs(q[0]), 1e-3, "the pendulum should rest on its limit")
    np.testing.assert_allclose(f_ext[0], 0.0, atol=1e-3 * MASS * G * ARM)


def test_a_free_body_reports_its_weight_without_applied_force(test, device):
    """A falling free body reports m g_z; an applied `joint_f` is excluded."""
    w = newton.ModelBuilder(gravity=(0.0, 0.0, -G))
    body = w.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity())
    )
    w.add_shape_sphere(
        body,
        radius=0.05,
        cfg=newton.ModelBuilder.ShapeConfig(
            density=MASS / (4.0 / 3.0 * np.pi * 0.05**3),
            has_shape_collision=False,
        ),
    )
    model = w.finalize(device=device)
    m = float(model.body_mass.numpy()[0])
    for push in (0.0, 0.5 * m * G):
        joint_f = np.zeros(model.joint_dof_count)
        joint_f[2] = push
        f_ext, _ = _settle(model, 5, joint_f=joint_f)
        np.testing.assert_allclose(f_ext[2], -m * G, rtol=1e-4)
        np.testing.assert_allclose(f_ext[[0, 1, 3, 4, 5]], 0.0, atol=1e-4)


def test_replicated_worlds_and_graph_replay(test, device):
    """Every world reports the same load, also when replayed in a graph."""
    model = _pendulum(drive=True, num_worlds=3, device=device)
    f_ext, _ = _settle(model, 400)
    np.testing.assert_allclose(f_ext, f_ext[0], rtol=1e-6)
    if wp.get_device(device).is_cuda:
        replayed, _ = _settle(model, 400, graph=True)
        np.testing.assert_allclose(replayed, f_ext, rtol=1e-5, atol=1e-6)


devices = get_test_devices()
for _name in [
    "test_a_driven_joint_reports_the_gravity_torque",
    "test_a_joint_in_stiction_reports_the_gravity_torque",
    "test_a_joint_on_its_limit_reports_no_load",
    "test_a_free_body_reports_its_weight_without_applied_force",
    "test_replicated_worlds_and_graph_replay",
]:
    add_function_test(
        TestJointExternalForce, _name, globals()[_name], devices=devices
    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
