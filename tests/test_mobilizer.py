"""Mobilizer kinematics and forces: D6 bias acceleration and the ball joint.

The ball cases check the body velocity and the joint force on each of its axes.
The D6 case checks the bias acceleration of a multi-axis mobilizer.

A D6's angular axes are stacked: axis i is expressed after the rotations of the
axes inboard of it, so those columns of the motion subspace vary in the joint
frame F and the mobilizer carries the bias acceleration

    A_FM_F = Σ_i (ω_<i × a_i) v_i,

where a_i is axis i, v_i its rate and ω_<i the angular velocity contributed by
the axes inboard of it. The term vanishes when at most one axis of the joint
turns, so only a joint with two or more axes moving at once exercises it.

An error in this term enters the Coriolis part of the free-motion residual,
which does no work and carries no momentum. `fixtures.d6_tumbling` has no
gravity, contact, actuation or limits, so its momentum and kinetic energy
must be conserved.
"""

from __future__ import annotations

import unittest
from dataclasses import replace

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import SolverDrake
from drake_warp.params import DrakeParams
from unittest_utils import add_function_test, get_test_devices


class TestDrakeMobilizer(unittest.TestCase):
    """See the module docstring."""


DT = 0.001
STEPS = 800

# Semi-implicit integration drifts these invariants first order in dt, well
# under 1% over the 0.8 s run. Omitting the D6 bias term is a modelling error
# that moves them by tens of percent independent of dt.
TOL = 1.0e-2


def _invariants(model, state):
    """Return linear momentum, angular momentum about Wo, and energy.

    `body_qd` is `[linear(3); angular(3)]` at the body COM in world axes, so the
    linear part is already the COM velocity and no reference shift is needed.
    """
    body_q = state.body_q.numpy()
    body_qd = state.body_qd.numpy()
    mass = model.body_mass.numpy()
    inertia = model.body_inertia.numpy()
    com = model.body_com.numpy()

    p = np.zeros(3)
    L = np.zeros(3)
    ke = 0.0
    for b in range(model.body_count):
        v, w = body_qd[b, :3], body_qd[b, 3:]
        R = np.array(wp.quat_to_matrix(wp.quat(*body_q[b, 3:7]))).reshape(3, 3)
        I_w = R @ inertia[b] @ R.T
        r_com = body_q[b, :3] + R @ com[b]
        p += mass[b] * v
        L += np.cross(r_com, mass[b] * v) + I_w @ w
        ke += 0.5 * mass[b] * float(v @ v) + 0.5 * float(w @ (I_w @ w))
    return p, L, ke


def test_multi_axis_d6_conserves_momentum_and_energy(test, device):
    """A 3-axis D6 with all axes turning conserves momentum, energy.

    Every D6 axis is given a rate so the stacked-axis bias term is nonzero from
    the first step.
    """
    loaded = fixtures.d6_tumbling(device=device)
    model, state, control = (
        loaded.newton_model,
        loaded.newton_state,
        loaded.newton_control,
    )

    qd = np.zeros(model.joint_dof_count, dtype=np.float32)
    qd[:6] = [0.3, -0.2, 0.1, 1.5, -1.0, 2.0]  # free base: linear, then angular
    qd[6:9] = [2.0, -3.0, 1.5]  # all three D6 axes at once
    state.joint_qd.assign(qd)

    solver = SolverDrake(
        model, config=replace(DrakeParams(), max_rigid_contacts=8)
    )
    state_0, state_1 = state, model.state()

    # Take one step first so the baseline is read from a state whose body_q and
    # body_qd the solver has written; the fixture only sets joint coordinates.
    solver.step(state_0, state_1, control, None, DT)
    state_0, state_1 = state_1, state_0
    wp.synchronize_device(device)
    p0, L0, ke0 = _invariants(model, state_0)

    for _ in range(STEPS):
        solver.step(state_0, state_1, control, None, DT)
        state_0, state_1 = state_1, state_0
    wp.synchronize_device(device)
    p1, L1, ke1 = _invariants(model, state_0)

    assert np.linalg.norm(p1 - p0) < TOL * np.linalg.norm(p0)
    assert np.linalg.norm(L1 - L0) < TOL * np.linalg.norm(L0)
    assert abs(ke1 - ke0) < TOL * ke0


def _ball_step(device, *, joint_q, joint_qd, joint_f=None):
    """Step a free-standing ball joint once.

    Returns the model, the output state, and Newton's FK body velocity of the
    initial pose, which the solver should reproduce when no torque acts.
    """
    model = fixtures.ball_joint_model(device=device)
    state, output = model.state(), model.state()
    state.joint_q.assign(joint_q)
    state.joint_qd.assign(joint_qd)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    reference = state.body_qd.numpy()[0].copy()
    control = model.control()
    if joint_f is not None:
        control.joint_f.assign(joint_f)
    solver = SolverDrake(model)
    solver.reset(state, flags=newton.StateFlags.NONE)
    solver.step(state, output, control, None, DT)
    return model, output, reference


def test_ball_body_velocity_follows_all_three_rates(test, device):
    """A ball turning about three axes gives the body Newton's FK velocity.

    The sphere's inertia is isotropic and the joint sits at its COM, so no
    torque acts and the angular velocity cannot change in one step. The
    orientation is a general rotation, so the three joint axes are not the
    world axes and a wrong axis for any rate shows up in the body velocity.
    """
    angle = 0.7
    axis = np.array([1.0, 2.0, -0.5])
    axis /= np.linalg.norm(axis)
    quat = [*(np.sin(angle / 2) * axis), np.cos(angle / 2)]
    qd = [0.3, -0.5, 0.8]
    _model, output, reference = _ball_step(device, joint_q=quat, joint_qd=qd)

    assert np.linalg.norm(reference[3:6]) > 0.5
    np.testing.assert_allclose(
        output.body_qd.numpy()[0], reference, rtol=1e-3, atol=1e-4
    )
    np.testing.assert_allclose(
        output.joint_qd.numpy(), qd, rtol=1e-3, atol=1e-4
    )


def test_ball_joint_force_acts_on_each_axis(test, device):
    """A joint force on the second and third ball axes accelerates them.

    From rest at the identity orientation each DOF turns about its own axis, so
    one step of `joint_f` gives Δω = h τ / I on every axis, with I the
    sphere's isotropic inertia.
    """
    torque = [0.0, 0.5, -0.7]
    model, output, _reference = _ball_step(
        device,
        joint_q=[0.0, 0.0, 0.0, 1.0],
        joint_qd=[0.0, 0.0, 0.0],
        joint_f=torque,
    )
    inertia = float(model.body_inertia.numpy()[0][0, 0])
    np.testing.assert_allclose(
        output.joint_qd.numpy(),
        np.array(torque) * DT / inertia,
        rtol=1e-4,
        atol=1e-6,
    )


def test_a_d6_with_three_translations_reaches_newtons_pose(test, device):
    """A world-anchored D6 with three sliding axes puts the body where FK does.

    There is no gravity and no velocity, so one step leaves the coordinates
    alone and the body pose is the joint's across-transform: the three
    translations add along their own axes. The coordinates are all different
    and nonzero so a wrong sign on any one of them moves the body.
    """
    w = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    link = w.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.02))
    w.add_shape_sphere(link, radius=0.05)
    cfg = newton.ModelBuilder.JointDofConfig
    joint = w.add_joint_d6(
        parent=-1,
        child=link,
        parent_xform=wp.transform(wp.vec3(0.1, 0.2, 0.3), wp.quat_identity()),
        linear_axes=[
            cfg(axis=(1.0, 0.0, 0.0)),
            cfg(axis=(0.0, 1.0, 0.0)),
            cfg(axis=(0.0, 0.0, 1.0)),
        ],
    )
    w.add_articulation([joint])
    model = w.finalize(device=device)

    state, output = model.state(), model.state()
    q = np.array([0.3, -0.2, 0.5], dtype=np.float32)
    state.joint_q.assign(q)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    reference = state.body_q.numpy()[0].copy()
    np.testing.assert_allclose(
        reference[:3], [0.4, 0.0, 0.8], rtol=1e-6, atol=1e-6
    )

    solver = SolverDrake(model)
    solver.reset(state, flags=newton.StateFlags.NONE)
    solver.step(state, output, model.control(), None, DT)
    np.testing.assert_allclose(
        output.body_q.numpy()[0], reference, rtol=1e-4, atol=1e-5
    )


devices = get_test_devices()

add_function_test(
    TestDrakeMobilizer,
    "test_multi_axis_d6_conserves_momentum_and_energy",
    test_multi_axis_d6_conserves_momentum_and_energy,
    devices=devices,
)
add_function_test(
    TestDrakeMobilizer,
    "test_ball_body_velocity_follows_all_three_rates",
    test_ball_body_velocity_follows_all_three_rates,
    devices=devices,
)
add_function_test(
    TestDrakeMobilizer,
    "test_ball_joint_force_acts_on_each_axis",
    test_ball_joint_force_acts_on_each_axis,
    devices=devices,
)


add_function_test(
    TestDrakeMobilizer,
    "test_a_d6_with_three_translations_reaches_newtons_pose",
    test_a_d6_with_three_translations_reaches_newtons_pose,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
