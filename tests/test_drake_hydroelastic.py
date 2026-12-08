"""Hydroelastic contacts under `SolverDrake`.

A box lands on a hydroelastic slab through Newton's SDF hydroelastic pipeline
with contact reduction. Those contacts carry a per-contact stiffness in
`rigid_contact_stiffness`: Newton writes `k = area * p / depth` per face and
`|agg_force| / total_depth` per reduced contact, so `k * depth` is the contact's
hydroelastic force [N]. The patch kernels use `k` unchanged, so at rest the
forces `k_i * depth_i` sum to the weight and the penetration scales as 1/kh,
with kh the hydroelastic modulus.

Faces reported at zero or positive depth, inside the gap band, carry
`margin_contact_area * kh_eff` instead (5e7 N/m at the default `kh`, a thousand
times a penetrating face) and act only through the implicit -h k_s v_n term of
the contact law (`constraints/contact/__init__.py`).
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import newton
import numpy as np
import warp as wp
from newton.geometry import HydroelasticSDF

from drake_warp import SolverDrake
from drake_warp.params import DrakeParams
from unittest_utils import add_function_test, get_cuda_test_devices


class TestDrakeHydroelastic(unittest.TestCase):
    """See the module docstring."""


DT = 1.0 / 240.0
STEPS = 600
HALF = 0.05
SLAB_HZ = 0.025
SLAB_TOP = 2.0 * SLAB_HZ
REST_Z = SLAB_TOP + HALF
DROP = 0.01
GAP = 0.01
GRAVITY = 9.81
RIGID_CONTACT_MAX = 200
# Hydroelastic surfaces are sampled SDFs, so the geometric surface sits a few
# microns from the analytic box face; height bounds get this slack.
SURFACE_TOLERANCE = 1.0e-5

ShapeConfig = newton.ModelBuilder.ShapeConfig


def _scene(
    device,
    *,
    kh: float = 1.0e10,
    reduce_contacts: bool = True,
    contact_max: int = RIGID_CONTACT_MAX,
):
    """A box `DROP` m above a static hydroelastic slab.

    Returns `(model, pipeline)`.
    """
    builder = newton.ModelBuilder()
    cfg = ShapeConfig(
        density=1000.0,
        mu=0.5,
        is_hydroelastic=True,
        sdf_max_resolution=32,
        sdf_narrow_band_range=(-GAP, GAP),
        gap=GAP,
        kh=kh,
    )
    builder.add_shape_box(
        -1,
        hx=0.4,
        hy=0.4,
        hz=SLAB_HZ,
        xform=wp.transform(wp.vec3(0.0, 0.0, SLAB_HZ), wp.quat_identity()),
        cfg=cfg,
    )
    body = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, REST_Z + DROP), wp.quat_identity())
    )
    builder.add_shape_box(body, hx=HALF, hy=HALF, hz=HALF, cfg=cfg)
    model = builder.finalize(device=device)
    pipeline = newton.CollisionPipeline(
        model,
        rigid_contact_max=contact_max,
        broad_phase="explicit",
        sdf_hydroelastic_config=HydroelasticSDF.Config(
            reduce_contacts=reduce_contacts, anchor_contact=reduce_contacts
        ),
    )
    return model, pipeline


def _solver(model, *, contact_max: int = RIGID_CONTACT_MAX) -> SolverDrake:
    """Construct a solver with the given per-world contact budget."""
    return SolverDrake(
        model, config=DrakeParams(max_rigid_contacts=contact_max)
    )


def _rollout(
    model,
    pipeline,
    solver,
    device,
    steps: int = STEPS,
    freeze_after: int | None = None,
):
    """Step the box onto the slab; return per-step height, energy, spin.

    With `freeze_after`, collision detection stops after that many steps and
    the solver keeps integrating the last contact set. Witness points are
    body-local, so the frozen contacts follow the box and their depths are
    re-evaluated from its pose every step.
    """
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    contacts = pipeline.contacts()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    mass = float(model.body_mass.numpy()[0])
    inertia = model.body_inertia.numpy()[0]

    z = np.empty(steps)
    kinetic = np.empty(steps)
    omega = np.empty((steps, 3))
    for step in range(steps):
        state_0.clear_forces()
        if freeze_after is None or step < freeze_after:
            pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT)
        state_0, state_1 = state_1, state_0
        q = state_0.joint_q.numpy()
        qd = state_0.joint_qd.numpy()
        v, w = qd[:3], qd[3:6]
        z[step] = q[2]
        kinetic[step] = 0.5 * mass * v @ v + 0.5 * w @ inertia @ w
        omega[step] = w
    wp.synchronize_device(device)
    assert np.isfinite(state_0.joint_q.numpy()).all()
    assert np.isfinite(state_0.joint_qd.numpy()).all()
    return SimpleNamespace(
        z=z,
        kinetic=kinetic,
        omega=omega,
        mass=mass,
        contacts=contacts,
        contact_count=int(contacts.rigid_contact_count.numpy()[0]),
        penetration=REST_Z - float(z[-1]),
    )


def _active_pairs(solver) -> np.ndarray:
    """Indices of world 0's live contact pairs in `[env, pair]` arrays."""
    start = solver.contact.patch_pair_start.numpy()[0]
    count = solver.contact.patch_pair_count_eff.numpy()[0]
    return np.concatenate(
        [
            np.arange(s, s + c)
            for s, c in zip(start, count, strict=True)
            if c > 0
        ]
    )


def _normal_force(solver, pairs: np.ndarray) -> float:
    """Total normal force [N] on the given pairs over the last step."""
    gamma = solver.last_solve_result.pair_gamma_W.numpy()[0, pairs].astype(
        np.float64
    )
    normal = solver.contact.pair_nhat_AB_W.numpy()[0, pairs].astype(np.float64)
    return float((gamma * normal).sum() / DT)


def test_box_settles_on_hydroelastic_slab(test, device):
    """A dropped box settles on the slab surface without hopping."""
    model, pipeline = _scene(device)
    result = _rollout(model, pipeline, _solver(model), device)
    # The pair went through the hydroelastic narrow phase.
    assert int(pipeline.narrow_phase.shape_pairs_sdf_sdf_count.numpy()[0]) == 1

    touch = int(np.argmax(result.z <= REST_Z + SURFACE_TOLERANCE))
    assert 0 < touch < STEPS // 2
    ke_touch = result.kinetic[touch]
    assert ke_touch > 1.0e-3

    # The box never climbs above its first-contact height by more than 0.5 mm
    # (1% of its half extent), and its kinetic energy never grows by more than
    # 1% of the impact energy from one step to the next.
    assert result.z[touch:].max() <= result.z[touch] + 5.0e-4
    assert np.diff(result.kinetic[touch:]).max() <= 1.0e-2 * ke_touch
    # The impact is absorbed within 30 steps (1/8 s).
    assert result.kinetic[touch + 30 :].max() <= 2.0e-3 * ke_touch

    # At the default kh the box comes to rest at the slab surface.
    assert abs(result.penetration) <= SURFACE_TOLERANCE, result.penetration


def test_hydroelastic_forces_balance_the_weight(test, device):
    """Newton's face forces `k * depth` sum to the resting weight.

    They also match the solver's normal force.

    Every face of the unreduced contact set is exported, so the sum of
    `k_i * depth_i` over the penetrating faces equals `m g` at rest only if
    the solver applies the exported stiffness unchanged.
    """
    contact_max = 4000
    model, pipeline = _scene(
        device, reduce_contacts=False, contact_max=contact_max
    )
    solver = _solver(model, contact_max=contact_max)
    result = _rollout(model, pipeline, solver, device)
    assert 0 < result.contact_count < contact_max

    pairs = _active_pairs(solver)
    source = solver.contact.pair_source_contact.numpy()[0, pairs]
    assert (source >= 0).all()
    k_newton = result.contacts.rigid_contact_stiffness.numpy()[source]
    assert (k_newton > 0.0).all()
    np.testing.assert_array_equal(
        solver.contact.pair_stiffness.numpy()[0, pairs], k_newton
    )

    # Faces reported inside the gap band but not penetrating carry no force at rest.
    depth = -solver.contact.pair_phi0.numpy()[0, pairs].astype(np.float64)
    penetrating = depth > 0.0
    assert penetrating.sum() > 0

    weight = result.mass * GRAVITY
    np.testing.assert_allclose(
        (k_newton.astype(np.float64) * depth)[penetrating].sum(),
        weight,
        rtol=0.05,
    )
    np.testing.assert_allclose(_normal_force(solver, pairs), weight, rtol=0.05)


def test_stiff_impact_stays_at_the_surface(test, device):
    """Thousands of stiff gap-band faces stop the box at the surface.

    The unreduced contact set brings about 2700 faces of 5e7 N/m each into the
    solve of the impact step, and the constraint impulse of an early Newton
    iterate exceeds the box's momentum by six orders of magnitude. A stop test
    scaled by that impulse would accept the iterate and let the box sink into
    the slab; a converged solve leaves the box at the surface.
    """
    contact_max = 4000
    model, pipeline = _scene(
        device, reduce_contacts=False, contact_max=contact_max
    )
    solver = _solver(model, contact_max=contact_max)
    result = _rollout(model, pipeline, solver, device, steps=40)
    assert result.contact_count > 0
    assert result.z.min() >= REST_Z - SURFACE_TOLERANCE, REST_Z - result.z.min()


def test_kh_sets_resting_penetration(test, device):
    """Resting penetration shrinks as `kh` grows.

    The solver applies the exported stiffness unchanged.
    """
    penetration = {}
    for kh in (1.0e6, 1.0e8):
        model, pipeline = _scene(device, kh=kh)
        penetration[kh] = _rollout(
            model, pipeline, _solver(model), device, steps=240
        ).penetration

    # A hundredfold stiffer material sinks about a hundredfold less.
    assert penetration[1.0e6] > 1.0e-3, penetration
    assert penetration[1.0e8] < 5.0e-2 * penetration[1.0e6], penetration


def test_frozen_reduced_contacts_leave_the_box_at_rest(test, device):
    """The box comes to angular rest on a frozen reduced contact set.

    Contact detection runs for the first half of the rollout and the solver
    then keeps integrating the last reduced set, so the box must settle on
    those fixed springs.
    """
    model, pipeline = _scene(device)
    result = _rollout(
        model, pipeline, _solver(model), device, freeze_after=STEPS // 2
    )
    assert result.contact_count > 0
    spin = np.sqrt((result.omega[-STEPS // 4 :] ** 2).sum(axis=1).mean())
    assert spin < 1.0e-3, spin


# Newton builds mesh SDFs only on CUDA devices.
devices = get_cuda_test_devices()

for _name, _fn in (
    (
        "test_box_settles_on_hydroelastic_slab",
        test_box_settles_on_hydroelastic_slab,
    ),
    (
        "test_hydroelastic_forces_balance_the_weight",
        test_hydroelastic_forces_balance_the_weight,
    ),
    (
        "test_stiff_impact_stays_at_the_surface",
        test_stiff_impact_stays_at_the_surface,
    ),
    ("test_kh_sets_resting_penetration", test_kh_sets_resting_penetration),
    (
        "test_frozen_reduced_contacts_leave_the_box_at_rest",
        test_frozen_reduced_contacts_leave_the_box_at_rest,
    ),
):
    add_function_test(TestDrakeHydroelastic, _name, _fn, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
