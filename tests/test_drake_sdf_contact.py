"""Resting contact through Newton's SDF mesh path under `SolverDrake`.

A mesh box carrying a volume SDF lands on a static mesh slab that carries one
too, so the collision pipeline routes the pair through its SDF mesh-mesh
narrow phase rather than the primitive or mesh-plane paths. The solver reads
those contacts like any other: compliant Hunt and Crossley with the global
`contact_stiffness`, so at rest the elastic normal forces `k * depth_i` sum
to the weight. Every depth is non-negative, so the deepest contact (the
box's penetration) is at most `m g / contact_stiffness`.

The mesh-plane variant checks the same bound on the vertex-based mesh-plane
path, which is what a mesh dropped on `add_ground_plane()` uses.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import newton
import numpy as np
import warp as wp

from drake_warp import SolverDrake
from drake_warp.params import DrakeParams
from unittest_utils import add_function_test, get_cuda_test_devices


class TestDrakeSdfContact(unittest.TestCase):
    """See the module docstring."""


DT = 1.0 / 240.0
STEPS = 480
HALF = 0.05
SLAB_HZ = 0.025
GAP = 0.01
GRAVITY = 9.81
CONTACT_STIFFNESS = DrakeParams().contact_stiffness
RIGID_CONTACT_MAX = 256

ShapeConfig = newton.ModelBuilder.ShapeConfig


def _mesh_box(hx: float, hy: float, hz: float, device) -> newton.Mesh:
    """Build a box mesh with a volume SDF padded by the contact gap."""
    mesh = newton.Mesh.create_box(
        hx,
        hy,
        hz,
        duplicate_vertices=False,
        compute_normals=False,
        compute_uvs=False,
        compute_inertia=False,
    )
    mesh.build_sdf(
        max_resolution=32,
        narrow_band_range=(-GAP, GAP),
        margin=GAP,
        device=device,
    )
    return mesh


def _dropped_mesh_box(
    builder: newton.ModelBuilder, device, *, rest_z: float
) -> None:
    """Add the free mesh box 2 cm above rest, yawed off the axes."""
    xform = wp.transform(
        wp.vec3(0.0, 0.0, rest_z + 0.02),
        wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.3),
    )
    body = builder.add_body(xform=xform)
    builder.add_shape_mesh(
        body, mesh=_mesh_box(HALF, HALF, HALF, device), cfg=_shape_cfg()
    )


def _shape_cfg() -> ShapeConfig:
    return ShapeConfig(density=1000.0, mu=0.5, gap=GAP, margin=0.0)


def _pipeline(model):
    """Return a collision pipeline whose contact order repeats between runs.

    By default Newton appends contacts with atomic adds in thread-scheduling
    order, and on CUDA two identical rollouts of these scenes end in different
    poses. `RUN_TO_RUN` sorts the contacts after the narrow phase, so the rest
    assertions see the same residual speed on every run.
    """
    return newton.CollisionPipeline(
        model,
        rigid_contact_max=RIGID_CONTACT_MAX,
        deterministic=wp.DeterministicMode.RUN_TO_RUN,
    )


def _mesh_box_on_mesh_slab(device):
    """Build a mesh box over a static mesh slab, both with SDFs.

    Returns `(model, pipeline, rest_z)`.
    """
    builder = newton.ModelBuilder()
    builder.add_shape_mesh(
        -1,
        mesh=_mesh_box(0.3, 0.3, SLAB_HZ, device),
        xform=wp.transform(wp.vec3(0.0, 0.0, SLAB_HZ), wp.quat_identity()),
        cfg=_shape_cfg(),
    )
    rest_z = 2.0 * SLAB_HZ + HALF
    _dropped_mesh_box(builder, device, rest_z=rest_z)
    model = builder.finalize(device=device)
    return (
        model,
        _pipeline(model),
        rest_z,
    )


def _mesh_box_on_plane(device):
    """Build the same mesh box over an infinite ground plane.

    Returns `(model, pipeline, rest_z)`.
    """
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    _dropped_mesh_box(builder, device, rest_z=HALF)
    model = builder.finalize(device=device)
    return (
        model,
        _pipeline(model),
        HALF,
    )


def _settle(model, pipeline, device):
    """Step the box to rest; return heights, final state, contact count."""
    solver = SolverDrake(
        model, config=DrakeParams(max_rigid_contacts=RIGID_CONTACT_MAX)
    )
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    contacts = pipeline.contacts()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

    z = np.empty(STEPS)
    finite = True
    for step in range(STEPS):
        state_0.clear_forces()
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT)
        state_0, state_1 = state_1, state_0
        q = state_0.joint_q.numpy()
        finite = finite and bool(np.isfinite(q).all())
        z[step] = q[2]
    wp.synchronize_device(device)
    return SimpleNamespace(
        z=z,
        finite=finite,
        joint_q=state_0.joint_q.numpy().copy(),
        joint_qd=state_0.joint_qd.numpy().copy(),
        contact_count=int(contacts.rigid_contact_count.numpy()[0]),
        mass=float(model.body_mass.numpy()[0]),
    )


def _check_rests_within_bound(test, result, rest_z: float):
    """Assert the box is finite, at rest, and within m g / k deep.

    It must also be in contact.
    """
    assert result.finite
    assert np.isfinite(result.joint_qd).all()
    assert result.contact_count > 0

    # At rest k * sum(depth_i) = m g with every depth_i >= 0, so the deepest
    # contact (the box's penetration) is at most m g / k.
    bound = result.mass * GRAVITY / CONTACT_STIFFNESS
    penetration = rest_z - result.joint_q[2]
    assert 0.0 < penetration <= bound, (penetration, bound)

    # Rest: no drift in height over the last half second and no residual sliding.
    assert result.z[-120:].max() - result.z[-120:].min() < 1e-4
    assert np.linalg.norm(result.joint_qd[:3]) < 1e-2


def test_mesh_box_rests_on_mesh_slab_through_sdf_contacts(test, device):
    """A mesh box rests on a mesh slab within m g / k via SDF contact."""
    model, pipeline, rest_z = _mesh_box_on_mesh_slab(device)
    result = _settle(model, pipeline, device)
    # The pair is routed through the SDF mesh-mesh narrow phase, not a primitive path.
    assert (
        int(pipeline.narrow_phase.shape_pairs_mesh_mesh_count.numpy()[0]) == 1
    )
    _check_rests_within_bound(test, result, rest_z)


def test_mesh_box_rests_on_plane_within_bound(test, device):
    """A mesh box rests on a ground plane within m g / k.

    The contacts come from the mesh-plane path.
    """
    model, pipeline, rest_z = _mesh_box_on_plane(device)
    result = _settle(model, pipeline, device)
    assert (
        int(pipeline.narrow_phase.shape_pairs_mesh_plane_count.numpy()[0]) == 1
    )
    _check_rests_within_bound(test, result, rest_z)


# Newton builds mesh SDFs only on CUDA devices.
devices = get_cuda_test_devices()

for _name, _fn in (
    (
        "test_mesh_box_rests_on_mesh_slab_through_sdf_contacts",
        test_mesh_box_rests_on_mesh_slab_through_sdf_contacts,
    ),
    (
        "test_mesh_box_rests_on_plane_within_bound",
        test_mesh_box_rests_on_plane_within_bound,
    ),
):
    add_function_test(TestDrakeSdfContact, _name, _fn, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
