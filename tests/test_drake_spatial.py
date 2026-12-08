"""Spatial-vector algebra in `drake_warp.math.spatial`, against NumPy.

One test per public `wp.func`, each evaluated on the device through a wrapper
kernel over a batch of random inputs and compared with an independent NumPy
computation. Newton's `[linear(3); angular(3)]` coefficient order is assumed
throughout. Warp spatial_top reads the linear entries; spatial_bottom
reads the angular entries. The accessor checks document this convention.

The sign convention of the shifts is pinned explicitly. With r = p_PQ, V_Q =
Φ(r) V_P adds ω × r to the linear velocity, and the dual Γ_P = Φ(r)ᵀ Γ_Q means a
moment shifted from P to Q loses r × f.
"""

from __future__ import annotations

import unittest

import numpy as np
import warp as wp

from drake_warp.math.spatial import (
    compose_acceleration,
    compose_velocity,
    dynamic_bias_force_com_world,
    euler_vector,
    gravity_force_com_world,
    inertia_com_world,
    shift_force,
    shift_velocity,
    spatial_inertia_com_world,
    transform_mobilizer_accel_bias_to_body,
    transform_mobilizer_velocity_to_body,
)
from unittest_utils import add_function_test, get_test_devices


class TestDrakeSpatial(unittest.TestCase):
    """See the module docstring."""


N = 16
RTOL = 1e-5
ATOL = 1e-6


# --- NumPy references ---------------------------------------------------------


def _quat_to_matrix(q):
    """Rotation matrix of an `xyzw` unit quaternion."""
    x, y, z, w = q
    return np.array(
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ],
            [
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ],
            [
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ]
    )


def _random_unit_quats(rng, n):
    q = rng.standard_normal((n, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _random_transforms(rng, n):
    """`(n, 7)` transforms as `[p; q_xyzw]`."""
    return np.concatenate(
        [rng.standard_normal((n, 3)), _random_unit_quats(rng, n)], axis=1
    )


def _random_spd(rng, n):
    """`(n, 3, 3)` SPD matrices, plausible as inertias."""
    a = rng.standard_normal((n, 3, 3))
    return np.einsum("nij,nkj->nik", a, a) + 0.5 * np.eye(3)


def _ref_shift_velocity(v, p):
    return np.concatenate([v[:, :3] + np.cross(v[:, 3:], p), v[:, 3:]], axis=1)


def _ref_shift_acceleration(a, p, w):
    alpha = a[:, 3:]
    lin_ = a[:, :3] + np.cross(alpha, p) + np.cross(w, np.cross(w, p))
    return np.concatenate([lin_, alpha], axis=1)


def _ref_rotate(transforms, vectors):
    return np.stack(
        [
            _quat_to_matrix(x[3:]) @ v
            for x, v in zip(transforms, vectors, strict=True)
        ]
    )


def _ref_inertia_world(transforms, inertias):
    out = []
    for x, inertia in zip(transforms, inertias, strict=True):
        rot = _quat_to_matrix(x[3:])
        out.append(rot @ inertia @ rot.T)
    return np.stack(out)


# --- device wrappers ---------------------------------------------------------


@wp.kernel
def _lin_ang_kernel(
    v: wp.array[wp.spatial_vector],
    out_lin: wp.array[wp.vec3],
    out_ang: wp.array[wp.vec3],
):
    i = wp.tid()
    out_lin[i] = wp.spatial_top(v[i])
    out_ang[i] = wp.spatial_bottom(v[i])


@wp.kernel
def _spatial_vec_kernel(
    a: wp.array[wp.vec3], b: wp.array[wp.vec3], out: wp.array[wp.spatial_vector]
):
    i = wp.tid()
    out[i] = wp.spatial_vector(a[i], b[i])


@wp.kernel
def _shift_velocity_kernel(
    v: wp.array[wp.spatial_vector],
    p: wp.array[wp.vec3],
    out: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    out[i] = shift_velocity(v[i], p[i])


@wp.kernel
def _shift_force_kernel(
    f: wp.array[wp.spatial_vector],
    p: wp.array[wp.vec3],
    out: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    out[i] = shift_force(f[i], p[i])


@wp.kernel
def _compose_velocity_kernel(
    v_wp: wp.array[wp.spatial_vector],
    p: wp.array[wp.vec3],
    v_pb: wp.array[wp.spatial_vector],
    out: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    out[i] = compose_velocity(v_wp[i], p[i], v_pb[i])


@wp.kernel
def _compose_acceleration_kernel(
    a_wp: wp.array[wp.spatial_vector],
    v_wp: wp.array[wp.spatial_vector],
    p: wp.array[wp.vec3],
    v_pb: wp.array[wp.spatial_vector],
    a_pb: wp.array[wp.spatial_vector],
    out: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    out[i] = compose_acceleration(a_wp[i], v_wp[i], p[i], v_pb[i], a_pb[i])


@wp.kernel
def _mobilizer_velocity_kernel(
    x_wf: wp.array[wp.transform],
    p: wp.array[wp.vec3],
    v_fm: wp.array[wp.spatial_vector],
    out: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    out[i] = transform_mobilizer_velocity_to_body(x_wf[i], p[i], v_fm[i])


@wp.kernel
def _mobilizer_accel_bias_kernel(
    x_wf: wp.array[wp.transform],
    p: wp.array[wp.vec3],
    v_fm: wp.array[wp.spatial_vector],
    a_fm: wp.array[wp.spatial_vector],
    out: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    out[i] = transform_mobilizer_accel_bias_to_body(
        x_wf[i], p[i], v_fm[i], a_fm[i]
    )


@wp.kernel
def _inertia_com_world_kernel(
    body_q: wp.array[wp.transform],
    inertia: wp.array[wp.mat33],
    out: wp.array[wp.mat33],
):
    i = wp.tid()
    out[i] = inertia_com_world(body_q[i], inertia[i])


@wp.kernel
def _spatial_inertia_kernel(
    body_q: wp.array[wp.transform],
    inertia: wp.array[wp.mat33],
    mass: wp.array[wp.float32],
    out: wp.array[wp.spatial_matrix],
):
    i = wp.tid()
    out[i] = spatial_inertia_com_world(body_q[i], inertia[i], mass[i])


@wp.kernel
def _dynamic_bias_kernel(
    body_q: wp.array[wp.transform],
    inertia: wp.array[wp.mat33],
    v_wb: wp.array[wp.spatial_vector],
    out: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    out[i] = dynamic_bias_force_com_world(body_q[i], inertia[i], v_wb[i])


@wp.kernel
def _gravity_kernel(
    mass: wp.array[wp.float32],
    gravity: wp.array[wp.vec3],
    out: wp.array[wp.spatial_vector],
):
    i = wp.tid()
    out[i] = gravity_force_com_world(mass[i], gravity[i])


@wp.kernel
def _euler_vector_kernel(
    q: wp.array[wp.quat],
    out: wp.array[wp.vec3],
):
    i = wp.tid()
    out[i] = euler_vector(q[i])


def _to_device(device, values, dtype):
    return wp.array(
        np.asarray(values, dtype=np.float32), dtype=dtype, device=device
    )


def _run(device, kernel, inputs, out_dtype, n=N):
    """Launch `kernel` on `n` threads with `inputs` and a fresh output."""
    out = wp.zeros(n, dtype=out_dtype, device=device)
    wp.launch(kernel, dim=n, inputs=[*inputs, out], device=device)
    return out.numpy().astype(np.float64)


# --- tests -------------------------------------------------------------------


def test_lin_and_ang(test, device):
    """Linear is the first three coefficients, angular the last three."""
    rng = np.random.default_rng(1)
    v = rng.standard_normal((N, 6)).astype(np.float32)
    out_lin = wp.zeros(N, dtype=wp.vec3, device=device)
    out_ang = wp.zeros(N, dtype=wp.vec3, device=device)
    wp.launch(
        _lin_ang_kernel,
        dim=N,
        inputs=[_to_device(device, v, wp.spatial_vector), out_lin, out_ang],
        device=device,
    )
    np.testing.assert_array_equal(out_lin.numpy(), v[:, :3])
    np.testing.assert_array_equal(out_ang.numpy(), v[:, 3:])


def test_spatial_vec(test, device):
    """Pack a linear and an angular vector as `[linear; angular]`."""
    rng = np.random.default_rng(2)
    a = rng.standard_normal((N, 3)).astype(np.float32)
    b = rng.standard_normal((N, 3)).astype(np.float32)
    out = _run(
        device,
        _spatial_vec_kernel,
        [_to_device(device, a, wp.vec3), _to_device(device, b, wp.vec3)],
        wp.spatial_vector,
    )
    np.testing.assert_array_equal(out, np.concatenate([a, b], axis=1))


def test_shift_velocity(test, device):
    """Shift a twist by `p`: the linear part gains ω × p."""
    rng = np.random.default_rng(3)
    v = rng.standard_normal((N, 6))
    p = rng.standard_normal((N, 3))
    out = _run(
        device,
        _shift_velocity_kernel,
        [
            _to_device(device, v, wp.spatial_vector),
            _to_device(device, p, wp.vec3),
        ],
        wp.spatial_vector,
    )
    np.testing.assert_allclose(
        out,
        _ref_shift_velocity(v.astype(np.float32), p.astype(np.float32)),
        rtol=RTOL,
        atol=ATOL,
    )

    # Sign convention: a body spinning about +z at its reference point moves a
    # point on +x in the +y direction, i.e. the shift adds `omega x p`.
    spin = np.zeros((1, 6), dtype=np.float32)
    spin[0, 5] = 1.0
    x_hat = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    out = _run(
        device,
        _shift_velocity_kernel,
        [
            _to_device(device, spin, wp.spatial_vector),
            _to_device(device, x_hat, wp.vec3),
        ],
        wp.spatial_vector,
        n=1,
    )
    np.testing.assert_allclose(
        out[0], [0.0, 1.0, 0.0, 0.0, 0.0, 1.0], atol=ATOL
    )


def test_shift_force(test, device):
    """Shift a wrench by `p`: the force is kept and the moment loses p × f."""
    rng = np.random.default_rng(4)
    f = rng.standard_normal((N, 6)).astype(np.float32)
    p = rng.standard_normal((N, 3)).astype(np.float32)
    out = _run(
        device,
        _shift_force_kernel,
        [
            _to_device(device, f, wp.spatial_vector),
            _to_device(device, p, wp.vec3),
        ],
        wp.spatial_vector,
    )
    expected = np.concatenate(
        [f[:, :3], f[:, 3:] - np.cross(p, f[:, :3])], axis=1
    )
    np.testing.assert_allclose(out, expected, rtol=RTOL, atol=ATOL)

    # Sign convention: a +y force applied at the reference point, viewed from a
    # point on +x, has moment `(-x_hat) x y_hat = -z_hat`.
    push = np.zeros((1, 6), dtype=np.float32)
    push[0, 1] = 1.0
    x_hat = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    out = _run(
        device,
        _shift_force_kernel,
        [
            _to_device(device, push, wp.spatial_vector),
            _to_device(device, x_hat, wp.vec3),
        ],
        wp.spatial_vector,
        n=1,
    )
    np.testing.assert_allclose(
        out[0], [0.0, 1.0, 0.0, 0.0, 0.0, -1.0], atol=ATOL
    )


def test_shift_velocity_and_force_are_dual(test, device):
    """Preserve the power Fᵀ V when a twist and a wrench shift to one point."""
    rng = np.random.default_rng(5)
    v = rng.standard_normal((N, 6)).astype(np.float32)
    f = rng.standard_normal((N, 6)).astype(np.float32)
    p = rng.standard_normal((N, 3)).astype(np.float32)
    v_shifted = _run(
        device,
        _shift_velocity_kernel,
        [
            _to_device(device, v, wp.spatial_vector),
            _to_device(device, p, wp.vec3),
        ],
        wp.spatial_vector,
    )
    f_shifted = _run(
        device,
        _shift_force_kernel,
        [
            _to_device(device, f, wp.spatial_vector),
            _to_device(device, p, wp.vec3),
        ],
        wp.spatial_vector,
    )
    power = np.einsum("ni,ni->n", f.astype(np.float64), v.astype(np.float64))
    np.testing.assert_allclose(
        np.einsum("ni,ni->n", f_shifted, v_shifted), power, rtol=1e-4, atol=1e-5
    )


def test_compose_velocity(test, device):
    """A child's twist is the parent's, shifted by `p`, plus the joint's."""
    rng = np.random.default_rng(6)
    v_wp = rng.standard_normal((N, 6)).astype(np.float32)
    p = rng.standard_normal((N, 3)).astype(np.float32)
    v_pb = rng.standard_normal((N, 6)).astype(np.float32)
    out = _run(
        device,
        _compose_velocity_kernel,
        [
            _to_device(device, v_wp, wp.spatial_vector),
            _to_device(device, p, wp.vec3),
            _to_device(device, v_pb, wp.spatial_vector),
        ],
        wp.spatial_vector,
    )
    expected = _ref_shift_velocity(v_wp, p) + v_pb
    np.testing.assert_allclose(out, expected, rtol=RTOL, atol=ATOL)


def test_compose_acceleration(test, device):
    """Compose a child's acceleration with centripetal and Coriolis terms.

    Reference: shift `A_WP` to the child point (adding ω̇ × p + ω × (ω × p)),
    then add the joint acceleration, the Coriolis term 2 ω × v_PB on the linear
    part and ω × ω_PB on the angular part.
    """
    rng = np.random.default_rng(7)
    a_wp = rng.standard_normal((N, 6)).astype(np.float32)
    v_wp = rng.standard_normal((N, 6)).astype(np.float32)
    p = rng.standard_normal((N, 3)).astype(np.float32)
    v_pb = rng.standard_normal((N, 6)).astype(np.float32)
    a_pb = rng.standard_normal((N, 6)).astype(np.float32)
    out = _run(
        device,
        _compose_acceleration_kernel,
        [
            _to_device(device, a_wp, wp.spatial_vector),
            _to_device(device, v_wp, wp.spatial_vector),
            _to_device(device, p, wp.vec3),
            _to_device(device, v_pb, wp.spatial_vector),
            _to_device(device, a_pb, wp.spatial_vector),
        ],
        wp.spatial_vector,
    )
    w = v_wp[:, 3:]
    shifted = _ref_shift_acceleration(a_wp, p, w)
    expected_lin = shifted[:, :3] + a_pb[:, :3] + 2.0 * np.cross(w, v_pb[:, :3])
    expected_ang = shifted[:, 3:] + a_pb[:, 3:] + np.cross(w, v_pb[:, 3:])
    np.testing.assert_allclose(
        out,
        np.concatenate([expected_lin, expected_ang], axis=1),
        rtol=RTOL,
        atol=1e-5,
    )

    # With the parent at rest the composition reduces to the joint acceleration.
    zeros = np.zeros((N, 6), dtype=np.float32)
    out = _run(
        device,
        _compose_acceleration_kernel,
        [
            _to_device(device, zeros, wp.spatial_vector),
            _to_device(device, zeros, wp.spatial_vector),
            _to_device(device, p, wp.vec3),
            _to_device(device, v_pb, wp.spatial_vector),
            _to_device(device, a_pb, wp.spatial_vector),
        ],
        wp.spatial_vector,
    )
    np.testing.assert_allclose(out, a_pb, rtol=RTOL, atol=ATOL)


def test_transform_mobilizer_velocity_to_body(test, device):
    """Shift the mobilizer twist to the child COM in F, rotate into W."""
    rng = np.random.default_rng(8)
    x_wf = _random_transforms(rng, N).astype(np.float32)
    p = rng.standard_normal((N, 3)).astype(np.float32)
    v_fm = rng.standard_normal((N, 6)).astype(np.float32)
    out = _run(
        device,
        _mobilizer_velocity_kernel,
        [
            _to_device(device, x_wf, wp.transform),
            _to_device(device, p, wp.vec3),
            _to_device(device, v_fm, wp.spatial_vector),
        ],
        wp.spatial_vector,
    )
    shifted = _ref_shift_velocity(v_fm, p)
    expected = np.concatenate(
        [_ref_rotate(x_wf, shifted[:, :3]), _ref_rotate(x_wf, shifted[:, 3:])],
        axis=1,
    )
    np.testing.assert_allclose(out, expected, rtol=RTOL, atol=1e-5)


def test_transform_mobilizer_accel_bias_to_body(test, device):
    """Shift the mobilizer bias acceleration to the child COM, into W.

    The shift is done in F, then the result is rotated into W.
    """
    rng = np.random.default_rng(9)
    x_wf = _random_transforms(rng, N).astype(np.float32)
    p = rng.standard_normal((N, 3)).astype(np.float32)
    v_fm = rng.standard_normal((N, 6)).astype(np.float32)
    a_fm = rng.standard_normal((N, 6)).astype(np.float32)
    out = _run(
        device,
        _mobilizer_accel_bias_kernel,
        [
            _to_device(device, x_wf, wp.transform),
            _to_device(device, p, wp.vec3),
            _to_device(device, v_fm, wp.spatial_vector),
            _to_device(device, a_fm, wp.spatial_vector),
        ],
        wp.spatial_vector,
    )
    shifted = _ref_shift_acceleration(a_fm, p, v_fm[:, 3:])
    expected = np.concatenate(
        [_ref_rotate(x_wf, shifted[:, :3]), _ref_rotate(x_wf, shifted[:, 3:])],
        axis=1,
    )
    np.testing.assert_allclose(out, expected, rtol=RTOL, atol=1e-5)


def test_inertia_com_world(test, device):
    """Rotate a body-frame COM inertia into the world frame as R I Rᵀ."""
    rng = np.random.default_rng(10)
    body_q = _random_transforms(rng, N).astype(np.float32)
    inertia = _random_spd(rng, N).astype(np.float32)
    out = _run(
        device,
        _inertia_com_world_kernel,
        [
            _to_device(device, body_q, wp.transform),
            _to_device(device, inertia, wp.mat33),
        ],
        wp.mat33,
    )
    expected = _ref_inertia_world(body_q, inertia)
    np.testing.assert_allclose(out, expected, rtol=RTOL, atol=1e-5)
    # The translation of the pose must not leak in.
    np.testing.assert_allclose(
        out, np.swapaxes(out, 1, 2), rtol=RTOL, atol=1e-5
    )


def test_spatial_inertia_com_world(test, device):
    """Assemble diag(m I₃, R I Rᵀ) in [linear; angular] order."""
    rng = np.random.default_rng(11)
    body_q = _random_transforms(rng, N).astype(np.float32)
    inertia = _random_spd(rng, N).astype(np.float32)
    mass = rng.uniform(0.5, 5.0, N).astype(np.float32)
    out = _run(
        device,
        _spatial_inertia_kernel,
        [
            _to_device(device, body_q, wp.transform),
            _to_device(device, inertia, wp.mat33),
            _to_device(device, mass, wp.float32),
        ],
        wp.spatial_matrix,
    )
    expected = np.zeros((N, 6, 6))
    expected[:, :3, :3] = mass[:, None, None] * np.eye(3)
    expected[:, 3:, 3:] = _ref_inertia_world(body_q, inertia)
    np.testing.assert_allclose(out, expected, rtol=RTOL, atol=1e-5)


def test_dynamic_bias_force_com_world(test, device):
    """Return the gyroscopic moment ω × (I_W ω) with no linear part."""
    rng = np.random.default_rng(12)
    body_q = _random_transforms(rng, N).astype(np.float32)
    inertia = _random_spd(rng, N).astype(np.float32)
    v_wb = rng.standard_normal((N, 6)).astype(np.float32)
    out = _run(
        device,
        _dynamic_bias_kernel,
        [
            _to_device(device, body_q, wp.transform),
            _to_device(device, inertia, wp.mat33),
            _to_device(device, v_wb, wp.spatial_vector),
        ],
        wp.spatial_vector,
    )
    w = v_wb[:, 3:].astype(np.float64)
    i_w = _ref_inertia_world(body_q, inertia)
    torque = np.cross(w, np.einsum("nij,nj->ni", i_w, w))
    np.testing.assert_array_equal(out[:, :3], 0.0)
    np.testing.assert_allclose(out[:, 3:], torque, rtol=RTOL, atol=1e-5)
    # The linear velocity must not influence the bias about the COM.
    v_wb[:, :3] = 0.0
    again = _run(
        device,
        _dynamic_bias_kernel,
        [
            _to_device(device, body_q, wp.transform),
            _to_device(device, inertia, wp.mat33),
            _to_device(device, v_wb, wp.spatial_vector),
        ],
        wp.spatial_vector,
    )
    np.testing.assert_array_equal(again, out)


def test_gravity_force_com_world(test, device):
    """Return m g as a pure force with zero moment about the COM."""
    rng = np.random.default_rng(13)
    mass = rng.uniform(0.5, 5.0, N).astype(np.float32)
    gravity = rng.standard_normal((N, 3)).astype(np.float32)
    out = _run(
        device,
        _gravity_kernel,
        [
            _to_device(device, mass, wp.float32),
            _to_device(device, gravity, wp.vec3),
        ],
        wp.spatial_vector,
    )
    np.testing.assert_allclose(
        out[:, :3], mass[:, None] * gravity, rtol=RTOL, atol=ATOL
    )
    np.testing.assert_array_equal(out[:, 3:], 0.0)


def _ref_euler_vector(q):
    """Float64 rotation vector of an `xyzw` unit quaternion, shorter way."""
    out = []
    for x, y, z, w in q:
        v = np.array([x, y, z])
        if w < 0.0:
            v, w = -v, -w
        s = np.linalg.norm(v)
        out.append(2.0 * np.arctan2(s, w) * v / s if s > 0.0 else 2.0 * v)
    return np.array(out)


def test_euler_vector(test, device):
    """The rotation vector is θ times the unit axis for either quaternion sign.

    Random rotations have distinct x, y and z components, so a component read
    from the wrong slot is visible. Each rotation is also given with all four
    entries negated, which is the same rotation, and the result must not change.
    Tiny angles take the series branch, where the vector is twice the vector
    part.
    """
    rng = np.random.default_rng(5)
    q = _random_unit_quats(rng, N)
    q[:, 3] = np.abs(q[:, 3])
    q = np.concatenate([q, -q])
    tiny = np.array([3.0e-8, -4.0e-8, 5.0e-8, 1.0])
    q = np.concatenate([q, [tiny / np.linalg.norm(tiny)]])
    n = len(q)
    out = _run(
        device,
        _euler_vector_kernel,
        [_to_device(device, q, wp.quat)],
        wp.vec3,
        n=n,
    )
    expected = _ref_euler_vector(q.astype(np.float32).astype(np.float64))
    np.testing.assert_allclose(out[:-1], expected[:-1], rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(out[:N], out[N : 2 * N], rtol=1e-4, atol=1e-6)
    # The tiny rotation's vector is about 1e-7, below the tolerance above, so
    # it is checked on its own with a tolerance far under its size.
    assert np.abs(expected[-1]).min() > 1e-8
    np.testing.assert_allclose(out[-1], expected[-1], rtol=1e-3, atol=1e-10)
    # The rotations are general: no two components of one vector coincide.
    assert np.abs(expected[:N, 0] - expected[:N, 1]).min() > 1e-3


devices = get_test_devices()

for _name, _func in [
    ("test_lin_and_ang", test_lin_and_ang),
    ("test_spatial_vec", test_spatial_vec),
    ("test_shift_velocity", test_shift_velocity),
    ("test_shift_force", test_shift_force),
    (
        "test_shift_velocity_and_force_are_dual",
        test_shift_velocity_and_force_are_dual,
    ),
    ("test_compose_velocity", test_compose_velocity),
    ("test_compose_acceleration", test_compose_acceleration),
    (
        "test_transform_mobilizer_velocity_to_body",
        test_transform_mobilizer_velocity_to_body,
    ),
    (
        "test_transform_mobilizer_accel_bias_to_body",
        test_transform_mobilizer_accel_bias_to_body,
    ),
    ("test_inertia_com_world", test_inertia_com_world),
    ("test_spatial_inertia_com_world", test_spatial_inertia_com_world),
    ("test_dynamic_bias_force_com_world", test_dynamic_bias_force_com_world),
    ("test_gravity_force_com_world", test_gravity_force_com_world),
    ("test_euler_vector", test_euler_vector),
]:
    add_function_test(TestDrakeSpatial, _name, _func, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
