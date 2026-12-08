"""The fused per-world Cholesky solve of `make_tiled_cholesky_kernel`.

The kernel lives in `math/linalg.py`.

The kernel takes the assembled Hessian H and the Jacobi row scales S, forms S H
S + εI on one cooperative tile, factors it, substitutes the scaled right-hand
side and, on the same block, decides whether the solution it just produced is
finite. Small models route every Newton direction through it, so the tests
check:

1. `x` solves (S H S + εI) x = rhs to f32 accuracy for every tile width
   `single_tile_cholesky_block_dim` routes, with a different matrix in every
   world of the batch, and the stored `L` is its Cholesky factor.
2. A world whose flag is zero is left untouched: `x`, `L` and `usable` keep
   their prior contents.
3. `usable[e]` is 1 exactly when every entry of `x[e]` is finite and no larger
   than `1e30` in magnitude. A non-positive pivot leaves a NaN behind and must
   flag the world, and only that world, so the unpack can substitute the
   steepest-descent fallback there.
"""

from __future__ import annotations

import unittest

import numpy as np
import warp as wp

from drake_warp.math.blocked_cholesky import single_tile_cholesky_block_dim
from drake_warp.math.linalg import make_tiled_cholesky_kernel
from drake_warp.solve.sizing import (
    default_cholesky_block_size,
    device_block_dim,
)
from unittest_utils import add_function_test, get_test_devices


class TestDrakeTiledCholesky(unittest.TestCase):
    """See the module docstring."""


SENTINEL = 7.0

# Every routed block width appears at both ends of its range: 32 lanes up to
# n=32, 64 lanes up to n=40, 128 lanes up to the single-tile limit of 64.
SIZES = (1, 2, 6, 12, 25, 32, 33, 40, 41, 64)


def _random_spd(
    rng, n: int, *, cond: float = 20.0, spread: float = 4.0
) -> np.ndarray:
    """Build an SPD `H` with scaled condition number `cond`.

    Its diagonal spans `10^spread`.

    The Jacobi scaling removes the diagonal spread, so `cond` is the condition
    number the factorization sees.
    """
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    eig = np.geomspace(1.0, cond, n) if n > 1 else np.ones(1)
    m = q @ np.diag(eig) @ q.T
    d = np.sqrt(np.diag(m))
    m = m / d[:, None] / d[None, :]  # unit diagonal
    row = 10.0 ** rng.uniform(-spread / 2.0, spread / 2.0, size=n)
    return row[:, None] * m * row[None, :]


def _scale_of(h: np.ndarray) -> np.ndarray:
    """Return the assembly's Jacobi row scales, 1/√H_ii."""
    return 1.0 / np.sqrt(np.einsum("eii->ei", h))


def _run(
    device,
    hessians,
    rhs,
    *,
    active=None,
    rel_shift: float = 0.0,
    fill: float = SENTINEL,
):
    """Factor and solve each world's (S H S + εI) x = rhs at the routed width.

    Inputs are cast to f32 first and the cast values are returned so the
    reference is computed from the kernel's operands. Outputs are prefilled
    with `fill` so untouched worlds are visible.
    """
    h32 = np.asarray(hessians, dtype=np.float32)
    envs, n, _ = h32.shape
    s32 = _scale_of(h32.astype(np.float64)).astype(np.float32)
    b32 = np.asarray(rhs, dtype=np.float32)
    if active is None:
        active = np.ones(envs, dtype=np.int32)
    block = device_block_dim(device, single_tile_cholesky_block_dim(n))
    assert default_cholesky_block_size(n) == n, "not a single-tile size"
    kernel = make_tiled_cholesky_kernel(n, block)

    hess = wp.array(h32, dtype=wp.float32, device=device)
    scale = wp.array(s32, dtype=wp.float32, device=device)
    b = wp.array(b32, dtype=wp.float32, device=device)
    L = wp.full((envs, n, n), fill, dtype=wp.float32, device=device)
    x = wp.full((envs, n), fill, dtype=wp.float32, device=device)
    usable = wp.full(envs, int(fill), dtype=int, device=device)
    wp.launch_tiled(
        kernel,
        dim=envs,
        inputs=[
            wp.array(
                np.asarray(active, dtype=np.int32), dtype=int, device=device
            ),
            hess,
            scale,
            b,
            wp.float32(rel_shift),
            L,
            x,
            usable,
        ],
        block_dim=block,
        device=device,
    )
    return {
        "h": h32,
        "s": s32,
        "b": b32,
        "L": L.numpy(),
        "x": x.numpy(),
        "usable": usable.numpy(),
    }


def _scaled_system(run, rel_shift: float = 0.0) -> np.ndarray:
    """Return S H S + εI in float64 from the kernel's f32 operands."""
    h = run["h"].astype(np.float64)
    s = run["s"].astype(np.float64)
    n = h.shape[1]
    return s[:, :, None] * h * s[:, None, :] + rel_shift * np.eye(n)[None]


def _check_solution(test, run, *, rel_shift: float = 0.0, rtol: float = 2.0e-4):
    """Compare `x` and `L` with float64 on the scaled system."""
    a = _scaled_system(run, rel_shift)
    b = run["b"].astype(np.float64)
    for e in range(b.shape[0]):
        x_ref = np.linalg.solve(a[e], b[e])
        # The f32 forward error grows with the condition number and n; at
        # condition number ~20, 2e-4 of the solution's magnitude is a few
        # hundred ulps of headroom.
        tol = rtol * max(float(np.abs(x_ref).max()), 1.0e-30)
        np.testing.assert_allclose(
            run["x"][e], x_ref, rtol=0.0, atol=tol, err_msg=f"world {e}"
        )
        factor = np.tril(run["L"][e].astype(np.float64))
        np.testing.assert_allclose(
            factor @ factor.T, a[e], rtol=1e-5, atol=1e-5, err_msg=f"world {e}"
        )
        test.assertEqual(int(run["usable"][e]), 1)


def test_solves_random_spd_systems_at_every_routed_size(test, device, n):
    """Solve four random SPD systems of size `n` like NumPy does."""
    rng = np.random.default_rng(1000 + n)
    envs = 4
    hessians = np.stack([_random_spd(rng, n) for _ in range(envs)])
    rhs = rng.standard_normal((envs, n))
    run = _run(device, hessians, rhs)
    _check_solution(test, run)


def test_worlds_are_solved_independently(test, device):
    """Permuting the batch permutes the solutions.

    So no world reads another's matrix.
    """
    rng = np.random.default_rng(7)
    n, envs = 12, 6
    hessians = np.stack(
        [_random_spd(rng, n, cond=2.0 + 5.0 * e) for e in range(envs)]
    )
    rhs = rng.standard_normal((envs, n))
    forward = _run(device, hessians, rhs)
    perm = rng.permutation(envs)
    permuted = _run(device, hessians[perm], rhs[perm])
    np.testing.assert_array_equal(permuted["x"], forward["x"][perm])
    np.testing.assert_array_equal(permuted["L"], forward["L"][perm])
    _check_solution(test, forward)


def test_masked_worlds_are_left_untouched(test, device):
    """Leave `x`, `L` and `usable` of a masked world untouched.

    The active worlds receive the same result as an all-active launch.
    """
    rng = np.random.default_rng(11)
    n, envs = 25, 5
    hessians = np.stack([_random_spd(rng, n) for _ in range(envs)])
    rhs = rng.standard_normal((envs, n))
    mask = np.array([1, 0, 1, 1, 0], dtype=np.int32)
    full = _run(device, hessians, rhs)
    masked = _run(device, hessians, rhs, active=mask)
    on, off = mask == 1, mask == 0
    for key in ("x", "L"):
        np.testing.assert_array_equal(masked[key][off], SENTINEL)
        np.testing.assert_array_equal(masked[key][on], full[key][on])
    np.testing.assert_array_equal(masked["usable"][off], int(SENTINEL))
    np.testing.assert_array_equal(masked["usable"][on], 1)


def test_the_shift_lifts_every_eigenvalue_of_the_scaled_matrix(test, device):
    """The shift ε (`rel_shift`) is added to the unit diagonal of S H S.

    L Lᵀ reproduces S H S + εI and `x` solves it rather than the unshifted
    system; the two differ measurably at ε = 0.3.
    """
    rng = np.random.default_rng(3)
    n, envs, eps = 18, 3, 0.3
    hessians = np.stack([_random_spd(rng, n) for _ in range(envs)])
    rhs = rng.standard_normal((envs, n))
    shifted = _run(device, hessians, rhs, rel_shift=eps)
    _check_solution(test, shifted, rel_shift=eps)
    unshifted = _run(device, hessians, rhs)
    gap = np.abs(shifted["x"] - unshifted["x"]).max()
    test.assertGreater(gap, 1.0e-2 * np.abs(unshifted["x"]).max())
    diag = np.einsum("eii->ei", _scaled_system(shifted, eps))
    np.testing.assert_allclose(diag, 1.0 + eps, rtol=1e-6, atol=0.0)


def test_an_indefinite_world_is_flagged_and_its_neighbours_are_not(
    test, device
):
    """Flag only the world whose factorization meets a non-positive pivot.

    The SPD systems in the same batch are still solved and flagged usable. A
    shift that lifts the indefinite matrix's eigenvalues past zero makes it
    usable again, which is the role of `hessian_jacobi_shift` on a stiff scene.
    """
    rng = np.random.default_rng(5)
    n, envs = 6, 3
    hessians = np.stack([_random_spd(rng, n) for _ in range(envs)])
    # `1.9 I - 0.9 ones` has unit diagonal, eigenvalue 1.9 with multiplicity
    # n - 1 and 1.9 - 0.9 n = -3.5 along the ones vector. Jacobi scaling leaves
    # it unchanged, so the factorization meets a negative pivot.
    indefinite = -0.9 * np.ones((n, n)) + 1.9 * np.eye(n)
    test.assertLess(float(np.linalg.eigvalsh(indefinite).min()), 0.0)
    hessians[1] = indefinite
    rhs = rng.standard_normal((envs, n))

    run = _run(device, hessians, rhs)
    np.testing.assert_array_equal(run["usable"], [1, 0, 1])
    test.assertTrue(np.isnan(run["x"][1]).any())
    for e in (0, 2):
        a = _scaled_system(run)[e]
        x_ref = np.linalg.solve(a, run["b"][e].astype(np.float64))
        np.testing.assert_allclose(
            run["x"][e], x_ref, rtol=0.0, atol=2.0e-4 * np.abs(x_ref).max()
        )

    # The most negative eigenvalue is 1 - 0.9 (n - 1) = -3.5; a shift of 4 makes
    # the scaled matrix SPD again.
    lifted = _run(device, hessians, rhs, rel_shift=4.0)
    np.testing.assert_array_equal(lifted["usable"], [1, 1, 1])
    _check_solution(test, lifted, rel_shift=4.0)


def test_singular_factorization_uses_fallback(test, device):
    """`usable[e]` is set by the solution, not the factorization.

    It is `all(isfinite(x[e]) and |x[e]| <= 1e30)`.

    The batch mixes well-conditioned worlds with an exactly singular one whose
    off-diagonal `1 - 1e-8` rounds to 1 in f32, so the second pivot is zero and
    the substitution divides by it.
    """
    rng = np.random.default_rng(13)
    n, envs = 4, 4
    hessians = np.stack([_random_spd(rng, n) for _ in range(envs)])
    singular = np.eye(n)
    singular[0, 1] = singular[1, 0] = 1.0 - 1.0e-8
    hessians[2] = singular
    rhs = rng.standard_normal((envs, n))
    run = _run(device, hessians, rhs)

    test.assertEqual(float(run["h"][2, 0, 1]), 1.0)
    np.testing.assert_array_equal(run["usable"], [1, 1, 0, 1])
    np.testing.assert_array_equal(run["usable"][[0, 1, 3]], 1)
    test.assertEqual(int(run["usable"][2]), 0)


def test_a_large_step_in_small_scaled_units_is_still_usable(test, device):
    """The physical direction is judged after unscaling, so 1e30 in y is fine.

    The row scale is 1e-15 and the scaled matrix 1e-30, so the scaled solution
    is 1e30 while the physical step, y times the scale, is 1e15. Dividing y by
    the scale instead of multiplying would overflow float32 and reject a good
    step.
    """
    block = device_block_dim(device, single_tile_cholesky_block_dim(1))
    kernel = make_tiled_cholesky_kernel(1, block)
    x = wp.zeros((1, 1), dtype=wp.float32, device=device)
    usable = wp.zeros(1, dtype=int, device=device)
    wp.launch_tiled(
        kernel,
        dim=1,
        inputs=[
            wp.array([1], dtype=int, device=device),
            wp.array([[[1.0]]], dtype=wp.float32, device=device),
            wp.array([[1.0e-15]], dtype=wp.float32, device=device),
            wp.array([[1.0]], dtype=wp.float32, device=device),
            wp.float32(0.0),
            wp.zeros((1, 1, 1), dtype=wp.float32, device=device),
            x,
            usable,
        ],
        block_dim=block,
        device=device,
    )
    np.testing.assert_allclose(x.numpy(), [[1.0e30]], rtol=1e-3)
    np.testing.assert_array_equal(usable.numpy(), [1])


def test_the_fallback_accepts_a_gradient_with_a_zero_entry(test, device):
    """A singular world takes the diagonal fallback with a zero gradient entry.

    The fallback's slope is minus the squared gradient norm, finite and negative
    wherever the gradient is nonzero, so the world is flagged 0 and its
    neighbour, a plain SPD system, stays 1.
    """
    rng = np.random.default_rng(17)
    n = 4
    singular = np.eye(n)
    singular[0, 1] = singular[1, 0] = 1.0 - 1.0e-8
    hessians = np.stack([_random_spd(rng, n), singular])
    rhs = np.stack([rng.standard_normal(n), [0.0, 1.0, 0.5, 0.0]])
    run = _run(device, hessians, rhs)
    np.testing.assert_array_equal(run["usable"], [1, 0])


devices = get_test_devices()

for _n in SIZES:
    add_function_test(
        TestDrakeTiledCholesky,
        f"test_solves_random_spd_systems_n{_n:02d}",
        test_solves_random_spd_systems_at_every_routed_size,
        devices=devices,
        n=_n,
    )
add_function_test(
    TestDrakeTiledCholesky,
    "test_worlds_are_solved_independently",
    test_worlds_are_solved_independently,
    devices=devices,
)
add_function_test(
    TestDrakeTiledCholesky,
    "test_masked_worlds_are_left_untouched",
    test_masked_worlds_are_left_untouched,
    devices=devices,
)
add_function_test(
    TestDrakeTiledCholesky,
    "test_the_shift_lifts_every_eigenvalue_of_the_scaled_matrix",
    test_the_shift_lifts_every_eigenvalue_of_the_scaled_matrix,
    devices=devices,
)
add_function_test(
    TestDrakeTiledCholesky,
    "test_an_indefinite_world_is_flagged_and_its_neighbours_are_not",
    test_an_indefinite_world_is_flagged_and_its_neighbours_are_not,
    devices=devices,
)
add_function_test(
    TestDrakeTiledCholesky,
    "test_singular_factorization_uses_fallback",
    test_singular_factorization_uses_fallback,
    devices=devices,
)
add_function_test(
    TestDrakeTiledCholesky,
    "test_a_large_step_in_small_scaled_units_is_still_usable",
    test_a_large_step_in_small_scaled_units_is_still_usable,
    devices=devices,
)
add_function_test(
    TestDrakeTiledCholesky,
    "test_the_fallback_accepts_a_gradient_with_a_zero_entry",
    test_the_fallback_accepts_a_gradient_with_a_zero_entry,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)


def test_zero_and_overflowing_directions_are_unusable(test, device):
    """Require strictly negative finite slope and finite unscaled velocity."""
    run = _run(
        device,
        np.array([[[1.0]], [[1e-20]], [[1.0]]]),
        np.array([[0.0], [1e30], [1.0]]),
    )
    np.testing.assert_array_equal(run["usable"], [-1, -1, 1])


add_function_test(
    TestDrakeTiledCholesky,
    "test_zero_and_overflowing_directions_are_unusable",
    test_zero_and_overflowing_directions_are_unusable,
    devices=get_test_devices(),
)
