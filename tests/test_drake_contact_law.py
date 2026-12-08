"""The lagged Hunt–Crossley normal-contact law, checked against NumPy.

Notation follows `drake_warp/constraints/contact/__init__.py`: v_N is the normal
velocity (positive when separating), f_e0 the signed elastic force, k_s the
stiffness and d the dissipation. `law.py` exposes three scalar functions that
must be consistent derivatives of one another:

    γ_N(v_N) = h (f_e0 - h k_s v_N)₊ (1 - d v_N)₊     normal impulse [N·s]
    dγ_N/dv_N                                         Hessian term [kg]
    -ℓ_N(v_N) = ∫₀^v_N γ_N dv                          line-search potential [J]

Each is checked against a float64 closed form and against a central finite
difference of its neighbour.

Drake: multibody/contact_solvers/sap/sap_hunt_crossley_constraint.cc,
SapHuntCrossleyConstraint::CalcDiscreteHuntCrossleyAntiderivative.
"""

from __future__ import annotations

import unittest

import numpy as np
import warp as wp

from drake_warp.constraints.contact.law import (
    hc_antiderivative,
    hc_impulse_and_derivative,
)
from unittest_utils import add_function_test, get_test_devices


class TestDrakeContactLaw(unittest.TestCase):
    """See the module docstring."""


# Representative solver parameters: a 5 ms step, the default contact stiffness
# and dissipation, and a 0.1 mm penetration (`fe0 = k * phi`).
DT = 0.005
STIFFNESS = 1.0e5
DISSIPATION = 10.0
FE0 = STIFFNESS * 1.0e-4


@wp.kernel
def _eval_law_kernel(
    dt: wp.float32,
    vn: wp.array[wp.float32],
    fe0: wp.array[wp.float32],
    k: wp.array[wp.float32],
    d: wp.array[wp.float32],
    impulse: wp.array[wp.float32],
    derivative: wp.array[wp.float32],
    antiderivative: wp.array[wp.float32],
):
    i = wp.tid()
    gd = hc_impulse_and_derivative(dt, vn[i], fe0[i], k[i], d[i])
    impulse[i] = gd[0]
    derivative[i] = gd[1]
    antiderivative[i] = hc_antiderivative(dt, vn[i], fe0[i], k[i], d[i])


def _eval_law(device, vn, *, fe0=FE0, k=STIFFNESS, d=DISSIPATION, dt=DT):
    """Evaluate the three law functions on the device at every `vn`.

    `fe0` (f_e0), `k` (k_s) and `d` may be scalars or arrays broadcast against
    `vn` (v_N). Returns float64 copies of `(γ_N, dγ_N/dv_N, -ℓ_N)`.
    """
    vn = np.asarray(vn, dtype=np.float32).ravel()
    n = vn.shape[0]

    def as_array(x):
        return wp.array(
            np.broadcast_to(np.asarray(x, dtype=np.float32), n).copy(),
            dtype=wp.float32,
            device=device,
        )

    impulse = wp.zeros(n, dtype=wp.float32, device=device)
    derivative = wp.zeros(n, dtype=wp.float32, device=device)
    antiderivative = wp.zeros(n, dtype=wp.float32, device=device)
    wp.launch(
        _eval_law_kernel,
        dim=n,
        inputs=[
            wp.float32(dt),
            wp.array(vn, dtype=wp.float32, device=device),
            as_array(fe0),
            as_array(k),
            as_array(d),
            impulse,
            derivative,
            antiderivative,
        ],
        device=device,
    )
    return (
        impulse.numpy().astype(np.float64),
        derivative.numpy().astype(np.float64),
        antiderivative.numpy().astype(np.float64),
    )


def _ref_impulse(vn, *, fe0=FE0, k=STIFFNESS, d=DISSIPATION, dt=DT):
    """γ_N(v_N) = h (f_e0 - h k_s v_N)₊ (1 - d v_N)₊, in float64."""
    vn = np.asarray(vn, dtype=np.float64)
    fe = np.maximum(fe0 - dt * k * vn, 0.0)
    damping = np.maximum(1.0 - d * vn, 0.0)
    return dt * fe * damping


def _ref_derivative(vn, *, fe0=FE0, k=STIFFNESS, d=DISSIPATION, dt=DT):
    """Product rule on the active branch of `_ref_impulse`, zero elsewhere."""
    vn = np.asarray(vn, dtype=np.float64)
    fe = fe0 - dt * k * vn
    damping = 1.0 - d * vn
    active = (fe > 0.0) & (damping > 0.0)
    return np.where(active, -dt * (k * dt * damping + d * fe), 0.0)


def _ref_antiderivative(vn, *, fe0=FE0, k=STIFFNESS, d=DISSIPATION, dt=DT):
    """Integrate `_ref_impulse` from zero, saturating past the release velocity.

    The same `1e-20` guards as the kernel keep the rigid and undamped limits
    finite instead of dividing by zero.
    """
    vn = np.asarray(vn, dtype=np.float64)
    v_hat = min(fe0 / dt / (k + 1.0e-20), 1.0 / (d + 1.0e-20))
    v = np.minimum(vn, v_hat)
    df = -dt * k * v
    return dt * (
        v * (fe0 + 0.5 * df) - d * v * v / 2.0 * (fe0 + 2.0 / 3.0 * df)
    )


def _sample_velocities(rng, count=64):
    """Velocities spanning fast approach, gentle contact and separation."""
    return np.concatenate(
        [
            rng.uniform(-2.0, -0.05, count // 2),
            rng.uniform(-0.05, 0.02, count // 4),
            rng.uniform(0.02, 1.0, count - count // 2 - count // 4),
        ]
    ).astype(np.float32)


def test_impulse_matches_reference(test, device):
    """The device impulse matches the float64 closed form.

    Checked across random velocities.
    """
    rng = np.random.default_rng(0x1234)
    vn = _sample_velocities(rng)
    impulse, _, _ = _eval_law(device, vn)
    expected = _ref_impulse(vn)
    np.testing.assert_allclose(impulse, expected, rtol=1e-5, atol=1e-9)
    # The samples must exercise both the active and the inactive branch.
    assert (expected > 0.0).any() and (expected == 0.0).any()


def test_derivative_matches_reference(test, device):
    """Match the device derivative to the float64 product rule."""
    rng = np.random.default_rng(0x2345)
    vn = _sample_velocities(rng)
    _, derivative, _ = _eval_law(device, vn)
    expected = _ref_derivative(vn)
    np.testing.assert_allclose(derivative, expected, rtol=1e-5, atol=1e-9)
    assert (expected <= 0.0).all(), (
        "the impulse never grows with the separating velocity"
    )
    assert (expected < 0.0).any() and (expected == 0.0).any()


def test_antiderivative_matches_reference(test, device):
    """The device antiderivative matches the float64 closed form.

    Saturation past the release velocity included.
    """
    rng = np.random.default_rng(0x3456)
    vn = _sample_velocities(rng)
    _, _, antiderivative = _eval_law(device, vn)
    expected = _ref_antiderivative(vn)
    np.testing.assert_allclose(antiderivative, expected, rtol=2e-5, atol=1e-9)
    # Past the breaking velocity the potential is flat.
    v_hat = min(FE0 / DT / STIFFNESS, 1.0 / DISSIPATION)
    beyond = vn > v_hat
    assert beyond.any()
    np.testing.assert_allclose(
        antiderivative[beyond], antiderivative[beyond][0], rtol=1e-6, atol=1e-9
    )


def test_antiderivative_is_zero_at_rest(test, device):
    """Anchor the potential at ℓ_N(0) = 0."""
    _, _, antiderivative = _eval_law(device, [0.0])
    np.testing.assert_allclose(antiderivative, [0.0], atol=1e-9)


def test_derivative_is_finite_difference_of_impulse(test, device):
    """The device derivative is a central difference of the impulse.

    On the active branch the impulse is quadratic in v_N, so the central
    difference is exact up to float32 rounding; sample away from the two kinks.
    """
    rng = np.random.default_rng(0x4567)
    eps = 2.0e-3
    v_hat = min(FE0 / DT / STIFFNESS, 1.0 / DISSIPATION)
    vn = rng.uniform(-1.0, v_hat - 2.0 * eps, 48).astype(np.float32)
    _, derivative, _ = _eval_law(device, vn)
    plus, _, _ = _eval_law(device, vn + np.float32(eps))
    minus, _, _ = _eval_law(device, vn - np.float32(eps))
    fd = (plus - minus) / (2.0 * eps)
    np.testing.assert_allclose(derivative, fd, rtol=2e-3, atol=1e-6)


def test_impulse_is_finite_difference_of_antiderivative(test, device):
    """The device impulse is a central difference of the antiderivative.

    Checked on both sides of the release velocity: inside the active region the
    difference must recover the impulse, beyond it both must vanish.
    """
    rng = np.random.default_rng(0x5678)
    eps = 2.0e-3
    v_hat = min(FE0 / DT / STIFFNESS, 1.0 / DISSIPATION)
    inside = rng.uniform(-1.0, v_hat - 2.0 * eps, 48)
    beyond = rng.uniform(v_hat + 2.0 * eps, 0.5, 16)
    vn = np.concatenate([inside, beyond]).astype(np.float32)
    impulse, _, _ = _eval_law(device, vn)
    _, _, plus = _eval_law(device, vn + np.float32(eps))
    _, _, minus = _eval_law(device, vn - np.float32(eps))
    fd = (plus - minus) / (2.0 * eps)
    # The float32 antiderivative is O(1e-2), so its rounding limits the
    # difference quotient to about 1e-6 / eps absolute.
    np.testing.assert_allclose(impulse, fd, rtol=2e-3, atol=2e-5)
    np.testing.assert_array_equal(impulse[len(inside) :], 0.0)


def test_dissipation_sweep(test, device):
    """More dissipation grows approach impulses and shrinks separating ones."""
    approach = np.full(3, -0.1, dtype=np.float32)
    separate = np.full(3, 0.005, dtype=np.float32)
    dissipations = np.array([0.0, 1.0, 50.0], dtype=np.float32)

    on_approach, _, _ = _eval_law(device, approach, d=dissipations)
    assert on_approach[0] > 0.0
    assert on_approach[0] < on_approach[1] < on_approach[2], (
        "damping must add to the approach impulse"
    )
    # d = 0 reduces to the pure elastic (Hooke) branch.
    np.testing.assert_allclose(
        on_approach[0], DT * (FE0 - DT * STIFFNESS * approach[0]), rtol=1e-5
    )

    on_separation, _, _ = _eval_law(device, separate, d=dissipations)
    assert on_separation[2] > 0.0, (
        "still inside the active region at this speed"
    )
    assert on_separation[0] > on_separation[1] > on_separation[2], (
        "damping must reduce the separating impulse"
    )

    # Large enough dissipation removes the separating impulse entirely.
    zeroed, zeroed_derivative, _ = _eval_law(device, [0.005], d=[400.0])
    np.testing.assert_array_equal(zeroed, 0.0)
    np.testing.assert_array_equal(zeroed_derivative, 0.0)


def test_separated_contact_is_inactive(test, device):
    """A slowly approaching separated pair has zero impulse.

    Its derivative is zero too.

    A positive signed distance gives f_e0 < 0. The lagged law engages only where
    f_e0 - h k_s v_N > 0, that is, when the approach closes the gap within the
    step: a slow approach stays inactive and a fast one engages.
    """
    fe0 = -1.0  # 10 um of separation at the default stiffness.
    threshold = fe0 / (
        DT * STIFFNESS
    )  # Approach speed that closes the gap in one step.
    slow = np.array(
        [0.0, 0.5 * threshold, 0.9 * threshold, 0.05], dtype=np.float32
    )
    impulse, derivative, antiderivative = _eval_law(device, slow, fe0=fe0)
    np.testing.assert_array_equal(impulse, 0.0)
    np.testing.assert_array_equal(derivative, 0.0)
    # The potential is flat wherever the impulse vanishes.
    np.testing.assert_allclose(
        antiderivative, antiderivative[0], rtol=1e-6, atol=1e-9
    )

    fast = np.array([2.0 * threshold], dtype=np.float32)
    impulse, derivative, _ = _eval_law(device, fast, fe0=fe0)
    assert impulse[0] > 0.0 and derivative[0] < 0.0
    np.testing.assert_allclose(impulse, _ref_impulse(fast, fe0=fe0), rtol=1e-5)


def test_rigid_and_undamped_limits(test, device):
    """Keep the antiderivative finite when stiffness or dissipation is zero.

    The `1e-20` guards in `hc_antiderivative` push the release velocity to a
    huge number instead of dividing by zero.
    """
    vn = np.array([-0.5, 0.0, 0.3], dtype=np.float32)
    impulse, _, antiderivative = _eval_law(device, vn, k=0.0)
    assert np.isfinite(antiderivative).all()
    np.testing.assert_allclose(
        impulse, _ref_impulse(vn, k=0.0), rtol=1e-5, atol=1e-9
    )
    np.testing.assert_allclose(
        antiderivative, _ref_antiderivative(vn, k=0.0), rtol=1e-5, atol=1e-9
    )

    impulse, _, antiderivative = _eval_law(device, vn, d=0.0)
    assert np.isfinite(antiderivative).all()
    np.testing.assert_allclose(
        impulse, _ref_impulse(vn, d=0.0), rtol=1e-5, atol=1e-9
    )
    np.testing.assert_allclose(
        antiderivative, _ref_antiderivative(vn, d=0.0), rtol=1e-5, atol=1e-9
    )


devices = get_test_devices()

add_function_test(
    TestDrakeContactLaw,
    "test_impulse_matches_reference",
    test_impulse_matches_reference,
    devices=devices,
)
add_function_test(
    TestDrakeContactLaw,
    "test_derivative_matches_reference",
    test_derivative_matches_reference,
    devices=devices,
)
add_function_test(
    TestDrakeContactLaw,
    "test_antiderivative_matches_reference",
    test_antiderivative_matches_reference,
    devices=devices,
)
add_function_test(
    TestDrakeContactLaw,
    "test_antiderivative_is_zero_at_rest",
    test_antiderivative_is_zero_at_rest,
    devices=devices,
)
add_function_test(
    TestDrakeContactLaw,
    "test_derivative_is_finite_difference_of_impulse",
    test_derivative_is_finite_difference_of_impulse,
    devices=devices,
)
add_function_test(
    TestDrakeContactLaw,
    "test_impulse_is_finite_difference_of_antiderivative",
    test_impulse_is_finite_difference_of_antiderivative,
    devices=devices,
)
add_function_test(
    TestDrakeContactLaw,
    "test_dissipation_sweep",
    test_dissipation_sweep,
    devices=devices,
)
add_function_test(
    TestDrakeContactLaw,
    "test_separated_contact_is_inactive",
    test_separated_contact_is_inactive,
    devices=devices,
)
add_function_test(
    TestDrakeContactLaw,
    "test_rigid_and_undamped_limits",
    test_rigid_and_undamped_limits,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
