"""Root and line-search invariance under changes in objective magnitude."""

import unittest

import numpy as np
import warp as wp

from drake_warp.solve.linesearch import _solve_quadratic_in_unit_interval
from test_drake_line_search import Harness, Problem
from unittest_utils import add_function_test, get_test_devices


@wp.kernel
def _quadratic_roots(coefficients: wp.array[wp.vec3], roots: wp.array[float]):
    i = wp.tid()
    c = coefficients[i]
    roots[i] = _solve_quadratic_in_unit_interval(c[0], c[1], c[2])


class TestLineSearchScaling(unittest.TestCase):
    pass


def test_quadratic_scale_and_degeneracy(test, device):
    cases = [
        ((1, -1, 0.16), 0.2),  # Two roots; choose the smaller one.
        ((1, -1, 0.25), 0.5),  # Double root.
        ((1, 0, 0), 0.0),
        ((1, -2, 1), 1.0),
        ((0, 2, -1), 0.5),
        ((1e-10, 2, -1), 0.5),  # Linear limit on this interval.
        ((1, 0, 1), -1),
        ((0, 0, 1), -1),
        ((0, 0, 0), -1),
        ((1, -1, 0.2501), -1),  # Negative discriminant beyond roundoff.
        ((1, -4, 3), 1.0),
        ((1, -5, 6), -1),  # Both real roots outside the interval.
    ]
    coefficients, expected = [], []
    for scale in (1e-30, 1e-15, 1.0, 1e15, 1e30):
        for c, root in cases:
            coefficients.append(np.array(c) * scale)
            expected.append(root)
    for c in ((np.nan, 1, 1), (1, np.inf, 1), (1, 1, -np.inf)):
        coefficients.append(c)
        expected.append(-1)
    data = wp.array(
        np.asarray(coefficients, dtype=np.float32), dtype=wp.vec3, device=device
    )
    roots = wp.empty(len(expected), dtype=float, device=device)
    wp.launch(_quadratic_roots, len(expected), [data, roots], device=device)
    np.testing.assert_allclose(roots.numpy(), expected, rtol=0, atol=4e-7)


def test_line_search_is_invariant_to_objective_scale(test, device):
    problems = []
    scales = (1e-25, 1e-15, 1.0, 1e15, 1e25)
    for scale in scales:
        # dℓ/dα = scale*(α³ + 0.2*α - 0.5), a strictly increasing slope.
        problems.append(
            Problem(
                k=np.array([scale]),
                v0=np.zeros(1),
                v=np.zeros(1),
                dv=np.ones(1),
                mom_a=0.2 * scale,
                mom_b=-0.5 * scale,
            )
        )
    harness = Harness(device, len(problems), 1, 32)
    roots, status, _ = harness.run(problems)
    reference = problems[2].reference_root(1.0)
    np.testing.assert_array_equal(status, 0)
    np.testing.assert_allclose(roots, reference, rtol=0, atol=2e-5)
    for problem, root in zip(problems, roots, strict=True):
        test.assertLess(abs(problem.slope(root)) / -problem.slope(0), 2e-5)


add_function_test(
    TestLineSearchScaling,
    "test_quadratic_scale_and_degeneracy",
    test_quadratic_scale_and_degeneracy,
    devices=get_test_devices(),
)
add_function_test(
    TestLineSearchScaling,
    "test_line_search_is_invariant_to_objective_scale",
    test_line_search_is_invariant_to_objective_scale,
    devices=get_test_devices(),
)


def test_nonfinite_slopes_reject_the_step(test, device):
    """A nonfinite initial or endpoint slope cannot update velocity."""
    problems = [
        Problem(
            k=np.zeros(1),
            v0=np.zeros(1),
            v=np.zeros(1),
            dv=np.ones(1),
            mom_a=1.0,
            mom_b=float("nan"),
        ),
        Problem(
            k=np.array([1e38]),
            v0=np.zeros(1),
            v=np.zeros(1),
            dv=np.array([2.0]),
            mom_a=0.0,
            mom_b=-0.5,
        ),
    ]
    roots, status, _ = Harness(device, 2, 1, 32).run(problems)
    np.testing.assert_array_equal(roots, 0)
    np.testing.assert_array_equal(status, -2)


add_function_test(
    TestLineSearchScaling,
    "test_nonfinite_slopes_reject_the_step",
    test_nonfinite_slopes_reject_the_step,
    devices=get_test_devices(),
)
