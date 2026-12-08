# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Modified for DrakeWarp.

"""How SolverDrake reads `model.gravity`.

The gravity array holds one vector per local world followed by a final entry
for global world ``-1``, so a body's world index selects its gravity directly.

Provenance: `test_global_body_uses_global_gravity` is adapted from
`test_global_gravity_bodies` in `newton/tests/test_runtime_gravity.py` (Newton
1.8.0.dev0, commit 7db1044d), and the converged-world scene reuses that
module's three-world builder.
"""

from __future__ import annotations

import unittest

import newton
import numpy as np
import warp as wp

from drake_warp import SolverDrake
from unittest_utils import (
    StdOutCapture,
    add_function_test,
    get_test_devices,
)


class TestDrakeGravity(unittest.TestCase):
    """See the module docstring."""


# Adapted from newton/tests/test_runtime_gravity.py `test_global_gravity_bodies`.
def test_global_body_uses_global_gravity(test, device):
    """Accelerate a world -1 body under the global gravity, not world 0's."""
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -2.0))
    inertia = wp.mat33(np.eye(3))
    global_body = builder.add_body(mass=1.0, inertia=inertia)
    builder.begin_world(gravity=(0.0, 0.0, -5.0))
    local_body = builder.add_body(mass=1.0, inertia=inertia)
    builder.end_world()
    model = builder.finalize(device=device)
    np.testing.assert_array_equal(model.body_world.numpy(), (-1, 0))

    state_in, state_out = model.state(), model.state()
    solver = SolverDrake(model)
    solver.step(state_in, state_out, model.control(), None, 0.1)

    body_qd = state_out.body_qd.numpy()
    test.assertAlmostEqual(body_qd[global_body, 2], -0.2, places=6)
    test.assertAlmostEqual(body_qd[local_body, 2], -0.5, places=6)


def test_global_body_reaction_uses_global_gravity(test, device):
    """Report a zero parent wrench for a free global body in free fall.

    The reaction subtracts the same gravity free motion applied; reading a
    different world's gravity would leave a spurious supporting force.
    """
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -2.0))
    inertia = wp.mat33(np.eye(3))
    global_body = builder.add_body(mass=1.0, inertia=inertia)
    builder.begin_world(gravity=(0.0, 0.0, -5.0))
    builder.add_body(mass=1.0, inertia=inertia)
    builder.end_world()
    model = builder.finalize(device=device)

    state_in, state_out = model.state(), model.state()
    solver = SolverDrake(model)
    observables = solver.observables(kinds={"body_parent_f"})
    solver.step(
        state_in, state_out, model.control(), None, 0.1, observables=observables
    )

    np.testing.assert_allclose(
        observables.body_parent_f.numpy()[global_body], np.zeros(6), atol=1e-5
    )


def test_converged_world_emits_no_factorization_warning(test, device):
    """Step a zero-gravity world beside falling ones without a fallback warning.

    A resting body under zero gravity has a zero gradient, so its world is
    converged before the first Newton iteration and never factors a Hessian.
    The unpack must skip that world instead of reading a solution it never
    wrote and reporting a failed factorization.
    """
    world_builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    world_builder.default_shape_cfg.density = 1000.0
    body = world_builder.add_body()
    world_builder.add_shape_box(body, hx=0.5, hy=0.5, hz=0.5)
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81))
    builder.replicate(world_builder, 3)
    model = builder.finalize(device=device)
    solver = SolverDrake(model)
    for world, gz in enumerate((0.0, -4.905, -9.81)):
        model.set_gravity((0.0, 0.0, gz), world=world)

    state_in, state_out = model.state(), model.state()
    capture = StdOutCapture()
    capture.begin()
    try:
        for _ in range(3):
            state_in.clear_forces()
            solver.step(state_in, state_out, model.control(), None, 0.01)
            state_in, state_out = state_out, state_in
        wp.synchronize_device(device)
    finally:
        output = capture.end()
    test.assertNotIn("factorization failed", output)

    body_qd = state_in.body_qd.numpy()
    np.testing.assert_allclose(
        body_qd[:, 2], (0.0, -4.905 * 0.03, -9.81 * 0.03), atol=1e-5
    )


devices = get_test_devices()

add_function_test(
    TestDrakeGravity,
    "test_global_body_uses_global_gravity",
    test_global_body_uses_global_gravity,
    devices=devices,
)
add_function_test(
    TestDrakeGravity,
    "test_global_body_reaction_uses_global_gravity",
    test_global_body_reaction_uses_global_gravity,
    devices=devices,
)
# The test captures stdout itself; a second capture nested inside the
# runner's would redirect the wrong descriptor.
add_function_test(
    TestDrakeGravity,
    "test_converged_world_emits_no_factorization_warning",
    test_converged_world_emits_no_factorization_warning,
    devices=devices,
    check_output=False,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
