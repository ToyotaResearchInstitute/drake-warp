"""Exercise the friction interpolant independently of the CUDA solver."""

import unittest

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import SolverDrake
from drake_warp.constraints.contact.patches.kernels import _stribeck_coefficient
from unittest_utils import add_function_test, get_test_devices


@wp.kernel
def _sample_curve(
    speeds: wp.array[float], ratio: float, result: wp.array[float]
):
    i = wp.tid()
    result[i] = _stribeck_coefficient(speeds[i], 0.6666667, 0.6666667 * ratio)


class TestFrictionInterpolant(unittest.TestCase):
    def test_bounds_endpoints_and_monotonicity(self):
        """Keep friction between its endpoints for accepted ratios."""
        speeds = np.concatenate(([0.0], np.logspace(-7, 30, 500))).astype(
            np.float32
        )
        source = wp.array(speeds, dtype=float, device="cpu")
        result = wp.empty(len(speeds), dtype=float, device="cpu")
        mu_s = np.float32(0.6666667)
        for ratio in (1.0, 0.5, 0.001, 1.0e-8):
            with self.subTest(ratio=ratio):
                wp.launch(
                    _sample_curve,
                    len(speeds),
                    inputs=[source, ratio, result],
                    device="cpu",
                )
                values = result.numpy()
                mu_d = np.float32(ratio) * mu_s
                self.assertTrue(np.isfinite(values).all())
                self.assertTrue((values >= mu_d).all())
                self.assertTrue((values <= mu_s).all())
                self.assertAlmostEqual(float(values[0]), float(mu_s), places=6)
                self.assertAlmostEqual(float(values[-1]), float(mu_d), places=6)
                self.assertTrue((np.diff(values) <= 1.0e-7).all())

    def test_transition_continuity(self):
        """Preserve a smooth transition around ten stiction speeds."""
        source = wp.array([9.999, 10.0, 10.001], dtype=float, device="cpu")
        result = wp.empty(3, dtype=float, device="cpu")
        wp.launch(
            _sample_curve, 3, inputs=[source, 0.001, result], device="cpu"
        )
        values = result.numpy()
        self.assertLess(float(np.max(np.abs(np.diff(values)))), 0.001)
        self.assertAlmostEqual(
            float(values[0] + values[2]), float(2 * values[1]), places=6
        )


def test_low_ratio_contact_solve(test, device):
    """Oppose slip with PSD contact curvature at tiny ratios."""
    for ratio in (0.001, 1.0e-8):
        scene = fixtures.free_cube(device=device)
        model = scene.newton_model
        model.gravity.zero_()
        state, output = model.state(), model.state()
        q = state.joint_q.numpy()
        q[2] = 0.01
        state.joint_q.assign(q)
        state.joint_qd.assign(np.array([0.1, 0, 0, 0, 0, 0], dtype=np.float32))
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        solver = SolverDrake(
            model,
            config=SolverDrake.Config(
                max_rigid_contacts=8,
                contact_mu_dynamic_ratio=ratio,
                contact_stiction_tolerance=0.0001,
            ),
        )
        contacts = fixtures.make_contacts(
            device, 8, [(1, 0, (0, 0, 0), (0, 0, -0.02), (0, 0, 1))]
        )
        solver.step(state, output, model.control(), contacts, 0.005)
        test.assertTrue(np.isfinite(output.joint_qd.numpy()).all())
        test.assertTrue(solver.last_solve_result.converged_env.numpy().all())
        test.assertEqual(int(solver.contact.data.env_pair_total.numpy()[0]), 1)
        test.assertGreaterEqual(
            float(solver.contact.data.pair_mu_net.numpy()[0, 0]), 0.0
        )
        test.assertLessEqual(
            float(solver.contact.pair_gamma_W.numpy()[0, 0, 0]), 0.0
        )
        test.assertLessEqual(
            float(output.joint_qd.numpy()[0]), float(np.float32(0.1)) + 1.0e-7
        )
        slot = int(solver.contact.data.pair_patch.numpy()[0, 0])
        tangent_curvature = solver.convex_solve.pool["G_vv"].numpy()[
            0, slot, :2, :2
        ]
        test.assertGreaterEqual(
            float(np.linalg.eigvalsh(tangent_curvature).min()), -1.0e-6
        )


add_function_test(
    TestFrictionInterpolant,
    "test_low_ratio_contact_solve",
    test_low_ratio_contact_solve,
    devices=get_test_devices(),
)


if __name__ == "__main__":
    unittest.main()
