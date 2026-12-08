"""Keep synchronization-free device results as the solver diagnostics."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import DrakeParams, SolverDrake, SolveStatus
from unittest_utils import add_function_test, get_test_devices


class TestDrakeDiagnostics(unittest.TestCase):
    def test_reset_exposes_results_without_stale_host_counters(self):
        """Reset device results without stale host-side diagnostics."""
        solver = SolverDrake.__new__(SolverDrake)
        solver.model = SimpleNamespace(joint_qd=object())
        solver.convex_solve = SimpleNamespace(v_flat=object())
        solver.dynamics = Mock()
        with patch("drake_warp.solver.wp.copy"):
            solver.reset_runtime_state()
        for name in (
            "last_contact_count",
            "last_solve_iterations",
            "last_line_search_iterations",
            "last_converged",
            "frame_id",
            "sim_time",
        ):
            self.assertFalse(hasattr(solver, name), name)
        self.assertIsNone(solver.last_solve_result)
        self.assertIsNone(solver.last_dynamics_result)


def test_hessian_freshness_and_assembly_iterate(test, device):
    """A saturated drive changes curvature after the stored Hessian is built."""
    model = fixtures.pendulum_pd(device=device).newton_model
    model.gravity.zero_()
    model.joint_limit_ke.zero_()
    model.joint_target_ke.fill_(10.0)
    model.joint_target_kd.fill_(10.0)
    model.joint_effort_limit.fill_(0.5)
    model.joint_target_q.fill_(0.1)
    solver = SolverDrake(model, config=DrakeParams(newton_max_iterations=1))
    state, output = model.state(), model.state()
    control = model.control()
    h = 0.01
    inertia = (
        float(model.body_inertia.numpy()[-1, 0, 0])
        + float(model.body_mass.numpy()[-1]) * 0.25**2
        + float(model.joint_armature.numpy()[0])
    )
    solver.step(state, output, control, None, h)
    with wp.ScopedCapture(device=device) as capture:
        solver.step(state, output, control, None, h)
    for captured in (False, True):
        for enabled in (True, False):
            mode = (
                newton.JointTargetMode.POSITION
                if enabled
                else newton.JointTargetMode.NONE
            )
            model.joint_target_mode.fill_(int(mode))
            solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
            solver.reset(state, flags=newton.StateFlags.NONE)
            if captured:
                wp.capture_launch(capture.graph)
            else:
                solver.step(state, output, control, None, h)
            result = solver.last_solve_result
            if enabled:
                np.testing.assert_array_equal(
                    result.hessian_iteration.numpy(), [0]
                )
                np.testing.assert_array_equal(
                    result.newton_iterations_env.numpy(), [1]
                )
                # Initial y=1 N·m exceeds e=0.5, so only inertia contributes H.
                np.testing.assert_allclose(
                    result.hessian.numpy(), inertia, rtol=2e-6
                )
                velocity = float(result.v_env.numpy()[0, 0])
                final_force = 1.0 - (10.0 + h * 10.0) * velocity
                test.assertLess(abs(final_force), 0.5)
                final_hessian = inertia + h * (10.0 + h * 10.0)
                test.assertGreater(final_hessian, 2 * inertia)
                test.assertGreater(float(result.alpha.numpy()[0]), 0)
            else:
                # The unchanged matrix is explicitly unavailable in this solve.
                np.testing.assert_array_equal(
                    result.hessian_iteration.numpy(), [-1]
                )
                np.testing.assert_array_equal(
                    result.newton_iterations_env.numpy(), [0]
                )
                np.testing.assert_array_equal(
                    result.line_search_iterations_env.numpy(), [0]
                )
                np.testing.assert_array_equal(result.alpha.numpy(), [0])
                np.testing.assert_array_equal(
                    result.ls_status.numpy(), [SolveStatus.CONVERGED]
                )
                np.testing.assert_array_equal(result.converged_env.numpy(), [1])


add_function_test(
    TestDrakeDiagnostics,
    "test_hessian_freshness_and_assembly_iterate",
    test_hessian_freshness_and_assembly_iterate,
    devices=get_test_devices(),
    check_output=False,
)
