"""Verify omitted controls use the reusable model defaults."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import SolverDrake
from unittest_utils import add_function_test, get_test_devices


class TestDrakeDefaultControl(unittest.TestCase):
    def test_omitted_control_uses_model_defaults_without_allocation(self):
        """Pass reusable default targets and effort through every step stage."""
        control = SimpleNamespace(
            joint_target_q=object(),
            joint_target_qd=object(),
            joint_act=object(),
        )
        solver = SolverDrake.__new__(SolverDrake)
        solver.model = Mock()
        solver._default_control = control
        solver._coupling_history = ()
        solver.dynamics = Mock()
        solver.body_pair_constraints = Mock()
        solver.convex_solve = Mock()
        solver.body_reactions = Mock()
        solver.free_motion = Mock()
        state = SimpleNamespace(requires_grad=False, body_qd=object())
        with patch("drake_warp.solver.integrate_positions"):
            for _ in range(2):
                solver.step(state, state, None, None, 0.005)
                self.assertIs(
                    solver.dynamics.compute.call_args.args[1], control
                )
                args = solver.convex_solve.solve.call_args.kwargs
                self.assertIs(args["joint_target_q"], control.joint_target_q)
                self.assertIs(args["joint_target_vel"], control.joint_target_qd)
                self.assertIs(args["joint_act"], control.joint_act)
        solver.model.control.assert_not_called()


def test_default_control_eager_and_graph(test, device):
    """Match explicit defaults eagerly and read live model targets on replay."""
    model = fixtures.pendulum_pd(device=device).newton_model
    model.gravity.zero_()
    model.joint_target_q.fill_(0.6)
    solver = SolverDrake(model)
    state, eager, explicit, replay = (model.state() for _ in range(4))
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    solver.step(state, eager, None, None, 0.005)
    solver.reset_runtime_state()
    solver.step(state, explicit, model.control(), None, 0.005)
    np.testing.assert_allclose(
        eager.joint_qd.numpy(), explicit.joint_qd.numpy()
    )
    solver.reset_runtime_state()
    with wp.ScopedCapture(device=device) as capture:
        solver.step(state, replay, None, None, 0.005)
    model.joint_target_q.fill_(1.0)
    wp.capture_launch(capture.graph)
    solver.reset_runtime_state()
    solver.step(state, eager, None, None, 0.005)
    np.testing.assert_allclose(
        replay.joint_qd.numpy(), eager.joint_qd.numpy(), rtol=1e-5
    )
    test.assertGreater(abs(float(eager.joint_qd.numpy()[0])), 0.0)

    in_place = model.state()
    in_place.joint_q.assign(state.joint_q)
    in_place.joint_qd.assign(state.joint_qd)
    solver.reset_runtime_state()
    solver.step(in_place, in_place, None, None, 0.005)
    for name in ("joint_q", "joint_qd", "body_q", "body_qd"):
        np.testing.assert_allclose(
            getattr(in_place, name).numpy(),
            getattr(eager, name).numpy(),
            rtol=1e-5,
            atol=1e-7,
        )


add_function_test(
    TestDrakeDefaultControl,
    "test_default_control_eager_and_graph",
    test_default_control_eager_and_graph,
    devices=get_test_devices(),
)
