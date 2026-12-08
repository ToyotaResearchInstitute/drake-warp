"""Validate body flag transitions before mutating solver runtime state."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import DrakeParams
from drake_warp.solver import SolverDrake
from unittest_utils import add_function_test, get_test_devices


class TestBodyNotificationValidation(unittest.TestCase):
    def test_nonreplicated_kinematic_transition_is_transactional(self):
        """Reject inconsistent replicated body roles before any refresh."""
        model = fixtures.free_cube(device="cpu", num_worlds=2).newton_model
        flags = model.body_flags.numpy()
        flags[0] = int(newton.BodyFlags.KINEMATIC)
        model.body_flags.assign(flags)
        stages = SimpleNamespace(
            model=model,
            config=DrakeParams(),
            convex_solve=Mock(),
            dynamics=Mock(),
            contact=Mock(),
        )
        with self.assertRaisesRegex(NotImplementedError, "replicated"):
            SolverDrake.notify_model_changed(stages, newton.ModelFlags.ALL)
        stages.convex_solve.refresh_dof_constraint_gates.assert_not_called()
        stages.dynamics.refresh_kinematic_bodies.assert_not_called()
        stages.contact.refresh_kinematic_bodies.assert_not_called()

    def test_kinematic_mimic_transition_is_transactional(self):
        """Reject kinematic mimic leaders and followers before any refresh."""
        for body in (0, 1):
            model = fixtures.kinematic_mimic_model(device="cpu")
            flags = model.body_flags.numpy()
            flags[:] = int(newton.BodyFlags.DYNAMIC)
            model.body_flags.assign(flags)
            stages = SimpleNamespace(
                model=model,
                config=DrakeParams(),
                convex_solve=Mock(),
                dynamics=Mock(),
                contact=Mock(),
            )
            flags[body:] = int(newton.BodyFlags.KINEMATIC)
            model.body_flags.assign(flags)
            with self.assertRaisesRegex(NotImplementedError, "mimic"):
                SolverDrake.notify_model_changed(
                    stages,
                    newton.ModelFlags.BODY_PROPERTIES
                    | newton.ModelFlags.JOINT_DOF_PROPERTIES,
                )
            stages.convex_solve.refresh_dof_constraint_gates.assert_not_called()
            stages.dynamics.refresh_kinematic_bodies.assert_not_called()
            stages.contact.refresh_kinematic_bodies.assert_not_called()
            # Restoring supported flags makes the same notification usable.
            flags[:] = int(newton.BodyFlags.DYNAMIC)
            model.body_flags.assign(flags)
            SolverDrake.notify_model_changed(
                stages, newton.ModelFlags.BODY_PROPERTIES
            )
            stages.dynamics.refresh_kinematic_bodies.assert_called_once()
            stages.contact.refresh_kinematic_bodies.assert_called_once()


def test_failed_notification_preserves_captured_state(test, device):
    """Rejected body updates leave device arrays and graphs intact."""
    model = fixtures.kinematic_mimic_model(device=device)
    model.gravity.zero_()
    flags = model.body_flags.numpy()
    flags[:] = int(newton.BodyFlags.DYNAMIC)
    model.body_flags.assign(flags)
    solver = SolverDrake(model)
    state, output = model.state(), model.state()
    state.joint_qd.assign(np.array([1.0, 0.0], dtype=np.float32))
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    control = model.control()
    solver.step(state, output, control, None, 0.005)
    solver.reset_runtime_state()
    with wp.ScopedCapture(device=device) as capture:
        solver.step(state, output, control, None, 0.005)
    wp.capture_launch(capture.graph)
    expected = output.joint_qd.numpy().copy()
    arrays = (
        solver.free_motion.dof_kinematic,
        solver.dynamics.body_cols,
        solver.contact._patch_table.body_pair_to_pair_id,
        solver.contact._patch_table.pair_body_b_local,
        solver.contact._patch_table.pair_body_a_local,
    )
    snapshots = [array.numpy().copy() for array in arrays]
    for body in (0, 1):
        flags[body:] = int(newton.BodyFlags.KINEMATIC)
        model.body_flags.assign(flags)
        with test.assertRaisesRegex(NotImplementedError, "mimic"):
            solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
        for array, snapshot in zip(arrays, snapshots, strict=True):
            np.testing.assert_array_equal(array.numpy(), snapshot)
        flags[:] = int(newton.BodyFlags.DYNAMIC)
        model.body_flags.assign(flags)
        solver.reset_runtime_state()
        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(
            output.joint_qd.numpy(), expected, rtol=1.0e-6, atol=1.0e-6
        )


add_function_test(
    TestBodyNotificationValidation,
    "test_failed_notification_preserves_captured_state",
    test_failed_notification_preserves_captured_state,
    devices=get_test_devices(),
)


if __name__ == "__main__":
    unittest.main()
