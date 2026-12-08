"""Reject authored physics that the rigid solver cannot represent."""

import unittest

import newton
import numpy as np

import fixtures
from drake_warp import SolverDrake
from drake_warp.intake.support import (
    check_supported_drive_parameters,
    check_supported_model_features,
)
from unittest_utils import add_function_test, get_test_devices


class TestUnsupportedFeatures(unittest.TestCase):
    def test_passive_forces_and_joint_enable(self):
        # DOFs 0-5 are the FREE base, DOF 6 the revolute hinge.
        model = fixtures.floating_base_pd(device="cpu").newton_model
        model.joint_friction.fill_(0.1)
        with self.assertRaisesRegex(NotImplementedError, "joint_friction"):
            check_supported_drive_parameters(model)
        friction = np.zeros(model.joint_dof_count, dtype=np.float32)
        friction[6] = 0.1
        model.joint_friction.assign(friction)
        check_supported_drive_parameters(model)
        model.joint_enabled.fill_(False)
        with self.assertRaisesRegex(NotImplementedError, "disabled"):
            check_supported_model_features(model)
        model.joint_enabled.fill_(True)
        check_supported_model_features(model)

    def test_particles_are_rejected(self):
        builder = newton.ModelBuilder()
        body = builder.add_body(mass=1.0)
        builder.add_shape_sphere(body, radius=0.1)
        builder.add_particle((0, 0, 0), (0, 0, 0), 1.0)
        model = builder.finalize(device="cpu")
        with self.assertRaisesRegex(NotImplementedError, "particles"):
            check_supported_model_features(model)

    def test_mujoco_attributes_are_ignored(self):
        """Attributes in the `mujoco` namespace are not read or rejected."""
        builder = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        body = builder.add_body(mass=1.0)
        builder.add_shape_sphere(body, radius=0.1)
        builder.add_custom_values(
            **{
                "mujoco:equality_constraint_type": 0,
                "mujoco:equality_constraint_body1": body,
                "mujoco:equality_constraint_body2": -1,
            }
        )
        model = builder.finalize(device="cpu")
        check_supported_model_features(model)
        SolverDrake(model)

    def test_proxy_bodies_are_rejected(self):
        model = fixtures.free_cube(device="cpu").newton_model
        flags = model.body_flags.numpy()
        flags[0] |= int(newton.BodyFlags.PROXY)
        model.body_flags.assign(flags)
        with self.assertRaisesRegex(NotImplementedError, "proxy-body"):
            check_supported_model_features(model)


def test_unsupported_notifications_preserve_gates(test, device):
    model = fixtures.pendulum_pd(device=device).newton_model
    solver = SolverDrake(model)
    gate = solver.convex_solve.constraints["drives"].data.enabled
    friction_gate = solver.convex_solve.constraints["friction"].data.enabled
    original = gate.numpy()
    model.joint_target_mode.fill_(int(newton.JointTargetMode.NONE))
    model.joint_friction.fill_(-0.1)
    with test.assertRaisesRegex(ValueError, "joint_friction"):
        solver.notify_model_changed(
            newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES
        )
    np.testing.assert_array_equal(gate.numpy(), original)
    np.testing.assert_array_equal(friction_gate.numpy(), 0)
    model.joint_friction.zero_()
    model.joint_enabled.fill_(False)
    with test.assertRaisesRegex(NotImplementedError, "disabled"):
        solver.notify_model_changed(newton.ModelFlags.JOINT_PROPERTIES)
    with test.assertRaisesRegex(NotImplementedError, "disabled"):
        SolverDrake(model)
    model.joint_enabled.fill_(True)
    solver.notify_model_changed(newton.ModelFlags.JOINT_DOF_PROPERTIES)
    np.testing.assert_array_equal(gate.numpy(), 0)


add_function_test(
    TestUnsupportedFeatures,
    "test_unsupported_notifications_preserve_gates",
    test_unsupported_notifications_preserve_gates,
    devices=get_test_devices(),
)


def test_body_pair_reduced_contacts_are_rejected(test, device):
    """`step` rejects contacts from a pipeline with body-pair reduction.

    The same scene steps normally with an unreduced pipeline.
    """
    model = fixtures.sliding_box_on_ground(device=device)
    solver = SolverDrake(model)
    state, output = model.state(), model.state()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    pipeline.collide(state, contacts)
    solver.step(state, output, None, contacts, 1.0e-3)

    reduced_pipeline = newton.CollisionPipeline(
        model,
        body_pair_reduction=newton.CollisionPipeline.BodyPairReductionConfig(),
    )
    reduced = reduced_pipeline.contacts()
    test.assertTrue(reduced.rigid_contact_body_pair_reduced)
    reduced_pipeline.collide(state, reduced)
    with test.assertRaisesRegex(NotImplementedError, "body-pair-reduced"):
        solver.step(state, output, None, reduced, 1.0e-3)


add_function_test(
    TestUnsupportedFeatures,
    "test_body_pair_reduced_contacts_are_rejected",
    test_body_pair_reduced_contacts_are_rejected,
    devices=get_test_devices(),
)
