"""Prescribed bodies give geometry and velocity, no inverse inertia."""

import unittest

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import DrakeParams, SolverDrake
from unittest_utils import add_function_test, get_test_devices


class TestPrescribedInertia(unittest.TestCase):
    pass


def test_contact_weight_ignores_prescribed_mass(test, device):
    for factory in (fixtures.kinematic_slider, fixtures.animated_base_platform):
        scene = factory(device=device)
        model = scene.newton_model
        solver = SolverDrake(model, config=DrakeParams(max_rigid_contacts=8))
        pairs = solver.body_pair_constraints
        test.assertEqual(solver.dynamics.body_cols.numpy()[0], 0)
        contacts = fixtures.make_contacts(
            device,
            1,
            [(0, 1, (0, 0, 0.02), (0, 0, -0.03), (0, 0, 1))],
            stiffness=[1000.0],
        )
        state, control = model.state(), model.control()
        fixtures.compute_patches(
            pairs, state, contacts, control=control, dt=0.01
        )
        with wp.ScopedCapture(device=device) as capture:
            fixtures.compute_patches(
                pairs, state, contacts, control=control, dt=0.01
            )
        masses = model.body_mass.numpy()
        expected = solver.config.contact_sigma * 2.65 / float(masses[1])
        for captured in (False, True):
            for mass in (1.0, 1e-12, 1e6):
                with test.subTest(
                    model=factory.__name__, captured=captured, mass=mass
                ):
                    masses[0] = mass
                    model.body_mass.assign(masses)
                    if captured:
                        wp.capture_launch(capture.graph)
                    else:
                        fixtures.compute_patches(
                            pairs, state, contacts, control=control, dt=0.01
                        )
                    data = solver.contact.data
                    active = data.patch_pair_count_eff.numpy() > 0
                    test.assertEqual(np.count_nonzero(active), 1)
                    np.testing.assert_allclose(
                        data.patch_Rt.numpy()[active], expected, rtol=2e-6
                    )


def test_holonomic_weights_ignore_prescribed_inertia(test, device):
    families = (
        ("fixed", "weld"),
        ("revolute", "hinge"),
        ("ball", "ball"),
        ("universal", "universal"),
        ("distance", "distance"),
    )
    for closure, family in families:
        scene = fixtures.closed_boxes(device=device, closure=closure)
        model = scene.newton_model
        flags = model.body_flags.numpy()
        flags[0] = int(newton.BodyFlags.KINEMATIC)
        model.body_flags.assign(flags)
        solver = SolverDrake(model)
        pairs = solver.body_pair_constraints
        member = pairs[family]
        state, control = model.state(), model.control()
        fixtures.compute_patches(pairs, state, None, control=control, dt=0.01)
        baseline = member.data.Rinv.numpy().copy()
        test.assertTrue(np.all(baseline > 0))
        angular = getattr(member.data, "Rinv_ang", None)
        baseline_ang = angular.numpy().copy() if angular is not None else None
        with wp.ScopedCapture(device=device) as capture:
            fixtures.compute_patches(
                pairs, state, None, control=control, dt=0.01
            )
        masses = model.body_mass.numpy()
        inertias = model.body_inertia.numpy()
        for captured in (False, True):
            for value in (1.0, 1e-12, 1e6):
                with test.subTest(
                    family=family, captured=captured, inertia=value
                ):
                    masses[0] = value
                    inertias[0] = value * np.eye(3)
                    model.body_mass.assign(masses)
                    model.body_inertia.assign(inertias)
                    if captured:
                        wp.capture_launch(capture.graph)
                    else:
                        fixtures.compute_patches(
                            pairs, state, None, control=control, dt=0.01
                        )
                    np.testing.assert_array_equal(
                        member.data.Rinv.numpy(), baseline
                    )
                    if angular is not None:
                        np.testing.assert_array_equal(
                            angular.numpy(), baseline_ang
                        )
        # Dynamic inertia still affects the regularization.
        masses[1] *= 2
        inertias[1] *= 2
        model.body_mass.assign(masses)
        model.body_inertia.assign(inertias)
        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(
            member.data.Rinv.numpy(), 2 * baseline, rtol=2e-6
        )
        if angular is not None:
            np.testing.assert_allclose(
                angular.numpy(), 2 * baseline_ang, rtol=2e-6
            )
        # A row with no response on either side cannot produce solved impulses.
        flags[1] = int(newton.BodyFlags.KINEMATIC)
        model.body_flags.assign(flags)
        solver.notify_model_changed(newton.ModelFlags.BODY_PROPERTIES)
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(member.data.Rinv.numpy(), 0)
        np.testing.assert_array_equal(pairs.slots.active.numpy(), 0)


def test_holonomic_weights_ignore_a_prescribed_child(test, device):
    """A closure's weights do not depend on a prescribed child's inertia.

    The prescribed body is the closure joint's child, so the dynamic parent is
    the only body that responds. The weights then stay exactly the same
    however large or small the child's mass and inertia are, while doubling
    the parent's mass and inertia doubles them.
    """
    families = (
        ("fixed", "weld"),
        ("revolute", "hinge"),
        ("ball", "ball"),
        ("universal", "universal"),
        ("distance", "distance"),
    )
    for closure, family in families:
        scene = fixtures.closed_boxes(device=device, closure=closure)
        model = scene.newton_model
        loop = fixtures.loop_joint_index(model)
        child = int(model.joint_child.numpy()[loop])
        parent = int(model.joint_parent.numpy()[loop])
        flags = model.body_flags.numpy()
        flags[child] = int(newton.BodyFlags.KINEMATIC)
        model.body_flags.assign(flags)
        solver = SolverDrake(model)
        pairs = solver.body_pair_constraints
        member = pairs[family]
        state, control = model.state(), model.control()
        masses = model.body_mass.numpy()
        inertias = model.body_inertia.numpy()
        results = []
        for value in (1.0, 1e-12, 1e6):
            masses[child] = value
            inertias[child] = value * np.eye(3)
            model.body_mass.assign(masses)
            model.body_inertia.assign(inertias)
            fixtures.compute_patches(
                pairs, state, None, control=control, dt=0.01
            )
            angular = getattr(member.data, "Rinv_ang", None)
            results.append(
                (
                    member.data.Rinv.numpy().copy(),
                    None if angular is None else angular.numpy().copy(),
                )
            )
        test.assertTrue(np.all(results[0][0] > 0), family)
        with test.subTest(family=family):
            for rinv, rinv_ang in results[1:]:
                np.testing.assert_array_equal(
                    rinv, results[0][0], err_msg=family
                )
                if rinv_ang is not None:
                    np.testing.assert_array_equal(
                        rinv_ang, results[0][1], err_msg=family
                    )
            # Positive control: the parent's own mass and inertia do count.
            masses[parent] *= 2
            inertias[parent] *= 2
            model.body_mass.assign(masses)
            model.body_inertia.assign(inertias)
            fixtures.compute_patches(
                pairs, state, None, control=control, dt=0.01
            )
            np.testing.assert_allclose(
                member.data.Rinv.numpy(), 2 * results[0][0], rtol=2e-6
            )
            angular = getattr(member.data, "Rinv_ang", None)
            if angular is not None:
                np.testing.assert_allclose(
                    angular.numpy(), 2 * results[0][1], rtol=2e-6
                )


for name, function in (
    (
        "test_contact_weight_ignores_prescribed_mass",
        test_contact_weight_ignores_prescribed_mass,
    ),
    (
        "test_holonomic_weights_ignore_prescribed_inertia",
        test_holonomic_weights_ignore_prescribed_inertia,
    ),
    (
        "test_holonomic_weights_ignore_a_prescribed_child",
        test_holonomic_weights_ignore_a_prescribed_child,
    ),
):
    add_function_test(
        TestPrescribedInertia,
        name,
        function,
        devices=get_test_devices(),
        check_output=False,
    )
