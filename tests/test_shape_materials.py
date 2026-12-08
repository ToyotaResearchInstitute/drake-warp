"""Physical material mixing, explicit opt-in, and equivalent authoring paths."""

import unittest
from types import SimpleNamespace

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import DrakeParams, SolverDrake
from drake_warp.constraints.contact.material import (
    infer_contact_mu_fallback,
    resolve_shape_materials,
)
from unittest_utils import add_function_test, get_test_devices


def _model(device, *, register=True):
    builder = newton.ModelBuilder()
    if register:
        SolverDrake.register_custom_attributes(builder)
        SolverDrake.register_custom_attributes(builder)
    body = builder.add_body()
    for i, parent in enumerate((body, -1)):
        builder.add_shape_sphere(
            parent,
            radius=0.1,
            cfg=builder.ShapeConfig(
                ke=(1200.0, 3600.0)[i], kd=37.0, mu=(0.6, 0.9)[i]
            ),
            custom_attributes={
                "drake:contact_dissipation": (2.0, 6.0)[i],
                "drake:friction_dynamic": (0.2, 0.4)[i],
            }
            if register
            else None,
        )
    return builder.finalize(device=device)


class TestShapeMaterials(unittest.TestCase):
    def test_material_read_error_is_not_an_absent_material(self):
        class UnreadableArray:
            def numpy(self):
                raise RuntimeError("material transfer failed")

        model = SimpleNamespace(shape_material_mu=UnreadableArray())
        with self.assertRaisesRegex(RuntimeError, "material transfer failed"):
            infer_contact_mu_fallback(model, 0.5)
        model.shape_material_mu = None
        self.assertEqual(infer_contact_mu_fallback(model, 0.5), 0.5)

    def test_parameter_opt_in_is_boolean(self):
        for invalid in (0, 1, "yes", None):
            with self.assertRaisesRegex(ValueError, "must be a bool"):
                DrakeParams(use_shape_materials=invalid)

    def test_builder_and_usd_author_the_same_values(self):
        from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        body = UsdGeom.Xform.Define(stage, "/body")
        UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        for i, path in enumerate(("/body/shape", "/ground")):
            shape = UsdGeom.Sphere.Define(stage, path)
            shape.CreateRadiusAttr(0.1)
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
            for name, value in (
                ("contact_dissipation", (2.0, 6.0)[i]),
                ("friction_dynamic", (0.2, 0.4)[i]),
            ):
                shape.GetPrim().CreateAttribute(
                    f"drake:{name}", Sdf.ValueTypeNames.Float
                ).Set(value)
            material = UsdShade.Material.Define(stage, f"/material{i}")
            physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
            physics.CreateStaticFrictionAttr((0.6, 0.9)[i])
            physics.CreateDynamicFrictionAttr((0.6, 0.9)[i])
            material.GetPrim().CreateAttribute(
                "newton:contactStiffness", Sdf.ValueTypeNames.Float
            ).Set((1200.0, 3600.0)[i])
            UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(
                material, materialPurpose="physics"
            )
        builder = newton.ModelBuilder()
        SolverDrake.register_custom_attributes(builder)
        builder.add_usd(stage)
        imported = builder.finalize(device="cpu")
        direct = _model("cpu")
        # Compare by stiffness so importer shape ordering is immaterial.
        for model in (direct, imported):
            order = np.argsort(model.shape_material_ke.numpy())
            for actual, expected in (
                (model.shape_material_ke, [1200, 3600]),
                (model.shape_material_mu, [0.6, 0.9]),
                (model.drake.contact_dissipation, [2, 6]),
                (model.drake.friction_dynamic, [0.2, 0.4]),
            ):
                np.testing.assert_allclose(actual.numpy()[order], expected)
            resolve_shape_materials(model, True)

    def test_invalid_authored_parameters_are_rejected(self):
        model = _model("cpu")
        for arr, bad in (
            (model.shape_material_ke, 0),
            (model.shape_material_ke, np.inf),
            (model.drake.contact_dissipation, -2),
            (model.drake.contact_dissipation, np.nan),
            (model.drake.friction_dynamic, 0.7),
        ):
            original = arr.numpy()
            values = original.copy()
            values[0] = bad
            arr.assign(values)
            with self.assertRaises(ValueError):
                resolve_shape_materials(model, True)
            # Opt-out never interprets these solver-specific materials.
            resolve_shape_materials(model, False)
            arr.assign(original)


def test_point_material_mixing_and_replay(test, device):
    model = _model(device)
    state = model.state()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    # Shape 0 belongs to B; n points from B into the static shape.
    contacts = fixtures.make_contacts(
        device, 1, [(0, 1, (0, 0, 0), (0, 0, -0.02), (0, 0, 1))]
    )
    control = model.control()
    for enabled in (False, True):
        pairs = fixtures.build_patches(
            model, DrakeParams(use_shape_materials=enabled)
        )
        data = pairs["contact"].data

        def build(pairs=pairs):
            fixtures.compute_patches(
                pairs, state, contacts, control=control, dt=0.01
            )

        build()
        with wp.ScopedCapture(device=device) as capture:
            build()
        for captured in (False, True):
            with test.subTest(enabled=enabled, captured=captured):
                if captured:
                    wp.capture_launch(capture.graph)
                else:
                    build()
                test.assertAlmostEqual(
                    float(data.pair_stiffness.numpy()[0, 0]),
                    900 if enabled else 1e5,
                )
                test.assertAlmostEqual(
                    float(data.pair_dissipation.numpy()[0, 0]),
                    3 if enabled else 10,
                )
                test.assertAlmostEqual(
                    float(data.pair_mu.numpy()[0, 0]), 0.72, places=6
                )
                test.assertAlmostEqual(
                    float(data.pair_mu_dynamic.numpy()[0, 0]),
                    4 / 15 if enabled else 0.72,
                    places=6,
                )
                # k0/(k0+k1) = 1/4, so p_WoC_W = 3/4 * (-.02 z).
                np.testing.assert_allclose(
                    data.pair_p_BcmC_W.numpy()[0, 0],
                    [0, 0, -0.015 if enabled else -0.01],
                    atol=1e-8,
                )
        if enabled:
            model.shape_material_ke.assign(np.array([3600, 3600], np.float32))
            model.drake.contact_dissipation.assign(np.array([4, 6], np.float32))
            model.drake.friction_dynamic.assign(np.array([0, 0.4], np.float32))
            resolve_shape_materials(model, True)
            wp.capture_launch(capture.graph)
            test.assertAlmostEqual(
                float(data.pair_stiffness.numpy()[0, 0]), 1800
            )
            test.assertAlmostEqual(
                float(data.pair_dissipation.numpy()[0, 0]), 5
            )
            test.assertEqual(float(data.pair_mu_dynamic.numpy()[0, 0]), 0)


def test_missing_attributes_and_hydroelastic_override(test, device):
    for register in (False, True):
        model = _model(device, register=register)
        state = model.state()
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        for hydro_stiffness in (0.0, 42.0):
            contacts = fixtures.make_contacts(
                device,
                1,
                [(0, 1, (0, 0, 0), (0, 0, -0.02), (0, 0, 1))],
                stiffness=[hydro_stiffness],
            )
            pairs = fixtures.build_patches(
                model, DrakeParams(use_shape_materials=True)
            )
            data, _ = fixtures.compute_patches(
                pairs, state, contacts, control=model.control(), dt=0.01
            )
            test.assertAlmostEqual(
                float(data.pair_stiffness.numpy()[0, 0]), hydro_stiffness or 900
            )
            test.assertAlmostEqual(
                float(data.pair_dissipation.numpy()[0, 0]),
                3 if register and not hydro_stiffness else 10,
            )
            test.assertAlmostEqual(
                float(data.pair_mu_dynamic.numpy()[0, 0]),
                4 / 15 if register else 0.72,
                places=6,
            )
            if hydro_stiffness:
                np.testing.assert_allclose(
                    data.pair_p_BcmC_W.numpy()[0, 0], [0, 0, -0.01], atol=1e-8
                )


def test_shape_notification_validation_and_aliasing(test, device):
    model = _model(device)
    solver = SolverDrake(model, config=DrakeParams(use_shape_materials=True))
    model.drake.contact_dissipation.fill_(-2.0)
    with test.assertRaisesRegex(ValueError, "contact_dissipation"):
        solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
    model.drake.contact_dissipation.fill_(-1.0)
    model.drake.friction_dynamic.fill_(-1.0)
    solver.notify_model_changed(newton.ModelFlags.SHAPE_PROPERTIES)
    test.assertIs(
        solver.contact.contact_shape_dissipation,
        model.drake.contact_dissipation,
    )
    test.assertIs(
        solver.contact.contact_shape_mu_dynamic, model.drake.friction_dynamic
    )


for name, fn in (
    (
        "test_shape_notification_validation_and_aliasing",
        test_shape_notification_validation_and_aliasing,
    ),
    (
        "test_point_material_mixing_and_replay",
        test_point_material_mixing_and_replay,
    ),
    (
        "test_missing_attributes_and_hydroelastic_override",
        test_missing_attributes_and_hydroelastic_override,
    ),
):
    add_function_test(
        TestShapeMaterials,
        name,
        fn,
        devices=get_test_devices(),
        check_output=False,
    )
