"""Friction fallback for absent per-shape entries, including real shape IDs."""

import unittest

import numpy as np
import warp as wp

import fixtures
from drake_warp import DrakeParams
from drake_warp.constraints.contact.material import contact_mu_pair
from unittest_utils import add_function_test, get_test_devices


@wp.kernel
def lookup_mu(
    material: wp.array[wp.float32],
    shape0: wp.array[int],
    shape1: wp.array[int],
    fallback: float,
    output: wp.array[wp.float32],
):
    i = wp.tid()
    output[i] = contact_mu_pair(material, shape0[i], shape1[i], fallback)


class TestFrictionLookup(unittest.TestCase):
    def test_short_material_array_bounds_on_cpu(self):
        material = wp.array([0.6], dtype=wp.float32, device="cpu")
        first = wp.array([0, 0, 2, -1], dtype=int, device="cpu")
        second = wp.array([0, 1, 3, 0], dtype=int, device="cpu")
        output = wp.zeros(4, dtype=wp.float32, device="cpu")
        wp.launch(
            lookup_mu,
            dim=4,
            inputs=[material, first, second, 0.3, output],
            device="cpu",
        )
        np.testing.assert_allclose(
            output.numpy(), [0.6, 0.4, 0.3, 0.4], rtol=1e-6
        )


def test_empty_material_array_with_real_contacts(test, device):
    for missing in (False, True):
        scene = fixtures.free_cube(device=device)
        model = scene.newton_model
        model.shape_material_mu = (
            None if missing else wp.zeros(0, dtype=wp.float32, device=device)
        )
        ground, cubes = fixtures.find_shapes(model)
        test.assertGreaterEqual(ground, 0)
        test.assertGreaterEqual(cubes[0], 0)
        contacts = fixtures.make_contacts(
            device,
            1,
            [(ground, cubes[0], (0, 0, 0), (0, 0, -0.02), (0, 0, 1))],
            stiffness=[1000.0],
        )
        pairs = fixtures.build_patches(
            model,
            DrakeParams(max_rigid_contacts=1, contact_friction_fallback=0.3),
        )
        for captured in (False, True):
            with test.subTest(missing=missing, captured=captured):
                if captured:
                    with wp.ScopedCapture(device=device) as capture:
                        fixtures.compute_patches(
                            pairs,
                            scene.newton_state,
                            contacts,
                            control=scene.newton_control,
                            dt=0.01,
                        )
                    wp.capture_launch(capture.graph)
                else:
                    fixtures.compute_patches(
                        pairs,
                        scene.newton_state,
                        contacts,
                        control=scene.newton_control,
                        dt=0.01,
                    )
                data = pairs["contact"].data
                np.testing.assert_array_equal(data.env_pair_total.numpy(), [1])
                np.testing.assert_allclose(
                    data.pair_mu.numpy(), [[0.3]], rtol=1e-6
                )


add_function_test(
    TestFrictionLookup,
    "test_empty_material_array_with_real_contacts",
    test_empty_material_array_with_real_contacts,
    devices=get_test_devices(),
    check_output=False,
)
