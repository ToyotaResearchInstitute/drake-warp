"""Reject invalid normals before patch allocation and normalize valid scales."""

import unittest

import numpy as np
import warp as wp

import fixtures
from drake_warp import DrakeParams
from unittest_utils import add_function_test, get_test_devices


class TestContactNormals(unittest.TestCase):
    pass


def test_invalid_normal_does_not_consume_patch_capacity(test, device):
    scene = fixtures.two_cubes(device=device, num_worlds=2)
    model = scene.newton_model
    shape_body = model.shape_body.numpy()
    ground = int(np.flatnonzero(shape_body < 0)[0])
    shapes = [int(np.flatnonzero(shape_body == b)[0]) for b in (0, 1)]
    contacts = fixtures.make_contacts(
        device,
        2,
        [
            (ground, shape, (0, 0, 0), (0, 0, -0.02), (0, 0, 1))
            for shape in shapes
        ],
        stiffness=[1000.0, 1000.0],
    )
    # Two contacts are scannable (two worlds), but only one patch fits in world
    # zero. An invalid normal on the lower pair ID must not hide the valid pair.
    pairs = fixtures.build_patches(model, DrakeParams(max_rigid_contacts=1))
    data = pairs["contact"].data

    def build():
        fixtures.compute_patches(
            pairs,
            scene.newton_state,
            contacts,
            control=scene.newton_control,
            dt=0.01,
        )

    contacts.rigid_contact_normal.assign(
        np.array([[0, 0, 0], [0, 0, 1]], np.float32)
    )
    build()
    with wp.ScopedCapture(device=device) as capture:
        build()
    for captured in (False, True):
        for invalid in ((0, 0, 0), (np.nan, 0, 1), (0, np.inf, 1)):
            for scale in (1e-30, 1.0, 1e30):
                with test.subTest(
                    captured=captured, invalid=invalid, scale=scale
                ):
                    contacts.rigid_contact_normal.assign(
                        np.array(
                            [invalid, (scale, -2 * scale, 3 * scale)],
                            np.float32,
                        )
                    )
                    if captured:
                        wp.capture_launch(capture.graph)
                    else:
                        build()
                    np.testing.assert_array_equal(
                        data.env_pair_invalid.numpy(), [1, 0]
                    )
                    np.testing.assert_array_equal(
                        data.env_pair_requested.numpy(), [1, 0]
                    )
                    np.testing.assert_array_equal(
                        data.env_pair_total.numpy(), [1, 0]
                    )
                    np.testing.assert_array_equal(
                        data.env_pair_dropped.numpy(), 0
                    )
                    active = data.patch_pair_count_eff.numpy()[0] > 0
                    np.testing.assert_array_equal(
                        pairs.slots.body_b_local.numpy()[0, active], [1]
                    )
                    np.testing.assert_array_equal(
                        data.pair_source_contact.numpy()[0, :1], [1]
                    )
                    np.testing.assert_allclose(
                        data.pair_nhat_AB_W.numpy()[0, 0],
                        np.array([1, -2, 3]) / np.sqrt(14),
                        rtol=2e-7,
                    )
                    test.assertTrue(np.isfinite(data.pair_phi0.numpy()[0, 0]))
    contacts.rigid_contact_normal.zero_()
    wp.capture_launch(capture.graph)
    np.testing.assert_array_equal(data.env_pair_invalid.numpy(), [2, 0])
    np.testing.assert_array_equal(data.env_pair_total.numpy(), 0)
    contacts.rigid_contact_count.zero_()
    wp.capture_launch(capture.graph)
    for field in (
        data.env_pair_invalid,
        data.env_pair_requested,
        data.env_pair_total,
        data.env_pair_dropped,
    ):
        np.testing.assert_array_equal(field.numpy(), 0)


add_function_test(
    TestContactNormals,
    "test_invalid_normal_does_not_consume_patch_capacity",
    test_invalid_normal_does_not_consume_patch_capacity,
    devices=get_test_devices(),
    check_output=False,
)
