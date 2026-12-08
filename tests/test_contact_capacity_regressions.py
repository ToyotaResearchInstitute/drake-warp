"""Count contacts lost before patch allocation as well as pair-capacity loss."""

import unittest

import numpy as np
import warp as wp

import fixtures
from drake_warp import DrakeParams
from unittest_utils import (
    StdOutCapture,
    add_function_test,
    get_test_devices,
)


class TestContactCapacityRegressions(unittest.TestCase):
    pass


def test_distinct_patch_overflow_is_counted(test, device):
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

    output = StdOutCapture()
    output.begin()
    try:
        build()
        with wp.ScopedCapture(device=device) as capture:
            build()
        for captured in (False, True):
            for reverse in (False, True):
                with test.subTest(captured=captured, reversed_input=reverse):
                    contacts.rigid_contact_shape1.assign(
                        np.array(shapes[::-1] if reverse else shapes, np.int32)
                    )
                    if captured:
                        wp.capture_launch(capture.graph)
                    else:
                        build()
                    np.testing.assert_array_equal(
                        data.env_pair_requested.numpy(), [2, 0]
                    )
                    np.testing.assert_array_equal(
                        data.env_pair_total.numpy(), [1, 0]
                    )
                    np.testing.assert_array_equal(
                        data.env_pair_dropped.numpy(), [1, 0]
                    )
                    np.testing.assert_array_equal(
                        data.global_pair_dropped.numpy(), [0]
                    )
                    # Ascending body-pair IDs, followed by contact order within
                    # that patch, determine retention; the input prefix does not.
                    active = data.patch_pair_count_eff.numpy()[0] > 0
                    np.testing.assert_array_equal(
                        pairs.slots.body_b_local.numpy()[0, active], [0]
                    )
        contacts.rigid_contact_count.assign(np.array([3], np.int32))
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(data.global_pair_dropped.numpy(), [1])
        np.testing.assert_array_equal(data.env_pair_dropped.numpy(), [1, 0])
        contacts.rigid_contact_count.zero_()
        wp.capture_launch(capture.graph)
        for field in (
            data.env_pair_requested,
            data.env_pair_total,
            data.env_pair_dropped,
            data.global_pair_dropped,
        ):
            np.testing.assert_array_equal(field.numpy(), 0)
    finally:
        wp.synchronize_device(device)
        text = output.end()
    test.assertIn("env 0 has 2 rigid contacts", text)
    test.assertIn("global prefix", text)


add_function_test(
    TestContactCapacityRegressions,
    "test_distinct_patch_overflow_is_counted",
    test_distinct_patch_overflow_is_counted,
    devices=get_test_devices(),
    check_output=False,
)
