"""The fused array helpers in `drake_warp.math.arrays`.

`zero_many` clears a group of small arrays in one kernel launch; a missed
array leaves stale accumulator state for the next iteration. `copy_many` does
the same for same-dtype `(src, dst)` pairs, and `copy_f32_where` is the masked
copy the solver uses to publish only the entries a flag selects. All three are
checked with ragged lengths, several dtypes and graph capture.
"""

from __future__ import annotations

import unittest

import numpy as np
import warp as wp

from drake_warp.math.arrays import copy_f32_where, copy_many, zero_many
from unittest_utils import add_function_test, get_test_devices


class TestDrakeZeroMany(unittest.TestCase):
    """See the module docstring."""


def test_zeros_every_array(test, device, count):
    """`zero_many` clears every one of `count` float32 arrays."""
    arrays = [
        wp.full(7 + i, 3.5 + i, dtype=wp.float32, device=device)
        for i in range(count)
    ]
    zero_many(*arrays)
    wp.synchronize_device(device)
    for i, arr in enumerate(arrays):
        np.testing.assert_array_equal(
            arr.numpy(),
            np.zeros(7 + i, dtype=np.float32),
            err_msg=f"array {i} of {count} not cleared",
        )


def test_ragged_lengths_are_bounds_checked(test, device):
    """A short array is cleared without writing past its end."""
    short = wp.full(3, 1.0, dtype=wp.float32, device=device)
    long = wp.full(64, 2.0, dtype=wp.float32, device=device)
    guard = wp.full(16, 9.0, dtype=wp.float32, device=device)
    zero_many(short, long)
    wp.synchronize_device(device)
    np.testing.assert_array_equal(short.numpy(), np.zeros(3, dtype=np.float32))
    np.testing.assert_array_equal(long.numpy(), np.zeros(64, dtype=np.float32))
    # An unrelated allocation stays untouched by an over-long launch.
    np.testing.assert_array_equal(
        guard.numpy(), np.full(16, 9.0, dtype=np.float32)
    )


def test_int_arrays(test, device):
    """`zero_many` clears int32 arrays."""
    a = wp.full(5, 7, dtype=wp.int32, device=device)
    b = wp.full(9, -3, dtype=wp.int32, device=device)
    zero_many(a, b)
    wp.synchronize_device(device)
    np.testing.assert_array_equal(a.numpy(), np.zeros(5, dtype=np.int32))
    np.testing.assert_array_equal(b.numpy(), np.zeros(9, dtype=np.int32))


def test_multidimensional_arrays_are_flattened(test, device):
    """`zero_many` clears 2-D and 3-D arrays and keeps their shapes."""
    a = wp.full((4, 6), 1.25, dtype=wp.float32, device=device)
    b = wp.full((3, 3, 2), -2.0, dtype=wp.float32, device=device)
    zero_many(a, b)
    wp.synchronize_device(device)
    assert not a.numpy().any()
    assert not b.numpy().any()
    assert a.shape == (4, 6) and b.shape == (3, 3, 2), "shape must be preserved"


def test_mixed_dtypes_rejected(test, device):
    """`zero_many` rejects arrays that do not share one dtype."""
    a = wp.zeros(4, dtype=wp.float32, device=device)
    b = wp.zeros(4, dtype=wp.int32, device=device)
    with test.assertRaisesRegex(TypeError, "one dtype"):
        zero_many(a, b)


def test_counts_outside_the_fused_range_still_clear(test, device, count):
    """Array counts outside the fused range fall back to per-array `zero_()`."""
    arrays = [
        wp.full(8, 4.0, dtype=wp.float32, device=device) for _ in range(count)
    ]
    zero_many(*arrays)
    wp.synchronize_device(device)
    for arr in arrays:
        assert not arr.numpy().any()


def test_is_graph_capturable(test, device):
    """`zero_many` records into a graph and clears on replay."""
    a = wp.zeros(32, dtype=wp.float32, device=device)
    b = wp.zeros(32, dtype=wp.float32, device=device)
    with wp.ScopedCapture(device=device) as cap:
        zero_many(a, b)
    a.fill_(5.0)
    b.fill_(5.0)
    wp.capture_launch(cap.graph)
    wp.synchronize_device(device)
    assert not a.numpy().any() and not b.numpy().any()


def test_copy_many_copies_every_pair(test, device, count):
    """`copy_many` copies all `count` pairs, sources unchanged."""
    rng = np.random.default_rng(count)
    pairs = []
    expected = []
    for i in range(count):
        src_np = rng.standard_normal(7 + i).astype(np.float32)
        src = wp.array(src_np, dtype=wp.float32, device=device)
        dst = wp.full(7 + i, -99.0, dtype=wp.float32, device=device)
        pairs.append((src, dst))
        expected.append(src_np)
    copy_many(*pairs)
    wp.synchronize_device(device)
    for i, ((src, dst), src_np) in enumerate(zip(pairs, expected, strict=True)):
        np.testing.assert_array_equal(
            dst.numpy(), src_np, err_msg=f"pair {i} of {count} not copied"
        )
        np.testing.assert_array_equal(
            src.numpy(), src_np, err_msg=f"source {i} of {count} was modified"
        )


def test_copy_many_ragged_lengths_are_bounds_checked(test, device):
    """A short and a long pair copy without overrunning the short one."""
    short_src = wp.array(
        np.arange(3, dtype=np.float32), dtype=wp.float32, device=device
    )
    short_dst = wp.zeros(3, dtype=wp.float32, device=device)
    guard = wp.full(16, 9.0, dtype=wp.float32, device=device)
    long_src = wp.array(
        np.arange(64, dtype=np.float32), dtype=wp.float32, device=device
    )
    long_dst = wp.zeros(64, dtype=wp.float32, device=device)
    copy_many((short_src, short_dst), (long_src, long_dst))
    wp.synchronize_device(device)
    np.testing.assert_array_equal(
        short_dst.numpy(), np.arange(3, dtype=np.float32)
    )
    np.testing.assert_array_equal(
        long_dst.numpy(), np.arange(64, dtype=np.float32)
    )
    # An unrelated allocation stays untouched by an over-long launch.
    np.testing.assert_array_equal(
        guard.numpy(), np.full(16, 9.0, dtype=np.float32)
    )


def test_copy_many_int_arrays(test, device):
    """`copy_many` copies int32 pairs; the fused kernel is built per dtype."""
    a_src = wp.array(
        np.array([1, 2, 3, 4, 5], dtype=np.int32), dtype=wp.int32, device=device
    )
    a_dst = wp.zeros(5, dtype=wp.int32, device=device)
    b_src = wp.array(
        np.arange(-4, 5, dtype=np.int32), dtype=wp.int32, device=device
    )
    b_dst = wp.zeros(9, dtype=wp.int32, device=device)
    copy_many((a_src, a_dst), (b_src, b_dst))
    wp.synchronize_device(device)
    np.testing.assert_array_equal(
        a_dst.numpy(), np.array([1, 2, 3, 4, 5], dtype=np.int32)
    )
    np.testing.assert_array_equal(
        b_dst.numpy(), np.arange(-4, 5, dtype=np.int32)
    )


def test_copy_many_multidimensional_arrays_are_flattened(test, device):
    """`copy_many` copies 2-D and 3-D pairs and keeps their shapes.

    The launch is sized from the flattened destinations, not from the leading
    dimension of the original arrays.
    """
    rng = np.random.default_rng(5)
    a_np = rng.standard_normal((4, 6)).astype(np.float32)
    b_np = rng.standard_normal((3, 3, 2)).astype(np.float32)
    a_src = wp.array(a_np, dtype=wp.float32, device=device)
    a_dst = wp.zeros((4, 6), dtype=wp.float32, device=device)
    b_src = wp.array(b_np, dtype=wp.float32, device=device)
    b_dst = wp.zeros((3, 3, 2), dtype=wp.float32, device=device)
    copy_many((a_src, a_dst), (b_src, b_dst))
    wp.synchronize_device(device)
    np.testing.assert_array_equal(a_dst.numpy(), a_np)
    np.testing.assert_array_equal(b_dst.numpy(), b_np)
    assert a_dst.shape == (4, 6) and b_dst.shape == (3, 3, 2), (
        "shape must be preserved"
    )


def test_copy_many_mixed_dtypes_rejected(test, device):
    """`copy_many` rejects a pair set whose arrays do not share one dtype."""
    a_src = wp.zeros(4, dtype=wp.float32, device=device)
    a_dst = wp.zeros(4, dtype=wp.float32, device=device)
    b_src = wp.zeros(4, dtype=wp.int32, device=device)
    b_dst = wp.zeros(4, dtype=wp.int32, device=device)
    with test.assertRaisesRegex(TypeError, "one dtype"):
        copy_many((a_src, a_dst), (b_src, b_dst))
    # A mismatch inside a single pair is rejected the same way.
    with test.assertRaisesRegex(TypeError, "one dtype"):
        copy_many((a_src, b_dst), (a_src, a_dst))


def test_copy_many_counts_outside_the_fused_range_still_copy(
    test, device, count
):
    """Pair counts outside the fused range fall back to per-pair copies."""
    rng = np.random.default_rng(10 + count)
    pairs = []
    expected = []
    for _ in range(count):
        src_np = rng.standard_normal(8).astype(np.float32)
        pairs.append(
            (
                wp.array(src_np, dtype=wp.float32, device=device),
                wp.zeros(8, dtype=wp.float32, device=device),
            )
        )
        expected.append(src_np)
    copy_many(*pairs)
    wp.synchronize_device(device)
    for (_src, dst), src_np in zip(pairs, expected, strict=True):
        np.testing.assert_array_equal(dst.numpy(), src_np)


def test_copy_many_is_graph_capturable(test, device):
    """`copy_many` replays from a graph with updated sources."""
    a_src = wp.zeros(32, dtype=wp.float32, device=device)
    a_dst = wp.zeros(32, dtype=wp.float32, device=device)
    b_src = wp.zeros(48, dtype=wp.float32, device=device)
    b_dst = wp.zeros(48, dtype=wp.float32, device=device)
    with wp.ScopedCapture(device=device) as cap:
        copy_many((a_src, a_dst), (b_src, b_dst))
    a_src.fill_(5.0)
    b_src.fill_(-2.0)
    wp.capture_launch(cap.graph)
    wp.synchronize_device(device)
    np.testing.assert_array_equal(
        a_dst.numpy(), np.full(32, 5.0, dtype=np.float32)
    )
    np.testing.assert_array_equal(
        b_dst.numpy(), np.full(48, -2.0, dtype=np.float32)
    )


def test_copy_f32_where_copies_only_flagged_entries(test, device):
    """`copy_f32_where` copies `src` to `dst` only where flagged."""
    rng = np.random.default_rng(21)
    n = 64
    src_np = rng.standard_normal(n).astype(np.float32)
    dst_np = rng.standard_normal(n).astype(np.float32)
    # Any non-zero value counts as set, not just 1.
    flag_np = rng.choice(np.array([0, 0, 1, -1, 7], dtype=np.int32), size=n)
    src = wp.array(src_np, dtype=wp.float32, device=device)
    dst = wp.array(dst_np, dtype=wp.float32, device=device)
    flag = wp.array(flag_np, dtype=wp.int32, device=device)
    wp.launch(copy_f32_where, dim=n, inputs=[src, flag, dst], device=device)
    wp.synchronize_device(device)
    expected = np.where(flag_np != 0, src_np, dst_np)
    np.testing.assert_array_equal(dst.numpy(), expected)
    np.testing.assert_array_equal(
        src.numpy(), src_np, err_msg="source was modified"
    )


def test_copy_f32_where_all_zero_flags_is_a_no_op(test, device):
    """`copy_f32_where` leaves `dst` unchanged when no flag is set."""
    rng = np.random.default_rng(22)
    n = 32
    src_np = rng.standard_normal(n).astype(np.float32)
    dst_np = rng.standard_normal(n).astype(np.float32)
    src = wp.array(src_np, dtype=wp.float32, device=device)
    dst = wp.array(dst_np, dtype=wp.float32, device=device)
    flag = wp.zeros(n, dtype=wp.int32, device=device)
    wp.launch(copy_f32_where, dim=n, inputs=[src, flag, dst], device=device)
    wp.synchronize_device(device)
    np.testing.assert_array_equal(dst.numpy(), dst_np)


devices = get_test_devices()

add_function_test(
    TestDrakeZeroMany,
    "test_zeros_every_array_2",
    test_zeros_every_array,
    devices=devices,
    count=2,
)
add_function_test(
    TestDrakeZeroMany,
    "test_zeros_every_array_3",
    test_zeros_every_array,
    devices=devices,
    count=3,
)
add_function_test(
    TestDrakeZeroMany,
    "test_zeros_every_array_4",
    test_zeros_every_array,
    devices=devices,
    count=4,
)
add_function_test(
    TestDrakeZeroMany,
    "test_ragged_lengths_are_bounds_checked",
    test_ragged_lengths_are_bounds_checked,
    devices=devices,
)
add_function_test(
    TestDrakeZeroMany,
    "test_int_arrays",
    test_int_arrays,
    devices=devices,
)
add_function_test(
    TestDrakeZeroMany,
    "test_multidimensional_arrays_are_flattened",
    test_multidimensional_arrays_are_flattened,
    devices=devices,
)
add_function_test(
    TestDrakeZeroMany,
    "test_mixed_dtypes_rejected",
    test_mixed_dtypes_rejected,
    devices=devices,
)
add_function_test(
    TestDrakeZeroMany,
    "test_counts_outside_the_fused_range_still_clear_1",
    test_counts_outside_the_fused_range_still_clear,
    devices=devices,
    count=1,
)
add_function_test(
    TestDrakeZeroMany,
    "test_counts_outside_the_fused_range_still_clear_5",
    test_counts_outside_the_fused_range_still_clear,
    devices=devices,
    count=5,
)
add_function_test(
    TestDrakeZeroMany,
    "test_is_graph_capturable",
    test_is_graph_capturable,
    devices=devices,
)
add_function_test(
    TestDrakeZeroMany,
    "test_copy_many_copies_every_pair_2",
    test_copy_many_copies_every_pair,
    devices=devices,
    count=2,
)
add_function_test(
    TestDrakeZeroMany,
    "test_copy_many_copies_every_pair_3",
    test_copy_many_copies_every_pair,
    devices=devices,
    count=3,
)
add_function_test(
    TestDrakeZeroMany,
    "test_copy_many_ragged_lengths_are_bounds_checked",
    test_copy_many_ragged_lengths_are_bounds_checked,
    devices=devices,
)
add_function_test(
    TestDrakeZeroMany,
    "test_copy_many_int_arrays",
    test_copy_many_int_arrays,
    devices=devices,
)
add_function_test(
    TestDrakeZeroMany,
    "test_copy_many_multidimensional_arrays_are_flattened",
    test_copy_many_multidimensional_arrays_are_flattened,
    devices=devices,
)
add_function_test(
    TestDrakeZeroMany,
    "test_copy_many_mixed_dtypes_rejected",
    test_copy_many_mixed_dtypes_rejected,
    devices=devices,
)
add_function_test(
    TestDrakeZeroMany,
    "test_copy_many_counts_outside_the_fused_range_still_copy_1",
    test_copy_many_counts_outside_the_fused_range_still_copy,
    devices=devices,
    count=1,
)
add_function_test(
    TestDrakeZeroMany,
    "test_copy_many_counts_outside_the_fused_range_still_copy_4",
    test_copy_many_counts_outside_the_fused_range_still_copy,
    devices=devices,
    count=4,
)
add_function_test(
    TestDrakeZeroMany,
    "test_copy_many_is_graph_capturable",
    test_copy_many_is_graph_capturable,
    devices=devices,
)
add_function_test(
    TestDrakeZeroMany,
    "test_copy_f32_where_copies_only_flagged_entries",
    test_copy_f32_where_copies_only_flagged_entries,
    devices=devices,
)
add_function_test(
    TestDrakeZeroMany,
    "test_copy_f32_where_all_zero_flags_is_a_no_op",
    test_copy_f32_where_all_zero_flags_is_a_no_op,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
