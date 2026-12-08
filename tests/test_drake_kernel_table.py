"""The DrakeWarp kernel table (`solve/kernel_table.py`).

`make_drake_kernel_table` gathers every unspecialized kernel `DrakeConvexSolve`
launches into one frozen namespace. These tests check that
the table holds every module-scope kernel of its three source modules and
every `self.k.<name>` the loop launches, that each entry is a Warp kernel
named after its field, that shape-specialized kernels are absent, and that
the factory is cached and frozen.

Shape-specialized kernels are routed by block width (line search) or dof
count (Newton direction); `make_ls_solve_tiled` caching is checked at its
edges.
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import pathlib
import unittest

import warp as wp

from drake_warp.constraints import pairs as pairs_module
from drake_warp.constraints.base import _make_pair_ls_terms, make_payload_struct
from drake_warp.constraints.dof.base import DofConstraintSet
from drake_warp.intake.maps import Layout
from drake_warp.solve import assembly as assembly_module
from drake_warp.solve import linesearch as linesearch_module
from drake_warp.solve import loop as loop_module
from drake_warp.solve.kernel_table import DrakeKernels, make_drake_kernel_table
from drake_warp.solve.linesearch import make_ls_solve_tiled
from unittest_utils import add_function_test, get_test_devices

# The modules the table's docstring names as its sources.
SOURCE_MODULES = (pairs_module, assembly_module, linesearch_module)


# Kernels built per model shape or constraint set; the table cannot hold them.
SPECIALIZED_NAMES = (
    "ls_solve_tiled",
    "assemble_gradient_terms",
    "hessian_from_products",
    "tiled_hessian_assembly",
    "scale_factor_solve_tiled",
)


def _kernel_fields(table: DrakeKernels) -> dict[str, object]:
    return {f.name: getattr(table, f.name) for f in dataclasses.fields(table)}


def _module_kernels(module) -> dict[str, wp.Kernel]:
    return {
        name: obj
        for name, obj in vars(module).items()
        if isinstance(obj, wp.Kernel)
    }


def _launched_table_names() -> set[str]:
    """Return every `self.k.<name>` that `loop.py` launches.

    Found by parsing the module source.
    """
    tree = ast.parse(
        pathlib.Path(inspect.getsourcefile(loop_module)).read_text()
    )
    names = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (
            isinstance(func, ast.Attribute)
            and func.attr in ("launch", "launch_tiled")
        ):
            continue
        if not node.args:
            continue
        kernel = node.args[0]
        if (
            isinstance(kernel, ast.Attribute)
            and isinstance(kernel.value, ast.Attribute)
            and isinstance(kernel.value.value, ast.Name)
            and kernel.value.value.id == "self"
            and kernel.value.attr == "k"
        ):
            names.add(kernel.attr)
    return names


class TestDrakeKernelTable(unittest.TestCase):
    """See the module docstring."""

    def test_every_entry_is_a_warp_kernel(self):
        """Hold a `wp.Kernel` in every field."""
        table = make_drake_kernel_table()
        kernels = _kernel_fields(table)
        self.assertGreater(len(kernels), 0)
        for name, kernel in kernels.items():
            with self.subTest(field=name):
                self.assertIsInstance(kernel, wp.Kernel)

    def test_entry_names_match_their_kernels(self):
        """Every field is named after the kernel it holds."""
        for name, kernel in _kernel_fields(make_drake_kernel_table()).items():
            with self.subTest(field=name):
                self.assertEqual(kernel.key, name)

    def test_table_gathers_every_module_kernel(self):
        """The table holds exactly its modules' module-scope kernels."""
        expected = {}
        for module in SOURCE_MODULES:
            expected.update(_module_kernels(module))
        table = _kernel_fields(make_drake_kernel_table())
        self.assertEqual(set(table), set(expected))
        for name, kernel in table.items():
            self.assertIs(kernel, expected[name], name)

    def test_loop_launches_only_table_entries(self):
        """Every `self.k.<name>` the loop launches is a table field."""
        launched = _launched_table_names()
        self.assertGreater(len(launched), 0)
        fields = set(_kernel_fields(make_drake_kernel_table()))
        self.assertLessEqual(launched, fields, launched - fields)

    def test_specialized_kernels_are_absent(self):
        """Specialized kernels are left out of the table."""
        fields = {f.name for f in dataclasses.fields(DrakeKernels)}
        for name in SPECIALIZED_NAMES:
            self.assertNotIn(name, fields)

    def test_table_is_cached(self):
        """Reuse the table of unspecialized kernels."""
        self.assertIs(make_drake_kernel_table(), make_drake_kernel_table())

    def test_table_is_frozen(self):
        """Reject assignment to a table field."""
        table = make_drake_kernel_table()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            table.ls_commit = None


def test_line_search_factory_is_cached_per_block_width(test, device):
    """One `ls_solve_tiled` kernel is built and reused per block width."""
    layout = Layout(
        num_envs=1,
        body_count=1,
        bodies_per_env=1,
        dof_count=3,
        dof_per_env=3,
        device=device,
    )
    constraints = DofConstraintSet([], layout)
    PairPayload = make_payload_struct([], name="BodyPairPayload")
    pair_terms = _make_pair_ls_terms(PairPayload, [])

    def build(width):
        return make_ls_solve_tiled(
            width,
            PairPayload,
            pair_terms,
            constraints.Payload,
            constraints.terms,
            constraints.clique_line_search,
        )

    narrow, wide = build(32), build(64)
    test.assertIsInstance(narrow, wp.Kernel)
    test.assertIsInstance(wide, wp.Kernel)
    test.assertIsNot(narrow, wide)
    test.assertIs(narrow, build(32))
    test.assertIs(wide, build(64))


devices = get_test_devices()

add_function_test(
    TestDrakeKernelTable,
    "test_line_search_factory_is_cached_per_block_width",
    test_line_search_factory_is_cached_per_block_width,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
