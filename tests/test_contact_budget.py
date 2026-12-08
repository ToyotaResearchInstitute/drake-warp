"""The per-world contact budget, `DrakeParams.max_rigid_contacts`.

Contacts a world reports beyond the budget are dropped in the order Newton
wrote them. The default `None` resolves to the busiest world's share of
Newton's own contact capacity, the arithmetic `CollisionPipeline` sizes
itself by.
"""

from __future__ import annotations

import unittest

import newton
from newton._src.sim.collide import (
    _estimate_rigid_contact_max,
    _estimate_rigid_contact_max_per_world,
)

import fixtures
from drake_warp import SolverDrake
from drake_warp.intake.field_readers import rigid_contacts_per_world
from drake_warp.params import DrakeParams
from unittest_utils import add_function_test, get_test_devices


class TestDrakeContactBudget(unittest.TestCase):
    """See the module docstring."""


def test_the_default_budget_is_newtons_per_world_estimate(test, device):
    """`None` resolves to the pipeline's per-world estimate, never below 1."""
    assert DrakeParams().max_rigid_contacts is None
    scene = fixtures.two_cubes(num_worlds=3, device=device)
    model = scene.newton_model
    expected = _estimate_rigid_contact_max_per_world(
        model, _estimate_rigid_contact_max(model)
    )
    assert expected > 0
    assert rigid_contacts_per_world(model) == expected

    solver = SolverDrake(model)
    assert solver.max_rigid_contacts == expected
    assert solver.contact.max_rigid_contacts == expected
    assert solver.contact.max_contacts == expected * 3


def test_a_model_capacity_takes_precedence(test, device):
    """`Model.rigid_contact_max`, when set, is the capacity to share.

    The per-world budget is taken from it.
    """
    scene = fixtures.two_cubes(num_worlds=2, device=device)
    model = scene.newton_model
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=4096)
    assert model.rigid_contact_max == 4096
    assert rigid_contacts_per_world(
        model
    ) == _estimate_rigid_contact_max_per_world(model, 4096)
    del pipeline


def test_an_explicit_budget_is_honoured(test, device):
    """An explicit budget sets the per-world and total contact capacity."""
    scene = fixtures.two_cubes(num_worlds=2, device=device)
    solver = SolverDrake(
        scene.newton_model, config=DrakeParams(max_rigid_contacts=7)
    )
    assert solver.max_rigid_contacts == 7
    assert solver.contact.max_contacts == 14


def test_a_non_positive_budget_is_rejected(test, device):
    """A zero or negative budget raises `ValueError`."""
    with test.assertRaises(ValueError):
        DrakeParams(max_rigid_contacts=0)
    with test.assertRaises(ValueError):
        DrakeParams(max_rigid_contacts=-3)


def test_a_model_without_contact_pairs_gets_a_budget_of_one(test, device):
    """A model with no collision-eligible pair gets a budget of 1.

    A budget of 1 keeps every launch shaped.
    """
    scene = fixtures.pendulum_pd(device=device)
    model = scene.newton_model
    if model.shape_contact_pair_count == 0:
        assert rigid_contacts_per_world(model) == 1
        solver = SolverDrake(model)
        assert solver.max_rigid_contacts == 1


devices = get_test_devices()
for _name, _fn in (
    (
        "test_the_default_budget_is_newtons_per_world_estimate",
        test_the_default_budget_is_newtons_per_world_estimate,
    ),
    (
        "test_a_model_capacity_takes_precedence",
        test_a_model_capacity_takes_precedence,
    ),
    (
        "test_an_explicit_budget_is_honoured",
        test_an_explicit_budget_is_honoured,
    ),
    (
        "test_a_non_positive_budget_is_rejected",
        test_a_non_positive_budget_is_rejected,
    ),
    (
        "test_a_model_without_contact_pairs_gets_a_budget_of_one",
        test_a_model_without_contact_pairs_gets_a_budget_of_one,
    ),
):
    add_function_test(TestDrakeContactBudget, _name, _fn, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
