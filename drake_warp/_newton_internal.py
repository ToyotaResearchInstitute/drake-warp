"""Newton internals the solver reads that have no public equivalent.

Every ``newton._src`` import the package needs is collected here, so that a
Newton release moving one of them breaks a single module.
"""

# Collision-group filtering test shared with Newton's broad phase; not exported.
from newton._src.geometry.broad_phase_common import test_group_pair

# BALL/D6 mobilizer kinematics; Newton has no public rotational-dof helpers.
from newton._src.sim.articulation import (
    compute_2d_rotational_dofs,
    compute_3d_rotational_dofs,
    transform_2d_rotational_axes,
    transform_3d_rotational_axes,
)

# Collision pipeline's contact-budget estimates; `Model` has no accessor.
from newton._src.sim.collide import (
    _estimate_rigid_contact_max,
    _estimate_rigid_contact_max_per_world,
)

__all__ = [
    "_estimate_rigid_contact_max",
    "_estimate_rigid_contact_max_per_world",
    "compute_2d_rotational_dofs",
    "compute_3d_rotational_dofs",
    "test_group_pair",
    "transform_2d_rotational_axes",
    "transform_3d_rotational_axes",
]
