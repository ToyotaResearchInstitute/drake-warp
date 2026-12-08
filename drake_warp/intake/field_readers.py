"""Readers for Newton model fields that need more than an attribute lookup.

Most Newton arrays are read in place. The readers here handle Newton
conventions that need interpretation: "unlimited" sentinels for joint
limits, the universal-joint shape, the DOF ordering of position targets,
and default contact capacity.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import warp as wp
from newton import JointType

from drake_warp._newton_internal import (
    _estimate_rigid_contact_max,
    _estimate_rigid_contact_max_per_world,
)

wp.set_module_options({"enable_backward": False})

_LIMIT_SENTINEL = 0.5e10
"""Bound magnitude [m or rad] at or beyond which a position limit is unset.

Newton represents unbounded position limits with ±1e10.
"""


_VELOCITY_LIMIT_SENTINEL = 0.5e6
"""Velocity limit [m/s or rad/s] at or beyond which a limit is unset.

Newton's default velocity limit is 1e6 (the USD importer also maps an
authored inf to it), so velocity limits need their own threshold.
"""


def dof_has_authored_velocity_limit(vmax):
    """Return whether each velocity limit `vmax` is authored.

    Elementwise over arrays or scalars; inf and NaN read as unset. A zero
    limit is authored and locks the DOF. A negative limit counts as
    authored and is rejected by `intake/support.py`.
    """
    vmax = np.asarray(vmax, dtype=np.float64)
    return vmax < _VELOCITY_LIMIT_SENTINEL


def dof_has_authored_limit(lower, upper):
    """Return whether either position bound is authored, elementwise.

    The two sides of a limit are enforced independently, so one authored
    side suffices.
    """
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    return (lower > -_LIMIT_SENTINEL) | (upper < _LIMIT_SENTINEL)


_MIN_UNIVERSAL_AXIS_SEPARATION = 1.0e-3
"""Minimum |sin θ| between a universal joint's two axes [-].

The universal closure holds the dot product of its two axes fixed. Its
Jacobian is proportional to their cross product, which vanishes for
parallel axes. 1e-3 is about 0.06 degrees.
"""


def joint_is_universal(model) -> np.ndarray:
    """Return bool [joint_count], True for universal (Hooke) joints.

    A universal joint is a D6 with two angular DOFs, no linear DOF, and
    axes separated by at least `_MIN_UNIVERSAL_AXIS_SEPARATION`. It is the
    only D6 shape supported as a loop closure. Joint types and axes are
    treated as structural.
    """
    joint_type = np.asarray(model.joint_type.numpy()).reshape(-1)
    is_universal = joint_type == int(JointType.D6)
    if not is_universal.any():
        return is_universal

    dof_dim = np.asarray(model.joint_dof_dim.numpy()).reshape(-1, 2)
    is_universal &= (dof_dim[:, 0] == 0) & (dof_dim[:, 1] == 2)
    if not is_universal.any():
        return is_universal

    qd_start = np.asarray(model.joint_qd_start.numpy()).reshape(-1)
    axis = np.asarray(model.joint_axis.numpy()).reshape(-1, 3)
    first = qd_start[: len(joint_type)][is_universal]
    a0 = axis[first]
    a1 = axis[first + 1]
    a0 = a0 / np.maximum(np.linalg.norm(a0, axis=1, keepdims=True), 1e-30)
    a1 = a1 / np.maximum(np.linalg.norm(a1, axis=1, keepdims=True), 1e-30)
    separated = (
        np.linalg.norm(np.cross(a0, a1), axis=1)
        >= _MIN_UNIVERSAL_AXIS_SEPARATION
    )
    is_universal[np.flatnonzero(is_universal)[~separated]] = False
    return is_universal


def resolve_joint_targets(obj: Any) -> tuple[wp.array | None, wp.array | None]:
    """Return `(joint_target_q, joint_target_qd)` of a `Model` or `Control`.

    Either entry is `None` when missing. `joint_target_q` is in coordinate
    order (the layout of `joint_q`) and `joint_target_qd` in DOF order.
    """
    return getattr(obj, "joint_target_q", None), getattr(
        obj, "joint_target_qd", None
    )


def shape_collision_filter_pairs(model: Any) -> np.ndarray:
    """Return the excluded shape pairs, an int [N, 2] array.

    Reads `Model.shape_collision_filter_pairs_array()`.
    """
    return model.shape_collision_filter_pairs_array()


def body_gravity_compensation(model: Any) -> Any | None:
    """Return the per-body gravity-compensation fraction [-], or `None`.

    Read from the `mujoco:gravcomp` attribute.
    """
    namespace = getattr(model, "mujoco", None)
    if namespace is None:
        return None
    return getattr(namespace, "gravcomp", None)


def rigid_contacts_per_world(model: Any) -> int:
    """Return the default `DrakeParams.max_rigid_contacts`, at least 1.

    This is Newton's estimate of the busiest world's contact count (expected
    contacts summed over its eligible shape pairs), capped by the global
    capacity: `model.rigid_contact_max` if set, else the estimate that
    `CollisionPipeline` uses.
    """
    capacity = int(getattr(model, "rigid_contact_max", 0) or 0)
    if capacity <= 0:
        capacity = int(_estimate_rigid_contact_max(model))
    return max(1, int(_estimate_rigid_contact_max_per_world(model, capacity)))
