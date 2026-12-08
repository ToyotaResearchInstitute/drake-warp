"""Expand `drake:` fixed tendons into DOF cliques.

`constraints/dof/tendons.py` declares the attributes
(`register_tendon_attributes`) and the row physics. Each
`drake:fixed_tendon_joint` entry names its tendon
(`fixed_tendon_joint_tendon`), a joint (`fixed_tendon_joint`), and a
coefficient J_s (`fixed_tendon_joint_coef`). A tendon becomes one clique row
per environment over its entries, in entry order.

Each tendon spans one or more distinct, single-DOF scalar joints on dynamic
trees in one environment. Replicated environments must have the same tendons
and env-local DOFs in the same order.

Numeric parameters (signs and finiteness) are checked separately by
`tendon_parameter_errors`, because they are live model values that can be
edited after construction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp

from drake_warp.intake.maps import (
    dof_index_arrays,
    joint_dof_spans,
    kinematic_dof_flags,
)
from drake_warp.intake.tree import loop_closure_joints


@dataclass(frozen=True)
class TendonIndexMaps:
    """Tendon row tables for K rows of width W per environment.

    The env-local DOFs are identical in every environment. Coefficients,
    gains, and targets are read live from the model and control arrays
    through the global indices stored here.
    """

    count: int  # rows per environment (K)
    width: int  # entries per row (W), the longest tendon
    dofs: wp.array  # int [K, W]: env-local DOF; padding repeats entry 0
    # int [E, K, W]: global `drake:fixed_tendon_joint` row of each entry, -1 for
    # padding
    entry: wp.array
    tendon: wp.array  # int [E, K]: global tendon index


@dataclass(frozen=True)
class _Row:
    env: int
    tendon: int
    entries: tuple[int, ...]  # global `drake:fixed_tendon_joint` rows
    local_dofs: tuple[int, ...]


def _attr(model, name: str) -> np.ndarray | None:
    """A `drake:` attribute as NumPy, or None if it is not registered."""
    value = getattr(getattr(model, "drake", None), name, None)
    return None if value is None else value.numpy()


def _tendon_count(model) -> int:
    damping = _attr(model, "fixed_tendon_damping")
    return 0 if damping is None else int(len(damping))


def tendon_rows(model, layout) -> tuple[list[_Row], list[str]]:
    """Expand the model's tendons into rows and collect rejections.

    Args:
        model: The Newton model.
        layout: The model's `Layout`.

    Returns:
        `(rows, rejects)`. `rows` holds one `_Row` per tendon, grouped by
        environment in authoring order. `rejects` holds one message per
        unrepresentable tendon; when it is nonempty, `rows` is empty. This
        function does not raise.
    """
    n_tendons = _tendon_count(model)
    entry_tendon = _attr(model, "fixed_tendon_joint_tendon")
    n_entries = 0 if entry_tendon is None else int(len(entry_tendon))
    if n_tendons == 0 and n_entries == 0:
        return [], []

    entry_joint = _attr(model, "fixed_tendon_joint")
    joint_count = int(model.joint_count)
    rejects: list[str] = []
    bad = np.flatnonzero(
        (entry_tendon < 0)
        | (entry_tendon >= n_tendons)
        | (entry_joint < 0)
        | (entry_joint >= joint_count)
    )
    if bad.size:
        return [], [
            f"  drake:fixed_tendon_joint entries {bad.tolist()} name a tendon "
            f"outside the model's {n_tendons} tendons or a joint outside its "
            f"{joint_count} joints."
        ]

    n_env, n_dof_env = layout.num_envs, layout.dof_per_env
    dof_start, dof_count = joint_dof_spans(model)
    supported = dof_index_arrays(model)[1]
    kinematic = kinematic_dof_flags(model)
    closing = {c.joint for c in loop_closure_joints(model)}
    rows: list[_Row] = []

    for t in range(n_tendons):
        name = f"tendon {t}"
        entries = np.flatnonzero(entry_tendon == t)
        joints = [int(j) for j in entry_joint[entries]]
        if not joints:
            rejects.append(
                f"  {name} -- has no drake:fixed_tendon_joint entries."
            )
            continue
        if len(set(joints)) != len(joints):
            rejects.append(
                f"  {name} -- lists a joint more than once. Merge the "
                "repeated entries into one coefficient."
            )
            continue
        bad_joints = [
            j
            for j in joints
            if int(dof_count[j]) != 1
            or j in closing
            or not supported[int(dof_start[j])]
        ]
        if bad_joints:
            rejects.append(
                f"  {name} -- joints {bad_joints} are not single-DOF, "
                "scalar-coordinate tree joints (REVOLUTE, PRISMATIC, or a "
                "one-axis D6), so the tendon length is not a linear "
                "combination of coordinates this solver can drive."
            )
            continue
        dofs = [int(dof_start[j]) for j in joints]
        if any(kinematic[d] for d in dofs):
            rejects.append(
                f"  {name} -- spans a kinematic body, whose motion the "
                "caller prescribes and which responds to no force."
            )
            continue
        envs = {d // n_dof_env for d in dofs}
        if len(envs) != 1:
            rejects.append(
                f"  {name} -- spans environments {sorted(envs)}. "
                "SolverDrake solves each environment independently."
            )
            continue
        env = envs.pop()
        rows.append(
            _Row(
                env=env,
                tendon=t,
                entries=tuple(int(e) for e in entries),
                local_dofs=tuple(d - env * n_dof_env for d in dofs),
            )
        )
    if rejects:
        return [], rejects

    per_env: list[list[_Row]] = [[] for _ in range(n_env)]
    for row in rows:
        per_env[row.env].append(row)
    reference = [r.local_dofs for r in per_env[0]]
    for env, env_rows in enumerate(per_env[1:], start=1):
        if [r.local_dofs for r in env_rows] != reference:
            return [], [
                f"  environment {env} carries different tendons than "
                "environment 0 (different count, DOFs, or order). DrakeWarp "
                "solves every environment with one batched constraint "
                "table, so the worlds must be replicas."
            ]
    return [row for env_rows in per_env for row in env_rows], []


def tendon_parameter_errors(model) -> list[str]:
    """Check the live tendon values the rows read.

    Returns:
        One message per out-of-range attribute: nonfinite coefficients, or
        negative or nonfinite damping, stiffness, or effort limit (the effort
        limit may be +inf).
    """
    errors: list[str] = []
    if _tendon_count(model) == 0:
        return errors
    coef = _attr(model, "fixed_tendon_joint_coef")
    if coef is not None and not np.all(np.isfinite(coef)):
        bad = np.flatnonzero(~np.isfinite(coef))
        errors.append(
            "drake:fixed_tendon_joint_coef is not finite at entries "
            f"{bad.tolist()}"
        )
    for name in (
        "fixed_tendon_damping",
        "fixed_tendon_target_ke",
        "fixed_tendon_target_kd",
    ):
        values = _attr(model, name)
        bad = np.flatnonzero(~np.isfinite(values) | (values < 0))
        if bad.size:
            errors.append(
                f"drake:{name} must be finite and nonnegative at tendons "
                f"{bad.tolist()}"
            )
    effort = _attr(model, "fixed_tendon_effort_limit")
    bad = np.flatnonzero(~(effort >= 0))
    if bad.size:
        errors.append(
            "drake:fixed_tendon_effort_limit must be nonnegative (+inf for no "
            f"limit) at tendons {bad.tolist()}"
        )
    return errors


def tendon_index_maps(model, layout) -> TendonIndexMaps | None:
    """Build the tendon row tables on the layout's device.

    Call after `intake.support.check_supported_constraints`.

    Args:
        model: The Newton model.
        layout: The model's `Layout`.

    Returns:
        The tables, or `None` if the model has no tendon or any tendon is
        unrepresentable.
    """
    rows, rejects = tendon_rows(model, layout)
    if rejects or not rows:
        return None
    n_env = layout.num_envs
    per_env: list[list[_Row]] = [[] for _ in range(n_env)]
    for row in rows:
        per_env[row.env].append(row)
    k = len(per_env[0])
    width = max(len(row.local_dofs) for row in per_env[0])

    dofs = np.empty((k, width), dtype=np.int32)
    for i, row in enumerate(per_env[0]):
        n = len(row.local_dofs)
        dofs[i, :n] = row.local_dofs
        dofs[i, n:] = row.local_dofs[0]
    entry = np.full((n_env, k, width), -1, dtype=np.int32)
    tendon = np.empty((n_env, k), dtype=np.int32)
    for env, env_rows in enumerate(per_env):
        for i, row in enumerate(env_rows):
            entry[env, i, : len(row.entries)] = row.entries
            tendon[env, i] = row.tendon

    device = layout.device
    return TendonIndexMaps(
        count=k,
        width=width,
        dofs=wp.array(dofs, dtype=int, device=device),
        entry=wp.array(entry, dtype=int, device=device),
        tendon=wp.array(tendon, dtype=int, device=device),
    )
