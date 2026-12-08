"""Expand Newton mimic constraints into per-DOF couplers.

Newton states a mimic on the follower joint (`joint_mimic_joint`,
`joint_mimic_coeffs`, from `ModelBuilder.set_joint_mimic`):

    q_follower = c0 + c1 · q_leader.

For joints with n scalar-coordinate DOFs, this becomes n couplers, one per
axis, each pairing a follower DOF with the like-numbered leader DOF.
`constraints/dof/couplers.py` builds the coupler rows.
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


@dataclass(frozen=True)
class MimicIndexMaps:
    """Coupler tables for K couplers per environment.

    The env-local DOF pairs are identical in every environment. Each
    coupler reads its coefficients live from its follower joint.
    """

    count: int  # couplers per environment (K)
    dof_follower: wp.array  # int [K]: env-local follower DOF
    dof_leader: wp.array  # int [K]: env-local leader DOF
    # int [E, K]: global follower joint whose `joint_mimic_coeffs` are read
    follower_joint: wp.array


def _joint_label(model, joint: int) -> str:
    """The joint's label with its index, for refusal messages."""
    if joint < len(model.joint_label) and model.joint_label[joint]:
        return f"{model.joint_label[joint]!s} [joint {joint}]"
    return f"joint {joint}"


def mimic_coupler_rows(
    model, layout
) -> tuple[list[tuple[int, int, int, int]], list[str]]:
    """Expand the model's mimics into couplers and collect rejections.

    A mimic is representable when both joints have the same DOF count, all
    their DOFs are scalar-coordinate DOFs, neither joint's child body is
    kinematic, both lie in the same environment, and no DOF is coupled to
    itself. Every environment must also carry the same set of env-local
    coupler pairs. Mimics in the deprecated `constraint_mimic_*` arrays are
    rejected outright.

    Args:
        model: The Newton model.
        layout: The model's `Layout`.

    Returns:
        `(rows, rejects)`. `rows` holds one
        `(follower_joint, env, follower_dof_local, leader_dof_local)` per
        coupler, grouped by environment and sorted by DOF pair. `rejects`
        holds one message per unrepresentable mimic; when it is nonempty,
        `rows` is empty. This function does not raise.
    """
    legacy = int(getattr(model, "constraint_mimic_count", 0) or 0)
    if legacy > 0:
        return [], [
            f"  {legacy} mimic(s) authored with the deprecated "
            "`ModelBuilder.add_constraint_mimic` -- SolverDrake reads only "
            "joint-owned mimics. Author them with "
            "`ModelBuilder.set_joint_mimic`."
        ]

    leader_of = np.asarray(
        model.joint_mimic_joint.numpy(), dtype=np.int64
    ).reshape(-1)
    followers = np.flatnonzero(leader_of >= 0).tolist()
    if not followers:
        return [], []

    dof_start, dof_count = joint_dof_spans(model)
    supported = dof_index_arrays(model)[1]
    kinematic = kinematic_dof_flags(model)
    joint_count = int(model.joint_count)
    n_env = layout.num_envs
    n_dof_env = layout.dof_per_env

    rows: list[tuple[int, int, int, int]] = []
    rejects: list[str] = []
    for jf in followers:
        jl = int(leader_of[jf])
        label = f"{_joint_label(model, jf)} mimic"
        if not (0 <= jf < joint_count and 0 <= jl < joint_count):
            rejects.append(
                f"  {label} -- joint indices ({jf}, {jl}) are out of range "
                f"for a model of {joint_count} joints."
            )
            continue
        nf, nl = int(dof_count[jf]), int(dof_count[jl])
        if nf != nl or nf < 1:
            rejects.append(
                f"  {label} -- couples a {nf}-dof joint to a {nl}-dof one. "
                "Newton applies a mimic to every dof of the pair, which needs "
                "matching dof counts."
            )
            continue
        sf, sl = int(dof_start[jf]), int(dof_start[jl])
        unsupported = [
            d
            for d in list(range(sf, sf + nf)) + list(range(sl, sl + nl))
            if d >= supported.size or supported[d] == 0
        ]
        if unsupported:
            rejects.append(
                f"  {label} -- dofs {unsupported} are not the rate of their "
                "own scalar coordinate (BALL, DISTANCE or FREE), so the "
                "coupler's position error is not a difference of coordinates. "
                "Model the joints as PRISMATIC, REVOLUTE or D6 axes."
            )
            continue
        prescribed = [
            d
            for d in list(range(sf, sf + nf)) + list(range(sl, sl + nl))
            if d < kinematic.size and kinematic[d] != 0
        ]
        if prescribed:
            rejects.append(
                f"  {label} -- dofs {prescribed} belong to a kinematic body, "
                "whose motion the caller prescribes and which responds to no "
                "force. A coupler would have to push it. Make the coupled "
                "joints dynamic, or prescribe both sides of the mimic yourself."
            )
            continue
        env_f, env_l = sf // n_dof_env, sl // n_dof_env
        if env_f != env_l:
            rejects.append(
                f"  {label} -- couples environment {env_f} to environment "
                f"{env_l}. SolverDrake solves each environment independently, "
                "so a coupler cannot span two."
            )
            continue
        pairs = [
            (sf + axis - env_f * n_dof_env, sl + axis - env_f * n_dof_env)
            for axis in range(nf)
        ]
        if any(follower == leader for follower, leader in pairs):
            rejects.append(
                f"  {label} -- couples a dof to itself, which constrains "
                "nothing and has no Jacobian."
            )
            continue
        rows.extend((jf, env_f, follower, leader) for follower, leader in pairs)

    if rejects:
        return [], rejects

    # The solve is one batched launch over a fixed [num_envs, K] table, so slot
    # k must name the same local dof pair in every world. Sorting makes the
    # comparison independent of authoring order.
    def slot(row):
        return (row[2], row[3])

    per_env: list[list[tuple[int, int, int, int]]] = [[] for _ in range(n_env)]
    for row in rows:
        per_env[row[1]].append(row)
    for env_rows in per_env:
        env_rows.sort(key=slot)
    reference = [slot(row) for row in per_env[0]]
    for env, env_rows in enumerate(per_env[1:], start=1):
        if [slot(row) for row in env_rows] != reference:
            rejects.append(
                f"  environment {env} carries a different set of mimic "
                f"constraints than environment 0 ({len(env_rows)} couplers "
                f"against {len(reference)}, or on different dofs). DrakeWarp "
                "solves every environment with one batched constraint table, "
                "so the worlds must be replicas of each other."
            )
            return [], rejects

    return [row for env_rows in per_env for row in env_rows], []


def mimic_index_maps(model, layout) -> MimicIndexMaps | None:
    """Build the coupler tables on the layout's device.

    Call after `intake.support.check_supported_constraints`.

    Args:
        model: The Newton model.
        layout: The model's `Layout`.

    Returns:
        The tables, or `None` if the model has no mimic or any mimic is
        unrepresentable.
    """
    rows, rejects = mimic_coupler_rows(model, layout)
    if rejects or not rows:
        return None

    n_env = layout.num_envs
    # Single pass over the rows; a scan per world is O(num_envs^2).
    per_env: list[list[tuple[int, int, int, int]]] = [[] for _ in range(n_env)]
    for row in rows:
        per_env[row[1]].append(row)
    k = len(per_env[0])
    follower_joint = np.empty((n_env, k), dtype=np.int32)
    for env, env_rows in enumerate(per_env):
        follower_joint[env] = [row[0] for row in env_rows]
    dof_follower = np.asarray([row[2] for row in per_env[0]], dtype=np.int32)
    dof_leader = np.asarray([row[3] for row in per_env[0]], dtype=np.int32)

    return MimicIndexMaps(
        count=k,
        dof_follower=wp.array(dof_follower, dtype=int, device=layout.device),
        dof_leader=wp.array(dof_leader, dtype=int, device=layout.device),
        follower_joint=wp.array(
            follower_joint, dtype=int, device=layout.device
        ),
    )
