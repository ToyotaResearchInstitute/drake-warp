"""The construction-time body-pair table that fixes pair-ids, roles, and N_p.

Collision flags, groups and filter pairs determine the candidate body pairs.
Their count bounds the patch capacity N_p.
"""

from dataclasses import dataclass

import numpy as np
import warp as wp
from newton import ShapeFlags

from drake_warp._newton_internal import test_group_pair
from drake_warp.dynamics.prescribed import world_rooted_articulations
from drake_warp.intake.field_readers import (
    shape_collision_filter_pairs,
)
from drake_warp.intake.maps import kinematic_body_flags

_COLLIDE_SHAPES_FLAG = int(ShapeFlags.COLLIDE_SHAPES)

# `test_group_pair` is a Warp function; calling it from Python runs Warp's
# overload resolution on every call. `Function.func` is the undecorated Python
# body, which keeps Newton as the single definition of the group semantics
# without the dispatch cost. Falls back to the Warp function if the attribute
# is absent.
_groups_can_collide = getattr(test_group_pair, "func", test_group_pair)


@dataclass(frozen=True)
class PatchTable:
    """The body-pair table returned by `build_patch_table`.

    `num_pairs` and `num_patches` (N_p) are fixed. The device arrays depend
    on kinematic flags and are rewritten in place by `refresh_patch_roles`:

        body_pair_to_pair_id  [(B+1)²], indexed (lb0 + 1)(B + 1) + (lb1 + 1)
                              for env-local bodies lb0, lb1 (world = -1);
                              symmetric; -1 where no dynamic body is involved.
        pair_body_b_local     [num_pairs] env-local index of B.
        pair_body_a_local     [num_pairs] env-local index of A, or -1.

    `patch_table_dim` is B + 1 for B bodies per env.
    """

    num_pairs: int
    num_patches: int
    patch_table_dim: int
    local_pairs: (
        np.ndarray
    )  # int [num_pairs, 2]: the candidate (lo, hi) local body pairs
    body_pair_to_pair_id: wp.array
    pair_body_b_local: wp.array
    pair_body_a_local: wp.array


def normalize_filter_pairs(source) -> set[tuple[int, int]]:
    """Return excluded shape pairs as a symmetric set of index tuples.

    Args:
        source: An (N, 2) array from `shape_collision_filter_pairs_array()`,
            a set of tuples from Newton's deprecated attribute, a list, a
            `wp.array`, or None.

    Returns:
        Every (a, b) and (b, a) for each excluded pair.
    """
    if source is None:
        return set()
    if isinstance(source, wp.array):
        source = source.numpy()
    if isinstance(source, np.ndarray):
        rows = (
            source.reshape(-1, 2)
            if source.size
            else np.empty((0, 2), dtype=np.int64)
        )
    else:
        rows = [tuple(p) for p in source]
        if not rows:
            return set()
    out: set[tuple[int, int]] = set()
    for a, b in rows:
        ia, ib = int(a), int(b)
        out.add((ia, ib))
        out.add((ib, ia))
    return out


def build_patch_table(
    model,
    device,
    num_envs: int,
    bodies_per_env: int,
    body_cols: wp.array,
    velocity_cols: wp.array,
    patch_capacity: int,
) -> PatchTable:
    """Enumerate candidate body pairs, assign their roles, and size N_p.

    A shape pair is eligible iff both shapes have `COLLIDE_SHAPES`, their
    collision groups interact, the pair is not filtered, and the shapes are
    on different bodies of the same env (or one is a world shape). Eligible
    shape pairs map to env-local body pairs; a body pair in which no body
    owns a DOF is discarded. The union over envs is used, since shapes need
    not be spread evenly.

    Pair-ids and N_p depend only on which bodies own DOFs
    (`velocity_cols`), so they are fixed. Roles depend on which bodies are
    dynamic (`body_cols`, emptied by a kinematic flag):

    - B is dynamic; when both are, B has the higher local index.
    - A keeps its index if it is dynamic, kinematic, or part of a
      world-rooted articulation, since its velocity enters v_r. Otherwise
      (world or static) A is -1.
    - A pair with no dynamic body keeps its pair-id but maps to -1 in the
      table, so its contacts are ignored.

    Args:
        model: The Newton model.
        device: Device for the table arrays.
        num_envs: Number of environments E.
        bodies_per_env: Bodies per environment.
        body_cols: Per-body constraint-response column count; 0 marks a
            non-dynamic body.
        velocity_cols: Per-body DOF column count from the layout.
        patch_capacity: Per-env contact capacity N_c.

    Returns:
        The `PatchTable`.

    Raises:
        NotImplementedError: If per-body structure differs across envs.
    """
    shape_body = np.asarray(model.shape_body.numpy(), dtype=np.int64).reshape(
        -1
    )
    num_shapes = shape_body.size

    flags_src = getattr(model, "shape_flags", None)
    if flags_src is not None:
        shape_flags = np.asarray(flags_src.numpy(), dtype=np.int64).reshape(-1)
        collide = (shape_flags & _COLLIDE_SHAPES_FLAG) != 0
    else:
        collide = np.ones(num_shapes, dtype=bool)

    # Without collision groups, every flagged shape pair is a candidate.
    group_src = getattr(model, "shape_collision_group", None)
    groups = None
    if group_src is not None:
        groups = np.asarray(
            group_src.numpy() if isinstance(group_src, wp.array) else group_src,
            dtype=np.int64,
        ).reshape(-1)

    filters = shape_collision_filter_pairs(model)

    bpe = bodies_per_env
    body_movable = velocity_cols.numpy().reshape(-1) > 0
    _check_env_replicas(num_envs, bpe, body_movable)

    # World shapes pair with every env; env shapes pair within their env only.
    shape_env = np.where(shape_body >= 0, shape_body // bpe, -1)
    world_shapes = [
        s for s in range(num_shapes) if shape_env[s] < 0 and collide[s]
    ]

    local_pairs: set[tuple[int, int]] = set()

    def add_pair(s0: int, s1: int, env: int, excluded: set) -> bool:
        """Record the body pair of shapes `s0`, `s1` in env `env`.

        Returns True if the result depends only on the two bodies (recorded,
        or rejected for every shape pair on them), and False if a
        shape-specific test (filter or group) rejected it, so another shape
        on the same bodies may still pass.
        """
        if (s0, s1) in excluded:
            return False
        if groups is not None and not _groups_can_collide(
            int(groups[s0]), int(groups[s1])
        ):
            return False
        b0 = int(shape_body[s0])
        b1 = int(shape_body[s1])
        lb0 = b0 - env * bpe if b0 >= 0 else -1
        lb1 = b1 - env * bpe if b1 >= 0 else -1
        if lb0 == lb1:
            return True  # Same body, or both world: no constraint.
        lo, hi = (lb0, lb1) if lb0 < lb1 else (lb1, lb0)
        mov_lo = lo >= 0 and bool(body_movable[lo])
        mov_hi = bool(body_movable[hi])
        if not (mov_lo or mov_hi):
            return True  # Neither body owns a DOF, whatever its flag.
        local_pairs.add((lo, hi))
        return True

    # Union over all envs: envs are replicas, but shapes need not be evenly
    # distributed.
    env_shape_lists: dict[int, list[int]] = {}
    for s in range(num_shapes):
        e = int(shape_env[s])
        if e >= 0 and collide[s]:
            env_shape_lists.setdefault(e, []).append(s)

    world_filters = normalize_filter_pairs(
        filters[np.any(np.isin(filters, world_shapes), axis=1)]
    )
    previous_layout = None
    for env, shapes in env_shape_lists.items():
        # Newton's filter rows are canonical (s0 < s1), sorted by s0.
        first, last = shapes[0], shapes[-1]
        start, end = np.searchsorted(filters[:, 0], (first, last + 1))
        block = filters[start:end]
        block = block[block[:, 1] <= last]
        layout = (
            (np.asarray(shapes) - first).tobytes(),
            (shape_body[shapes] - env * bpe).tobytes(),
            groups[shapes].tobytes() if groups is not None else None,
            (block - first).tobytes(),
        )
        if layout != previous_layout:
            excluded = normalize_filter_pairs(block)
            for i, s0 in enumerate(shapes):
                for s1 in shapes[i + 1 :]:
                    add_pair(s0, s1, env, excluded)
            previous_layout = layout
        # Every world shape sits on body -1, so all of them map an env shape
        # onto the same local pair (-1, body(s)). Scanning the whole world-shape
        # list per env shape is quadratic in the env count when each env has
        # its own body-less collider, so stop at the first world shape that
        # decides the body pair.
        for s in shapes:
            if (-1, int(shape_body[s]) - env * bpe) in local_pairs:
                continue
            for ws in world_shapes:
                if add_pair(ws, s, env, world_filters):
                    break

    pairs = sorted(local_pairs)
    # Pair IDs follow lexicographic order. Each active patch needs at least
    # one contact, so the per-world contact capacity also bounds patch slots.
    num_pairs = len(pairs)
    num_patches = min(num_pairs, int(patch_capacity))
    local_pairs_np = np.asarray(pairs, dtype=np.int32).reshape(num_pairs, 2)

    table, pair_b_local, pair_a_local = _patch_roles(
        model, num_envs, bpe, body_cols, local_pairs_np
    )

    return PatchTable(
        num_pairs=num_pairs,
        num_patches=num_patches,
        patch_table_dim=bpe + 1,
        local_pairs=local_pairs_np,
        # Maps an env-local body pair to its stable pair-id.
        body_pair_to_pair_id=wp.array(table, dtype=int, device=device),
        pair_body_b_local=wp.array(pair_b_local, dtype=int, device=device),
        pair_body_a_local=wp.array(pair_a_local, dtype=int, device=device),
    )


def _check_env_replicas(
    num_envs: int, bodies_per_env: int, *per_body: np.ndarray
) -> None:
    """Reject per-body data that differs across envs; all share one table."""
    if num_envs <= 1:
        return
    bpe = bodies_per_env
    for values in per_body:
        if not np.all(values.reshape(num_envs, bpe) == values[:bpe]):
            raise NotImplementedError(
                "ContactConstraint requires identical per-env body "
                "structure (env replicas)."
            )


def _patch_roles(
    model,
    num_envs: int,
    bodies_per_env: int,
    body_cols: wp.array,
    local_pairs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pair table and per-pair-id B and A indices for the current flags.

    Returns `(body_pair_to_pair_id, pair_body_b_local, pair_body_a_local)`
    as host arrays; see `PatchTable` and `build_patch_table`.
    """
    bpe = bodies_per_env
    body_dynamic = body_cols.numpy().reshape(-1) > 0
    body_kinematic = kinematic_body_flags(model)
    # Bodies of a world-rooted articulation may move with a rewritten root
    # `joint_X_p`, welded or not, and keep their index like a kinematic body.
    body_prescribed = world_rooted_articulations(model)[1] >= 0
    _check_env_replicas(
        num_envs, bpe, body_dynamic, body_kinematic, body_prescribed
    )

    num_pairs = int(local_pairs.shape[0])
    table_dim = bpe + 1
    table = np.full(table_dim * table_dim, -1, dtype=np.int32)
    pair_b_local = np.zeros(max(num_pairs, 1), dtype=np.int32)
    pair_a_local = np.zeros(max(num_pairs, 1), dtype=np.int32)
    for pidx in range(num_pairs):
        lo, hi = int(local_pairs[pidx, 0]), int(local_pairs[pidx, 1])
        dyn_lo = lo >= 0 and bool(body_dynamic[lo])
        dyn_hi = bool(body_dynamic[hi])
        if dyn_hi:
            b_local, a_local = hi, lo
            a_dynamic = dyn_lo
        else:
            b_local, a_local = lo, hi
            a_dynamic = dyn_hi
        pair_b_local[pidx] = b_local
        # An anchored A (world, or welded to nothing that moves) is -1; a
        # kinematic A, or a welded member of a world-rooted articulation, keeps
        # its index so its prescribed velocity reaches `v_AcBc_W`.
        keep_a = a_local >= 0 and (
            a_dynamic
            or bool(body_kinematic[a_local])
            or bool(body_prescribed[a_local])
        )
        pair_a_local[pidx] = a_local if keep_a else -1
        # A pair with no dynamic body takes no impulse; its table entry stays
        # -1 so the grouping kernels skip its contacts.
        if not (dyn_lo or dyn_hi):
            continue
        table[(lo + 1) * table_dim + (hi + 1)] = pidx
        table[(hi + 1) * table_dim + (lo + 1)] = pidx
    return table, pair_b_local, pair_a_local


def refresh_patch_roles(
    table: PatchTable,
    model,
    num_envs: int,
    bodies_per_env: int,
    body_cols: wp.array,
) -> None:
    """Rewrite `table`'s device arrays in place for new kinematic flags.

    Pair-ids and N_p are unchanged, and the arrays keep their identity, so
    captured graphs read the new roles. `body_cols` must already reflect the
    new flags (`Dynamics.refresh_kinematic_bodies`).
    """
    pair_table, pair_b_local, pair_a_local = _patch_roles(
        model, num_envs, bodies_per_env, body_cols, table.local_pairs
    )
    table.body_pair_to_pair_id.assign(pair_table)
    table.pair_body_b_local.assign(pair_b_local)
    table.pair_body_a_local.assign(pair_a_local)
