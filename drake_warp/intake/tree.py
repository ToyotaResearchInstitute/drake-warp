"""Loop-closing joints, tree ancestry, and trimmed articulation ranges.

Uses only `model.joint_parent`, `joint_child`, and `articulation_start`.
Terms are defined in the `intake` package docstring.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LoopClosure:
    """One loop-closing joint and the bodies it connects."""

    joint: int  # global index of the loop-closing joint
    owner: int  # tree joint whose child is also `child`
    parent: int  # body A (the joint's parent), or -1 for the world
    child: int  # body B (the joint's child), never the world


def loop_closure_joints(model) -> list[LoopClosure]:
    """Return the joints that close a kinematic loop, in model order.

    A joint closes a loop when an earlier joint already has the same child
    body. Classification uses this duplicate `joint_child`, not
    `joint_articulation == -1`: a standalone root without an articulation is
    an ordinary tree edge.

    Args:
        model: The Newton model.

    Returns:
        One `LoopClosure` per loop-closing joint, in joint order.
    """
    joint_child = np.asarray(model.joint_child.numpy()).reshape(-1)
    joint_parent = np.asarray(model.joint_parent.numpy()).reshape(-1)
    joints = np.flatnonzero(joint_child >= 0)
    children = joint_child[joints]
    # `np.unique` returns each child's first occurrence, its owning joint.
    unique_children, first = np.unique(children, return_index=True)
    is_owner = np.zeros(joints.size, dtype=bool)
    is_owner[first] = True
    owner_of = dict(
        zip(unique_children.tolist(), joints[first].tolist(), strict=True)
    )
    return [
        LoopClosure(
            joint=int(joint),
            owner=owner_of[int(child)],
            parent=int(joint_parent[joint]),
            child=int(child),
        )
        for joint, child in zip(
            joints[~is_owner].tolist(),
            children[~is_owner].tolist(),
            strict=True,
        )
    ]


def tree_joint_ancestor(model) -> np.ndarray:
    """Return each joint's tree ancestor, ignoring loop-closing joints.

    A joint's ancestor is the tree joint whose child is the joint's parent
    body. This equals `model.joint_ancestor` on a model without loop
    closures. Newton's version resolves a body claimed by two joints to the
    loop-closing one, which lies outside the trimmed tree.

    Args:
        model: The Newton model.

    Returns:
        int32 array [max(joint_count, 1)], -1 where the parent is the world.
    """
    joint_count = max(int(model.joint_count), 0)
    body_count = max(int(model.body_count), 0)
    ancestor = np.full(max(joint_count, 1), -1, dtype=np.int32)
    if joint_count == 0:
        return ancestor

    joint_parent = np.asarray(model.joint_parent.numpy()).reshape(-1)
    joint_child = np.asarray(model.joint_child.numpy()).reshape(-1)
    is_loop = np.zeros(joint_count, dtype=bool)
    for closure in loop_closure_joints(model):
        is_loop[closure.joint] = True

    owner = np.full(max(body_count, 1), -1, dtype=np.int32)
    for joint in range(joint_count):
        child = int(joint_child[joint])
        if 0 <= child < body_count and not is_loop[joint]:
            owner[child] = joint

    for joint in range(joint_count):
        parent = int(joint_parent[joint])
        if 0 <= parent < body_count:
            ancestor[joint] = owner[parent]

    # A tree joint's ancestor chain must end at the world. A cycle means the
    # tree has no root (for example a closed loop with nothing welded or
    # attached to the world), and every ancestor walk downstream would spin.
    state = np.zeros(joint_count, dtype=np.int8)  # 0 new, 1 on path, 2 done
    for start in range(joint_count):
        path = []
        walk = start
        while walk != -1 and state[walk] == 0:
            state[walk] = 1
            path.append(walk)
            walk = int(ancestor[walk])
        if walk != -1 and state[walk] == 1:
            cycle = path[path.index(walk) :]
            raise ValueError(
                "Joint ancestor chain forms a cycle through joints "
                f"{cycle}: the articulation has no root. Attach one of its "
                "bodies to the world (e.g. a fixed or free root joint)."
            )
        for joint in path:
            state[joint] = 2
    return ancestor


def tree_articulation_joints(model) -> tuple[np.ndarray, np.ndarray]:
    """Return each articulation's trimmed joint range.

    Only trailing loop-closing joints are removed; `intake/support.py`
    rejects a loop-closing joint elsewhere in the range.
    The returned ranges may contain gaps between articulations.

    Args:
        model: The Newton model.

    Returns:
        `(first, count)`, int32 arrays [articulation_count]: the first joint
        and the number of tree joints of each articulation.
    """
    prefix = np.asarray(
        model.articulation_start.numpy(), dtype=np.int64
    ).reshape(-1)
    is_loop = np.zeros(max(int(model.joint_count), 1), dtype=bool)
    for closure in loop_closure_joints(model):
        is_loop[closure.joint] = True

    count = int(model.articulation_count)
    first = prefix[:count].astype(np.int32)
    joints = np.zeros(count, dtype=np.int32)
    for art in range(count):
        last = int(prefix[art + 1])
        while last > int(first[art]) and is_loop[last - 1]:
            last -= 1
        joints[art] = last - int(first[art])
    return first, joints


def interior_loop_joints(model) -> list[LoopClosure]:
    """Return loop-closing joints that lie inside a trimmed range.

    Such a joint is not in its articulation's trailing block, so it cannot
    be removed without making the range non-contiguous. `intake/support.py`
    rejects these.
    """
    prefix = np.asarray(model.articulation_start.numpy()).reshape(-1)
    first, joints = tree_articulation_joints(model)
    interior = []
    for closure in loop_closure_joints(model):
        art = int(np.searchsorted(prefix, closure.joint, side="right")) - 1
        if 0 <= art < len(first) and closure.joint < int(first[art]) + int(
            joints[art]
        ):
            interior.append(closure)
    return interior
