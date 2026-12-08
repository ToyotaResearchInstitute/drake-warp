"""Validate Newton models and map their fields into solver coordinates.

Structural maps are built once at construction. Live properties are read
from the model arrays each step; edits that change derived gates go through
`SolverDrake.notify_model_changed`.

Topology vocabulary
-------------------
articulation
    One of Newton's joint ranges
    `[articulation_start[a], articulation_start[a + 1])`.
tree joint, loop-closing joint
    Newton allows one joint per child body in a tree. A joint whose child
    body is already the child of an earlier joint closes a kinematic loop.
    Loop closures become body-pair constraints (`constraints/holonomic/`).
trimmed range
    An articulation's joint range with its trailing loop-closing joints
    removed. Tree sweeps (mass matrix, Jacobians, kinematics) run over it,
    indexing each joint by its offset in the range.
tree ancestor
    A joint's parent joint in the trimmed tree: the tree joint whose child
    is this joint's parent body, or -1 at a root (parent is the world).
dummy DOF
    A DOF of a loop-closing joint. It is not part of the tree, gets
    A_ii = 1, and receives no force, so the solve holds it at v_i = 0.
kinematic body
    A body flagged `BodyFlags.KINEMATIC`, whose pose and velocity are
    prescribed by the caller. Each connected tree is entirely dynamic or
    entirely kinematic.
scalar-coordinate DOF
    A DOF whose velocity is the rate of its own scalar coordinate,
    v_i = d(q_j)/dt (PRISMATIC, REVOLUTE, and D6 axes). Limits, position
    drives, mimics, and joint friction act only on these.

Indices are global (over all environments) unless named "local": an
env-local index is `global - env·N` for N items per environment. `Layout`
holds these per-environment counts.
"""
