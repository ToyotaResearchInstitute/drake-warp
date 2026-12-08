"""Reject model features that `SolverDrake` does not implement.

Construction and model-change notifications validate topology, joint and
actuator parameters, and the supported constraint families. Unsupported features
raise `NotImplementedError`. Invalid parameter values raise `ValueError`.
Contact-buffer compatibility is checked at each step.
"""

from __future__ import annotations

import numpy as np
from newton import BodyFlags, JointTargetMode, JointType

from drake_warp.intake.field_readers import (
    dof_has_authored_limit,
    dof_has_authored_velocity_limit,
    joint_is_universal,
)
from drake_warp.intake.maps import (
    Layout,
    dof_index_arrays,
    friction_supported_dofs,
    kinematic_body_flags,
)
from drake_warp.intake.mimic import mimic_coupler_rows
from drake_warp.intake.tendons import tendon_parameter_errors, tendon_rows
from drake_warp.intake.tree import (
    interior_loop_joints,
    loop_closure_joints,
    tree_articulation_joints,
)

# Joint types whose coordinates are not one per dof, so the per-dof diagonal
# limit term in `constraints/dof/limits.py` cannot represent their limits:
#   BALL: the coordinate is a quaternion and `joint_qd` is an angular
#         velocity, so a per-axis limit needs an Euler decomposition.
#   DISTANCE: the limit is on ||p|| between the anchors, one scalar spanning
#             three linear dofs, so its Hessian block is not diagonal.
#   FREE: has no scalar coordinate to limit.
_UNENFORCEABLE_LIMIT_TYPES = (
    JointType.BALL,
    JointType.DISTANCE,
    JointType.FREE,
)

# Loop-closing joint types `constraints/holonomic/` can state: FIXED -> weld,
# REVOLUTE -> hinge, BALL -> ball, DISTANCE -> bounded separation.
_HOLONOMIC_CLOSURE_TYPES = frozenset(
    int(t)
    for t in (
        JointType.FIXED,
        JointType.REVOLUTE,
        JointType.BALL,
        JointType.DISTANCE,
    )
)

# D6 is a family of joint shapes. The universal shape (two angular dofs, no
# linear dof, non-parallel axes) maps to `constraints/holonomic/universal.py`;
# every other shape is refused. `intake.field_readers.joint_is_universal` is
# the single definition of the shape.
_D6 = int(JointType.D6)

_VELOCITY_LIMIT_ADVICE = {
    int(JointType.BALL): (
        "SolverDrake enforces a velocity limit only on dofs that are the rate "
        "of their own scalar coordinate; a BALL joint's `joint_qd` is an "
        "angular velocity in the joint frame, not three independent "
        "coordinate rates. Model the joint as a D6 with angular axes, whose "
        "per-axis velocity limits DrakeWarp does enforce."
    ),
    int(JointType.DISTANCE): (
        "A DISTANCE joint's dofs are not per-coordinate rates, so a per-dof "
        "velocity bound does not mean what it says."
    ),
    int(JointType.FREE): (
        "A FREE joint's translational and angular velocity are components "
        "of its COM twist in the joint parent-anchor basis, not independent "
        "position-coordinate rates. Componentwise bounds on these twists "
        "are not implemented. If the intent was "
        "to bound a floating base, express it as a D6 joint with limited axes."
    ),
}

_LIMIT_ADVICE = {
    int(JointType.BALL): (
        "SolverDrake enforces limits only on dofs that are the rate of their "
        "own scalar coordinate; a BALL joint's coordinate is a quaternion. "
        "No solver in Newton enforces these -- SolverMuJoCo builds the joint "
        "with limited=False. Drop the limit, or model the joint as a D6 with "
        "angular axes, whose per-axis limits DrakeWarp does enforce."
    ),
    int(JointType.DISTANCE): (
        "A DISTANCE joint's limit is on the distance between the anchors, "
        "not on any one coordinate. Newton supports it only in SolverXPBD."
    ),
    int(JointType.FREE): (
        "A FREE joint has no scalar coordinate to limit. If the intent was to "
        "bound a floating base, express it as a D6 joint with limited axes."
    ),
}


def _joint_name(model, joint: int) -> str:
    """Return `label [joint i]`, or `joint i` without a label."""
    labels = getattr(model, "joint_label", None)
    if labels is not None:
        try:
            label = labels[joint]
        except (IndexError, TypeError):
            label = None
        if label:
            return f"{label!s} [joint {joint}]"
    return f"joint {joint}"


def _body_name(model, body: int) -> str:
    """Return `label [body i]`, or `body i` without a label."""
    labels = getattr(model, "body_label", None)
    if labels is not None:
        try:
            label = labels[body]
        except (IndexError, TypeError):
            label = None
        if label:
            return f"{label!s} [body {body}]"
    return f"body {body}"


def _authored_limit_dofs(
    jtype: int, lower, upper, start: int, stop: int
) -> list[int]:
    """Return the DOFs in `[start, stop)` with an authored position limit.

    A DISTANCE joint also treats a negative bound as unset (Newton's
    `add_joint_distance` convention), so its default `(-1, 1)` is a 1 m
    upper bound and `(-1, -1)` is unlimited.
    """
    dofs = [
        d
        for d in range(start, stop)
        if bool(dof_has_authored_limit(lower[d], upper[d]))
    ]
    if jtype == int(JointType.DISTANCE):
        dofs = [d for d in dofs if lower[d] >= 0.0 or upper[d] >= 0.0]
    return dofs


def _check_supported_kinematic_bodies(model) -> None:
    """Reject a tree joint between a dynamic and a kinematic body.

    Kinematic DOFs are dropped from the constraint Jacobian, which is exact
    only when M has no coupling between kinematic and dynamic DOFs. Loop
    closures are constraints, not tree edges, and may join the two.

    Raises:
        NotImplementedError: A tree joint mixes body roles.
    """
    kinematic = kinematic_body_flags(model)
    if not kinematic.any():
        return
    parents = model.joint_parent.numpy().reshape(-1)
    children = model.joint_child.numpy().reshape(-1)
    closures = {c.joint for c in loop_closure_joints(model)}
    lines = []
    for joint, (parent, child) in enumerate(
        zip(parents, children, strict=True)
    ):
        if joint in closures or parent < 0 or child < 0:
            continue
        if kinematic[parent] == kinematic[child]:
            continue
        lines.append(
            f"  {_joint_name(model, joint)} joins {_body_name(model, parent)} "
            f"to {_body_name(model, child)}."
        )
    if lines:
        raise NotImplementedError(
            "SolverDrake cannot solve a connected joint tree that mixes "
            "dynamic and kinematic bodies:\n"
            + "\n".join(lines)
            + "\nUse uniform body roles in each connected tree. A dynamic "
            "body parented to a kinematic one, or the reverse, requires "
            "prescribed-coordinate reduction that is not implemented."
        )


def check_supported_body_properties(model) -> None:
    """Revalidate invariants that depend on body flags.

    Also requires the same kinematic flags in every environment.

    Raises:
        NotImplementedError: The flags break a supported-model invariant.
    """
    check_supported_model_features(model)
    _check_supported_kinematic_bodies(model)
    layout = Layout.of(model)
    kinematic = kinematic_body_flags(model).reshape(
        layout.num_envs, layout.bodies_per_env
    )
    if not np.all(kinematic == kinematic[0]):
        raise NotImplementedError(
            "SolverDrake requires identical kinematic body roles in "
            "replicated worlds."
        )
    _check_supported_mimic_constraints(model)
    check_supported_tendons(model)


def check_supported_model_features(model) -> None:
    """Reject particles, disabled joints, and proxy bodies.

    Raises:
        NotImplementedError: The model contains one of these.
    """
    if int(model.particle_count):
        raise NotImplementedError(
            "SolverDrake supports rigid bodies only; the model contains "
            "particles. Use a particle solver for that state domain."
        )
    enabled = getattr(model, "joint_enabled", None)
    if enabled is not None and not np.all(enabled.numpy()):
        raise NotImplementedError(
            "SolverDrake requires enabled tree and loop joints; disabled "
            "joints cannot be disconnected from its fixed coordinate layout."
        )
    flags = model.body_flags.numpy()
    if np.any(flags & int(BodyFlags.PROXY)):
        raise NotImplementedError(
            "SolverDrake does not support proxy-body momentum exchange."
        )


def check_supported_topology(model) -> None:
    """Reject joint topologies the tree sweeps cannot represent.

    Includes the checks of `check_supported_model_features`, mixed-role
    trees, ROD joints, unsupported loop closures, and unswept bodies.

    Raises:
        NotImplementedError: The topology is unsupported.
    """
    check_supported_model_features(model)
    _check_supported_kinematic_bodies(model)
    joint_type = np.asarray(model.joint_type.numpy()).reshape(-1)

    rod = np.flatnonzero(joint_type == int(JointType.ROD))
    if rod.size:
        listed = ", ".join(_joint_name(model, int(j)) for j in rod[:8])
        if rod.size > 8:
            listed += f", ... ({rod.size} total)"
        raise NotImplementedError(
            f"SolverDrake does not support JointType.ROD joints: {listed}. "
            "(Mirrors newton.eval_inverse_dynamics_force's restriction.)"
        )

    _check_supported_loop_closures(model)
    _check_every_body_is_swept(model)


def _check_every_body_is_swept(model) -> None:
    """Reject bodies that are not the child of a joint in a trimmed range.

    Such a body has no generalized coordinates, so the solver would never
    write its pose. Models built for maximal-coordinate solvers (no FREE
    joints, no `add_articulation`) typically have this shape. Kinematic
    bodies need a tree joint too, since their motion enters contact.
    """
    body_count = int(model.body_count)
    if body_count == 0:
        return

    joint_child = np.asarray(model.joint_child.numpy()).reshape(-1)
    first, joints = tree_articulation_joints(model)
    swept = np.zeros(max(int(model.joint_count), 1), dtype=bool)
    for art in range(len(first)):
        swept[int(first[art]) : int(first[art]) + int(joints[art])] = True

    reached = np.zeros(body_count, dtype=bool)
    for joint, child in enumerate(joint_child):
        if 0 <= child < body_count and swept[joint]:
            reached[child] = True

    stranded = np.flatnonzero(~reached)
    if not stranded.size:
        return

    listed = ", ".join(_body_name(model, int(b)) for b in stranded[:8])
    if stranded.size > 8:
        listed += f", ... ({stranded.size} total)"
    raise NotImplementedError(
        "SolverDrake solves in minimal coordinates over a tree of joints, so "
        "every body needs a joint inside some articulation's range "
        f"to give it generalized coordinates. These {stranded.size} have "
        f"none: {listed}.\n"
        f"The model declares {int(model.articulation_count)} articulation(s) "
        f"for {body_count} bodies. A body meant to float freely needs an "
        "explicit FREE joint (`add_joint_free`), and every joint chain needs "
        "an `add_articulation([...])` -- a model written for a "
        "maximal-coordinate solver such as SolverKamino usually has neither, "
        "and would step here without moving."
    )


def _check_supported_loop_closures(model) -> None:
    """Reject loop closures that `constraints/holonomic/` cannot represent.

    Supported closing joints are FIXED (weld), REVOLUTE (hinge), BALL (ball),
    DISTANCE (bounded separation), and universal D6 (universal). Any other
    type would lock DOFs the model leaves free. A loop-closing joint must
    also come after the tree joints of its articulation range, since only
    trailing joints can be trimmed.
    """
    joint_type = np.asarray(model.joint_type.numpy()).reshape(-1)
    closures = loop_closure_joints(model)

    universal = joint_is_universal(model)
    unsupported = [
        c
        for c in closures
        if int(joint_type[c.joint]) not in _HOLONOMIC_CLOSURE_TYPES
        and not (int(joint_type[c.joint]) == _D6 and universal[c.joint])
    ]
    if unsupported:
        lines = [
            f"  {_joint_name(model, c.joint)} "
            f"({_closure_shape(model, c.joint, joint_type)}) closes a loop "
            f"onto body {c.child}, already the child of "
            f"{_joint_name(model, c.owner)}"
            for c in unsupported
        ]
        supported = ", ".join(
            JointType(t).name for t in sorted(_HOLONOMIC_CLOSURE_TYPES)
        )
        raise NotImplementedError(
            "SolverDrake states a kinematic loop closure as a holonomic "
            "constraint (`constraints/holonomic/`), so only these closing "
            f"joint types are supported: {supported}, plus a D6 that is a "
            "universal joint -- two angular dofs, no linear one, axes not "
            "parallel. These are not:\n"
            + "\n".join(lines)
            + "\nClose the loop with one of those instead -- splitting a link "
            "in two and welding it back together turns any loop into a tree "
            "-- or merge the bodies with ModelBuilder.collapse_fixed_joints()."
        )

    interior = interior_loop_joints(model)
    if interior:
        lines = [
            f"  {_joint_name(model, c.joint)} closes a loop onto body "
            f"{c.child} but is not the last joint of its articulation"
            for c in interior
        ]
        raise NotImplementedError(
            "SolverDrake removes a loop-closing joint from its articulation's "
            "joint range, which it can only do from the end of that range:\n"
            + "\n".join(lines)
            + "\nAdd the loop-closing joint after every joint of the "
            "articulations it closes over."
        )


def _closure_shape(model, joint: int, joint_type) -> str:
    """Name a rejected closure's joint type; a D6 also says why it failed."""
    name = JointType(int(joint_type[joint])).name
    if int(joint_type[joint]) != _D6:
        return name
    dof_dim = np.asarray(model.joint_dof_dim.numpy()).reshape(-1, 2)[joint]
    if int(dof_dim[0]) == 0 and int(dof_dim[1]) == 2:
        return f"{name} universal with parallel axes"
    return (
        f"{name} with {int(dof_dim[0])} linear and "
        f"{int(dof_dim[1])} angular dofs"
    )


def _check_supported_velocity_limits(model) -> None:
    """Reject velocity limits that cannot be enforced or satisfied.

    A limit |v_i| ≤ vmax on a FREE, BALL, or DISTANCE DOF has no
    scalar-coordinate rate to bound, and vmax < 0 is infeasible. vmax = 0
    is allowed and locks the DOF.
    """
    velocity_limit = getattr(model, "joint_velocity_limit", None)
    if velocity_limit is None:
        return
    vmax = np.asarray(velocity_limit.numpy(), dtype=np.float64).reshape(-1)
    joint_type = np.asarray(model.joint_type.numpy()).reshape(-1)
    joint_qd_start = np.asarray(model.joint_qd_start.numpy()).reshape(-1)
    joint_dof_dim = np.asarray(model.joint_dof_dim.numpy())

    lines: list[str] = []

    negative = np.flatnonzero(vmax < 0.0)
    if negative.size:
        listed = ", ".join(
            f"dof {int(d)}: {vmax[int(d)]:g}" for d in negative[:8]
        )
        if negative.size > 8:
            listed += f", ... ({negative.size} total)"
        lines.append(
            f"  negative joint_velocity_limit -- {listed}\n"
            "    A velocity limit is a magnitude: |v| <= vmax. A negative "
            "value makes the feasible set empty. Use Newton's 'unlimited' "
            "default of 1e6 if the dof is meant to be unbounded."
        )

    unenforceable: list[tuple[int, int]] = []
    for jtype in _UNENFORCEABLE_LIMIT_TYPES:
        for joint_raw in np.flatnonzero(joint_type == int(jtype)):
            joint = int(joint_raw)
            start = int(joint_qd_start[joint])
            count = int(joint_dof_dim[joint, 0] + joint_dof_dim[joint, 1])
            stop = min(start + count, vmax.size)
            if stop <= start:
                continue
            if any(
                bool(dof_has_authored_velocity_limit(vmax[d]))
                for d in range(start, stop)
            ):
                unenforceable.append((joint, int(jtype)))

    unenforceable.sort()
    for joint, jtype in unenforceable:
        start = int(joint_qd_start[joint])
        count = int(joint_dof_dim[joint, 0] + joint_dof_dim[joint, 1])
        stop = min(start + count, vmax.size)
        limited = [
            d
            for d in range(start, stop)
            if bool(dof_has_authored_velocity_limit(vmax[d]))
        ]
        ranges = ", ".join(f"dof {d}: |v| <= {vmax[d]:g}" for d in limited)
        lines.append(
            f"  {_joint_name(model, joint)} ({JointType(jtype).name}) -- "
            f"{ranges}\n    {_VELOCITY_LIMIT_ADVICE[jtype]}"
        )

    if lines:
        raise NotImplementedError(
            "SolverDrake cannot enforce these joint velocity limits, and "
            "refuses to drop them silently:\n" + "\n".join(lines)
        )


def _check_supported_mimic_constraints(model) -> None:
    """Raise on the rejections from `intake.mimic.mimic_coupler_rows`."""
    _rows, rejects = mimic_coupler_rows(model, Layout.of(model))
    if rejects:
        raise NotImplementedError(
            "SolverDrake cannot represent these mimic constraints, and "
            "refuses to drop them silently:\n" + "\n".join(rejects)
        )


def check_supported_tendons(model) -> None:
    """Reject `drake:` fixed tendons `TendonDrive` cannot apply.

    Raises:
        ValueError: A tendon parameter is out of range.
        NotImplementedError: A tendon cannot be expanded into replicated
            rows.
    """
    _rows, rejects = tendon_rows(model, Layout.of(model))
    if rejects:
        raise NotImplementedError(
            "SolverDrake cannot represent these fixed tendons:\n"
            + "\n".join(rejects)
        )
    invalid = tendon_parameter_errors(model)
    if invalid:
        raise ValueError(
            "Invalid fixed tendon parameters: " + "; ".join(invalid)
        )


def check_supported_drive_parameters(model) -> None:
    """Validate actuator, damping, friction, and spring parameters.

    `joint_target_ke`, `joint_target_kd`, `joint_damping`,
    `joint_friction`, and `joint_stiffness` must be finite and nonnegative;
    `joint_effort_limit` must be nonnegative and may be +inf; `joint_rest_q`
    must be finite. Nonzero friction and stiffness are allowed only on
    `friction_supported_dofs`, and a positive position gain in a POSITION or
    POSITION_VELOCITY mode only on PRISMATIC, REVOLUTE, or D6 DOFs. Errors
    list global DOF indices (coordinate indices for `joint_rest_q`).

    Raises:
        ValueError: A value is out of range or a target mode is unknown.
        NotImplementedError: A DOF carries a force this solver cannot apply.
    """
    errors = []
    for name in (
        "joint_target_ke",
        "joint_target_kd",
        "joint_effort_limit",
        "joint_damping",
        "joint_friction",
        "joint_stiffness",
    ):
        array = getattr(model, name, None)
        if array is None:
            continue
        values = array.numpy()
        invalid = np.isnan(values) | (values < 0)
        if name != "joint_effort_limit":
            invalid |= ~np.isfinite(values)
        bad = np.flatnonzero(invalid)
        if bad.size:
            errors.append(f"{name}: invalid values at DOFs {bad.tolist()}")
    rest_q = getattr(model, "joint_rest_q", None)
    if rest_q is not None:
        bad = np.flatnonzero(~np.isfinite(rest_q.numpy()))
        if bad.size:
            errors.append(
                f"joint_rest_q: nonfinite values at coordinates {bad.tolist()}"
            )
    modes = model.joint_target_mode.numpy()
    bad = np.flatnonzero(
        ~np.isin(modes, [int(mode) for mode in JointTargetMode])
    )
    if bad.size:
        errors.append(
            f"joint_target_mode: unknown modes at DOFs {bad.tolist()}"
        )
    if errors:
        raise ValueError("Invalid actuator parameters: " + "; ".join(errors))

    supported = friction_supported_dofs(model)
    for name, what in (
        ("joint_friction", "friction"),
        ("joint_stiffness", "stiffness"),
    ):
        values = getattr(model, name, None)
        if values is None:
            continue
        unsupported = np.flatnonzero((values.numpy() != 0) & (supported == 0))
        if unsupported.size:
            raise NotImplementedError(
                f"SolverDrake applies {name} only to PRISMATIC, "
                "REVOLUTE, and D6 tree-joint DOFs; nonzero values at DOFs "
                f"{unsupported.tolist()} belong to FREE, BALL, or DISTANCE "
                f"joints or to a loop-closing joint. Author zero {what} "
                "there or use a solver that supports it."
            )
    coordinates, _ = dof_index_arrays(model)
    position_modes = np.isin(
        modes,
        [int(JointTargetMode.POSITION), int(JointTargetMode.POSITION_VELOCITY)],
    )
    unsupported = np.flatnonzero(
        position_modes & (model.joint_target_ke.numpy() > 0) & (coordinates < 0)
    )
    if unsupported.size:
        raise NotImplementedError(
            "SolverDrake position drives require scalar coordinates; "
            f"unsupported DOFs: {unsupported.tolist()}. FREE/BALL/DISTANCE "
            "position or orientation targets need a different actuator law. "
            "Use zero position gain or a supported velocity drive."
        )


def check_supported_contacts(contacts) -> None:
    """Reject a contact buffer holding body-pair-reduced contacts.

    Body-pair reduction keeps a few representative contacts per body pair,
    normal bin, and spatial cell. It has not been validated against this
    solver's patch construction and contact law. The stamp is a host-side
    property of the buffer, so the check does no device work and is safe
    during graph capture.

    Args:
        contacts: The step's `newton.Contacts`, or `None`.

    Raises:
        NotImplementedError: `contacts` came from a pipeline with
            `body_pair_reduction`.
    """
    if contacts is not None and contacts.rigid_contact_body_pair_reduced:
        raise NotImplementedError(
            "SolverDrake is not validated for body-pair-reduced contacts; "
            "build the CollisionPipeline without body_pair_reduction."
        )


def check_supported_constraints(model) -> None:
    """Reject authored drives, limits, mimics, and tendons the solve cannot
    enforce.

    Runs `check_supported_drive_parameters`, the velocity-limit, mimic, and
    tendon checks, and rejects position limits on FREE, BALL, and tree DISTANCE
    joints.

    Raises:
        ValueError: An actuator parameter is out of range.
        NotImplementedError: A constraint cannot be enforced.
    """
    check_supported_drive_parameters(model)
    _check_supported_velocity_limits(model)
    _check_supported_mimic_constraints(model)
    check_supported_tendons(model)
    joint_type = np.asarray(model.joint_type.numpy()).reshape(-1)
    joint_qd_start = np.asarray(model.joint_qd_start.numpy()).reshape(-1)
    joint_dof_dim = np.asarray(model.joint_dof_dim.numpy())
    lower = np.asarray(
        model.joint_limit_lower.numpy(), dtype=np.float64
    ).reshape(-1)
    upper = np.asarray(
        model.joint_limit_upper.numpy(), dtype=np.float64
    ).reshape(-1)

    # A DISTANCE joint that closes a loop is exempt: its
    # `[min_distance, max_distance]` is the constraint
    # `constraints/holonomic/distance.py` states.
    enforced_by_a_holonomic_constraint = {
        c.joint
        for c in loop_closure_joints(model)
        if int(joint_type[c.joint]) == int(JointType.DISTANCE)
    }

    offenders: list[tuple[int, int]] = []
    for jtype in _UNENFORCEABLE_LIMIT_TYPES:
        for joint_raw in np.flatnonzero(joint_type == int(jtype)):
            joint = int(joint_raw)
            if joint in enforced_by_a_holonomic_constraint:
                continue
            start = int(joint_qd_start[joint])
            count = int(joint_dof_dim[joint, 0] + joint_dof_dim[joint, 1])
            stop = min(start + count, lower.size, upper.size)
            if stop <= start:
                continue
            if _authored_limit_dofs(int(jtype), lower, upper, start, stop):
                offenders.append((joint, int(jtype)))

    if not offenders:
        return

    offenders.sort()
    lines = []
    for joint, jtype in offenders:
        start = int(joint_qd_start[joint])
        count = int(joint_dof_dim[joint, 0] + joint_dof_dim[joint, 1])
        stop = min(start + count, lower.size, upper.size)
        limited = _authored_limit_dofs(jtype, lower, upper, start, stop)
        ranges = ", ".join(
            f"dof {d}: [{lower[d]:g}, {upper[d]:g}]" for d in limited
        )
        lines.append(
            f"  {_joint_name(model, joint)} ({JointType(jtype).name}) -- "
            f"{ranges}\n    {_LIMIT_ADVICE[jtype]}"
        )

    raise NotImplementedError(
        "SolverDrake cannot enforce joint limits on these joints, and "
        "refuses to drop them silently:\n" + "\n".join(lines)
    )
