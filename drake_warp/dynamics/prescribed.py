"""Prescribed root motion: the velocity implied by a rewritten `joint_X_p`.

Newton animates a fixed-base articulation by rewriting its root joint's
parent anchor X_WF (`joint_X_p`) between steps. No DOF carries the velocity
of that motion, so this module recovers it by backward difference:

    V_WF = [(p_WFo,n - p_WFo,n-1) / h;  θk / h],

where θk is the Euler vector of R_WF,n R_WF,n-1ᵀ. Every body B of the
articulation then receives the rigid offset

    ΔV_WBcm_W = [v_WFo + ω × p_FoBcm_W;  ω],   (v_WFo, ω) = V_WF.

This offset is the prescribed-motion bias b_B: it is added to the input
velocity V_WBcm_W_n, to iterate body velocities, and to the reported
`body_qd`. A prescribed base has unlimited authority, so the offset does not
enter the momentum balance, and its Coriolis coupling into the joints is
neglected.

Roots whose body is KINEMATIC carry their own velocity in the state and are
skipped. The difference lags the true velocity by one step (separation error
O(a h²) for root acceleration a). The first step after construction or
`reset()` seeds the history and infers zero motion; a jump in `joint_X_p` at
any other time reads as one step of large velocity.
"""

import numpy as np
import warp as wp

from drake_warp.intake.maps import kinematic_body_flags
from drake_warp.intake.tree import tree_articulation_joints

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _root_frame_twists(
    root_joints: wp.array[int],
    joint_X_p: wp.array[wp.transform],
    inv_dt: wp.float32,
    primed: wp.array[int],
    prev_X_p: wp.array[wp.transform],
    joint_twist: wp.array[wp.spatial_vector],
    motion_seen: wp.array[int],
):
    """One thread per world-rooted root joint j: V_WF by backward difference.

    Writes `joint_twist[j]` = [v_WFo; ω] in W [m/s; rad/s] (see the module
    docstring), sets `motion_seen[j]` if it is nonzero, and advances
    `prev_X_p[j]` to the current X_WF.

    Where `primed[j]` = 0 there is no previous pose: the twist is zero and the
    history is seeded. The flag lives on the device so that a captured graph
    captured on the first step still differences on replay.
    """
    i = wp.tid()
    j = root_joints[i]
    X1 = joint_X_p[j]
    if primed[j] == 0:
        primed[j] = 1
        prev_X_p[j] = X1
        joint_twist[j] = wp.spatial_vector(
            wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0)),
            wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0)),
        )
        return
    X0 = prev_X_p[j]
    p1 = wp.transform_get_translation(X1)
    p0 = wp.transform_get_translation(X0)
    q1 = wp.transform_get_rotation(X1)
    q0 = wp.transform_get_rotation(X0)

    # The rotation carrying frame 0 onto frame 1, in W, as angle * axis.
    dq = q1 * wp.quat_inverse(q0)
    s = wp.sqrt(dq[0] * dq[0] + dq[1] * dq[1] + dq[2] * dq[2])
    omega = wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
    if s > wp.float32(1.0e-12):
        w = dq[3]
        angle = wp.float32(2.0) * wp.atan2(s, wp.abs(w))
        sign = wp.float32(1.0)
        if w < wp.float32(0.0):
            sign = wp.float32(-1.0)
        omega = wp.vec3(dq[0], dq[1], dq[2]) * (sign * angle * inv_dt / s)

    if (
        p1[0] != p0[0]
        or p1[1] != p0[1]
        or p1[2] != p0[2]
        or omega[0] != 0.0
        or omega[1] != 0.0
        or omega[2] != 0.0
    ):
        motion_seen[j] = 1
    joint_twist[j] = wp.spatial_vector((p1 - p0) * inv_dt, omega)
    prev_X_p[j] = X1


@wp.kernel
def _body_velocity_offsets(
    body_root_joint: wp.array[int],
    joint_twist: wp.array[wp.spatial_vector],
    joint_X_p: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_offset: wp.array[wp.spatial_vector],
):
    """One thread per body B: `body_offset[B]` = ΔV_WBcm_W.

    The root twist [v_WFo; ω] shifted to Bcm: [v_WFo + ω × p_FoBcm_W; ω].
    Bodies without a prescribed root receive zero.
    """
    b = wp.tid()
    j = body_root_joint[b]
    if j < 0:
        body_offset[b] = wp.spatial_vector(
            wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0)),
            wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0)),
        )
        return
    T = joint_twist[j]
    omega = wp.spatial_bottom(T)
    v_P = wp.spatial_top(T)
    p_P = wp.transform_get_translation(joint_X_p[j])
    p_com = wp.transform_point(body_q[b], body_com[b])
    body_offset[b] = wp.spatial_vector(
        v_P + wp.cross(omega, p_com - p_P), omega
    )


@wp.kernel
def _reset_roots(
    root_joints: wp.array[int],
    joint_world: wp.array[int],
    world_mask: wp.array[bool],
    primed: wp.array[int],
    joint_twist: wp.array[wp.spatial_vector],
    motion_seen: wp.array[int],
):
    j = root_joints[wp.tid()]
    world = joint_world[j]
    if world >= 0 and world_mask[world]:
        primed[j] = 0
        joint_twist[j] = wp.spatial_vector()
        motion_seen[j] = 0


@wp.kernel
def _reset_body_offsets(
    body_world: wp.array[int],
    world_mask: wp.array[bool],
    body_offset: wp.array[wp.spatial_vector],
):
    b = wp.tid()
    world = body_world[b]
    if world >= 0 and world_mask[world]:
        body_offset[b] = wp.spatial_vector()


@wp.kernel
def add_spatial(
    a: wp.array[wp.spatial_vector],
    b: wp.array[wp.spatial_vector],
    out: wp.array[wp.spatial_vector],
):
    """Elementwise `out = a + b` over spatial vectors; `out` may alias `a`."""
    i = wp.tid()
    out[i] = a[i] + b[i]


def world_rooted_articulations(
    model, *, include_kinematic: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Find world-rooted tree joints and the root that owns each body.

    Loop-closing joints are ignored. An articulation may contain several
    world-rooted trees; each body is assigned to the root of its own tree.

    Args:
        model: Newton model with validated tree topology.
        include_kinematic: Also include roots whose child body is KINEMATIC.
            Their velocity comes from the state, so they are excluded by
            default.

    Returns:
        Int32 arrays `(root_joints, body_root_joint)`: the included root
        joints, and for each body its root joint or -1.
    """
    body_count = int(model.body_count)
    body_root_joint = np.full(body_count, -1, dtype=np.int32)
    roots: list[int] = []
    if int(model.articulation_count) <= 0:
        return np.asarray(roots, dtype=np.int32), body_root_joint
    first, counts = tree_articulation_joints(model)
    parents = model.joint_parent.numpy().reshape(-1)
    children = model.joint_child.numpy().reshape(-1)
    kinematic = kinematic_body_flags(model)
    for start, count in zip(first, counts, strict=True):
        for joint in range(int(start), int(start + count)):
            parent, child = int(parents[joint]), int(children[joint])
            if child < 0:
                continue
            if parent < 0:
                if include_kinematic or not kinematic[child]:
                    roots.append(joint)
                    body_root_joint[child] = joint
            else:
                body_root_joint[child] = body_root_joint[parent]
    return np.asarray(roots, dtype=np.int32), body_root_joint


class PrescribedRootMotion:
    """Per-body velocity offsets ΔV_WBcm_W from rewritten root anchors.

    `body_offset` [body_count] holds ΔV_WBcm_W [m/s; rad/s]. On a model with
    no world-rooted articulation, `active` is False and `body_offset` stays
    zero.
    """

    def __init__(self, model):
        self.model = model
        self.device = model.device
        # Every world-rooted root is differenced, kinematic-rooted ones
        # included, so that `refresh` can toggle an articulation on or off
        # without changing a buffer's shape.
        roots, _ = world_rooted_articulations(model, include_kinematic=True)
        self.active = roots.size > 0
        self.root_joints = wp.array(roots, dtype=int, device=self.device)
        self.joint_world = model.joint_world
        self.body_world = model.body_world
        # Layout accepts an unpartitioned single world as implicit world 0.
        # Match that interpretation without changing the model's global IDs.
        if int(model.world_count) == 1:
            for name in ("joint_world", "body_world"):
                values = getattr(model, name).numpy()
                if values.size and np.all(values == -1):
                    setattr(
                        self,
                        name,
                        wp.zeros(values.size, dtype=int, device=self.device),
                    )
        _, body_root_joint = world_rooted_articulations(model)
        self.body_root_joint = wp.array(
            body_root_joint, dtype=int, device=self.device
        )
        # The differenced history. `primed` is 0 until the first step seeds it
        # (and again after `reset()`), so that step infers no motion.
        self.prev_X_p = wp.clone(model.joint_X_p)
        self.primed = wp.zeros(
            (int(model.joint_count),), dtype=int, device=self.device
        )
        # Sticky until reset: a stopped root can still have unsupported
        # acceleration, so zero instantaneous twist does not restore reactions.
        self.motion_seen = wp.zeros(
            model.joint_count, dtype=int, device=self.device
        )
        self.joint_twist = wp.zeros(
            (int(model.joint_count),),
            dtype=wp.spatial_vector,
            device=self.device,
        )
        self.body_offset = wp.zeros(
            (max(int(model.body_count), 1),),
            dtype=wp.spatial_vector,
            device=self.device,
        )

    def compute(self, body_q: wp.array, dt: float) -> None:
        """Difference `joint_X_p` against the last step; update `body_offset`.

        Args:
            body_q: This step's body poses X_WB from forward kinematics.
            dt: Time step h [s].
        """
        if not self.active:
            return
        wp.launch(
            _root_frame_twists,
            dim=int(self.root_joints.shape[0]),
            inputs=[
                self.root_joints,
                self.model.joint_X_p,
                wp.float32(1.0 / float(dt)),
                self.primed,
                self.prev_X_p,
                self.joint_twist,
                self.motion_seen,
            ],
            device=self.device,
        )
        wp.launch(
            _body_velocity_offsets,
            dim=int(self.model.body_count),
            inputs=[
                self.body_root_joint,
                self.joint_twist,
                self.model.joint_X_p,
                body_q,
                self.model.body_com,
                self.body_offset,
            ],
            device=self.device,
        )

    def reset(self, world_mask: wp.array[bool] | None = None) -> None:
        """Clear the history; the next step re-seeds it with zero root motion.

        Call after a state reset so that a `joint_X_p` written before the
        next step is read as a new pose, not as one step of large velocity.

        Args:
            world_mask: Optional [world_count] bool mask of worlds to reset;
                None resets all.
        """
        if not self.active:
            return
        if world_mask is None:
            self.primed.zero_()
            self.joint_twist.zero_()
            self.motion_seen.zero_()
            self.body_offset.zero_()
            return
        wp.launch(
            _reset_roots,
            dim=int(self.root_joints.shape[0]),
            inputs=[
                self.root_joints,
                self.joint_world,
                world_mask,
                self.primed,
                self.joint_twist,
                self.motion_seen,
            ],
            device=self.device,
        )
        wp.launch(
            _reset_body_offsets,
            dim=int(self.model.body_count),
            inputs=[self.body_world, world_mask, self.body_offset],
            device=self.device,
        )

    def refresh(self) -> None:
        """Recompute which bodies receive a root offset from `body_flags`.

        Bodies under a KINEMATIC root get none. Only `body_root_joint`
        changes, in place.
        """
        _, body_root_joint = world_rooted_articulations(self.model)
        self.body_root_joint.assign(body_root_joint)


__all__ = ["PrescribedRootMotion", "add_spatial", "world_rooted_articulations"]
