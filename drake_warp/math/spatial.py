"""Spatial algebra in [linear; angular] order, referenced at body COMs.

`wp.spatial_top` is the linear half and `wp.spatial_bottom` the angular half.
Newton's `body_qd` and `body_f` are referenced at Bcm and expressed in W.
FREE-joint `joint_qd` is also referenced at Bcm but expressed in the parent
joint frame. Symbols are defined in `drake_warp/__init__.py` and
`drake_warp/math/__init__.py`.

At the COM the first mass moment vanishes, so the spatial inertia is block
diagonal, gravity has no moment, and the velocity-dependent bias wrench has
no linear part.
"""

from __future__ import annotations

import warp as wp

wp.set_module_options({"enable_backward": False})


@wp.func
def shift_velocity(
    V_WBp_W: wp.spatial_vector, p_BpBq_W: wp.vec3
) -> wp.spatial_vector:
    """Return V_WBq_W = Φ(p_BpBq_W) V_WBp_W for points Bp, Bq fixed on B.

    The linear part gains ω × p_BpBq_W; the angular part is unchanged.
    """
    w = wp.spatial_bottom(V_WBp_W)
    v = wp.spatial_top(V_WBp_W)
    return wp.spatial_vector(v + wp.cross(w, p_BpBq_W), w)


@wp.func
def _shift_acceleration(
    A_WBp_W: wp.spatial_vector, p_BpBq_W: wp.vec3, w_WB_W: wp.vec3
) -> wp.spatial_vector:
    """Return A_WBq_W from A_WBp_W for points Bp, Bq fixed on B.

    a_Bq = a_Bp + α × p + ω × (ω × p) with p = p_BpBq_W and ω = `w_WB_W`;
    α is unchanged. The centripetal term needs ω, which the acceleration
    alone does not determine.
    """
    alpha = wp.spatial_bottom(A_WBp_W)
    a = (
        wp.spatial_top(A_WBp_W)
        + wp.cross(alpha, p_BpBq_W)
        + wp.cross(w_WB_W, wp.cross(w_WB_W, p_BpBq_W))
    )
    return wp.spatial_vector(a, alpha)


@wp.func
def compose_velocity(
    V_WPp_W: wp.spatial_vector,
    p_PpBp_W: wp.vec3,
    V_PBp_W: wp.spatial_vector,
) -> wp.spatial_vector:
    """Return V_WBp_W from the parent velocity and the relative velocity.

    Pp is fixed on parent P and Bp on child B; V_PBp_W is B's velocity at Bp
    measured in P. With p = p_PpBp_W:

        v_WBp = v_WPp + ω_WP × p + v_PBp,     ω_WB = ω_WP + ω_PB.
    """
    w_WP_W = wp.spatial_bottom(V_WPp_W)
    v_WPp_W = wp.spatial_top(V_WPp_W)
    w_PB_W = wp.spatial_bottom(V_PBp_W)
    v_PBp_W = wp.spatial_top(V_PBp_W)
    return wp.spatial_vector(
        v_WPp_W + wp.cross(w_WP_W, p_PpBp_W) + v_PBp_W, w_WP_W + w_PB_W
    )


@wp.func
def compose_acceleration(
    A_WPp_W: wp.spatial_vector,
    V_WPp_W: wp.spatial_vector,
    p_PpBp_W: wp.vec3,
    V_PBp_W: wp.spatial_vector,
    A_PBp_W: wp.spatial_vector,
) -> wp.spatial_vector:
    """Return A_WBp_W from the parent and relative accelerations.

    Pp is fixed on parent P and Bp on child B; V_PBp_W and A_PBp_W are
    measured in P. With p = p_PpBp_W and ω = ω_WP:

        a_WBp = a_WPp + α_WP × p + ω × (ω × p) + a_PBp + 2 ω × v_PBp,
        α_WB  = α_WP + α_PB + ω × ω_PB.
    """
    w_WP_W = wp.spatial_bottom(V_WPp_W)
    A_shifted = _shift_acceleration(A_WPp_W, p_PpBp_W, w_WP_W)
    alpha = (
        wp.spatial_bottom(A_shifted)
        + wp.spatial_bottom(A_PBp_W)
        + wp.cross(w_WP_W, wp.spatial_bottom(V_PBp_W))
    )
    a = (
        wp.spatial_top(A_shifted)
        + wp.spatial_top(A_PBp_W)
        + wp.float32(2.0) * wp.cross(w_WP_W, wp.spatial_top(V_PBp_W))
    )
    return wp.spatial_vector(a, alpha)


@wp.func
def shift_force(
    F_BBp_W: wp.spatial_vector, p_BpBq_W: wp.vec3
) -> wp.spatial_vector:
    """Return F_BBq_W, the wrench F_BBp_W moved from Bp to Bq on body B.

    The force f is unchanged and the torque becomes τ - p_BpBq_W × f. This
    is the dual shift Φ(-p_BpBq_W)ᵀ F_BBp_W.
    """
    tau = wp.spatial_bottom(F_BBp_W)
    force = wp.spatial_top(F_BBp_W)
    return wp.spatial_vector(force, tau - wp.cross(p_BpBq_W, force))


@wp.func
def transform_mobilizer_velocity_to_body(
    X_WF: wp.transform,
    p_MoBcm_F: wp.vec3,
    V_FMo_F: wp.spatial_vector,
) -> wp.spatial_vector:
    """Return V_FBcm_W, the child COM velocity relative to the joint frame.

    F is the joint frame fixed on the parent and M the joint frame fixed on
    child B. The mobilizer velocity V_FMo_F is shifted from Mo to Bcm by
    p_MoBcm_F, then rotated from F to W by X_WF.
    """
    q_WF = wp.transform_get_rotation(X_WF)
    w_F = wp.spatial_bottom(V_FMo_F)
    v_Mo_F = wp.spatial_top(V_FMo_F)
    w_W = wp.quat_rotate(q_WF, w_F)
    v_Bcm_W = wp.quat_rotate(q_WF, v_Mo_F + wp.cross(w_F, p_MoBcm_F))
    return wp.spatial_vector(v_Bcm_W, w_W)


@wp.func
def transform_mobilizer_accel_bias_to_body(
    X_WF: wp.transform,
    p_MoBcm_F: wp.vec3,
    V_FMo_F: wp.spatial_vector,
    A_FMo_F: wp.spatial_vector,
) -> wp.spatial_vector:
    """Return the mobilizer acceleration A_FMo_F shifted to Bcm, in W.

    Uses the rigid-body acceleration shift with ω = ω_FM, then rotates from
    F to W. Frames are as in `transform_mobilizer_velocity_to_body`.
    """
    q_WF = wp.transform_get_rotation(X_WF)
    shifted = _shift_acceleration(
        A_FMo_F, p_MoBcm_F, wp.spatial_bottom(V_FMo_F)
    )
    return wp.spatial_vector(
        wp.quat_rotate(q_WF, wp.spatial_top(shifted)),
        wp.quat_rotate(q_WF, wp.spatial_bottom(shifted)),
    )


@wp.func
def inertia_com_world(X_WB: wp.transform, I_BBcm_B: wp.mat33) -> wp.mat33:
    """Return I_BBcm_W = R_WB I_BBcm_B R_WBᵀ."""
    R_WB = wp.quat_to_matrix(wp.transform_get_rotation(X_WB))
    return R_WB @ I_BBcm_B @ wp.transpose(R_WB)


@wp.func
def spatial_inertia_com_world(
    X_WB: wp.transform,
    I_BBcm_B: wp.mat33,
    body_mass: wp.float32,
) -> wp.spatial_matrix:
    """Return the 6x6 spatial inertia diag(m I₃, I_BBcm_W) about Bcm, in W.

    It maps [a_Bcm; α] to [f; τ_Bcm]. Units [kg, kg·m²]. Matches Newton's
    `compute_body_spatial_inertia`.
    """
    I_BBcm_W = inertia_com_world(X_WB, I_BBcm_B)
    m = body_mass
    zero = wp.float32(0.0)
    # fmt: off
    return wp.spatial_matrix(
        m,    zero, zero, zero, zero, zero,
        zero, m,    zero, zero, zero, zero,
        zero, zero, m,    zero, zero, zero,
        zero, zero, zero, I_BBcm_W[0, 0], I_BBcm_W[0, 1], I_BBcm_W[0, 2],
        zero, zero, zero, I_BBcm_W[1, 0], I_BBcm_W[1, 1], I_BBcm_W[1, 2],
        zero, zero, zero, I_BBcm_W[2, 0], I_BBcm_W[2, 1], I_BBcm_W[2, 2],
    )
    # fmt: on


@wp.func
def dynamic_bias_force_com_world(
    X_WB: wp.transform,
    I_BBcm_B: wp.mat33,
    V_WBcm_W: wp.spatial_vector,
) -> wp.spatial_vector:
    """Return the velocity-dependent bias wrench [0; ω × (I_BBcm_W ω)].

    About Bcm only the gyroscopic torque remains [N·m]; the linear term of an
    origin-referenced bias vanishes.
    """
    w = wp.spatial_bottom(V_WBcm_W)
    I_BBcm_W = inertia_com_world(X_WB, I_BBcm_B)
    return wp.spatial_vector(wp.vec3(), wp.cross(w, I_BBcm_W @ w))


@wp.func
def gravity_force_com_world(
    body_mass: wp.float32, gravity: wp.vec3
) -> wp.spatial_vector:
    """Return the gravity wrench [m g; 0] on a body about its COM [N]."""
    return wp.spatial_vector(body_mass * gravity, wp.vec3())


@wp.func
def euler_vector(q: wp.quat) -> wp.vec3:
    """Return the rotation vector θ k of a unit quaternion q = (x, y, z, w).

    θ ∈ [0, π] is the angle and k the unit axis; q is sign-normalized to the
    shorter rotation, so the result jumps at θ = π. For small θ the factor
    θ / sin(θ/2) takes its limit 2.
    """
    v = wp.vec3(q[0], q[1], q[2])
    w = q[3]
    if w < wp.float32(0.0):
        v = -v
        w = -w
    s = wp.length(v)
    if s < wp.float32(1.0e-7):
        # theta ~ 2s, and v/s is the axis, so theta*k -> 2*v.
        return wp.float32(2.0) * v
    return (wp.float32(2.0) * wp.atan2(s, w) / s) * v
