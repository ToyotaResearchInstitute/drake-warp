"""Geometry shared by the loop closures: frames P and Q, midpoint M, weights.

Each constraint states its potential on V_ABm_W, the relative spatial
velocity at the midpoint M, and stores its impulse and curvature about Bcm.
The helpers here compute the frames, the weights w and w_r, the velocity
shift to M, and the impulse shift back to the two COMs. Notation is defined
in `holonomic/__init__.py`.
"""

import warp as wp

from drake_warp.constraints.pairs import BodyPairSlots

wp.set_module_options({"enable_backward": False})


_ZERO3 = wp.constant(wp.vec3(0.0, 0.0, 0.0))

#: Floor on a body mass [kg] before it is inverted for w, so a massless
#: dynamic body (a modelling error) does not make R⁻¹ infinite.
_MIN_MASS = wp.constant(wp.float32(1.0e-12))

#: The same floor on tr(I)/3 [kg·m²], for `angular_delassus_weight`.
_MIN_INERTIA = wp.constant(wp.float32(1.0e-12))


@wp.struct
class AnchorFrames:
    """Geometry of one closure at the input pose, from `anchor_frames`."""

    # p_BcmM_W [m].
    p_BcmM_W: wp.vec3
    # p_AcmBcm_W [m].
    p_AcmBcm_W: wp.vec3
    # p_PoQo_W [m].
    p_PoQo_W: wp.vec3
    # R_WP as an xyzw quaternion [-].
    q_WP: wp.quat
    # R_PQ as an xyzw quaternion [-].
    q_PQ: wp.quat
    # w = 1/m_A + 1/m_B [1/kg], with masses floored at `_MIN_MASS`.
    w_delassus: wp.float32


@wp.func
def anchor_frames(
    env: int,
    joint: int,
    lbB: int,
    lbA: int,
    bodies_per_env: int,
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_mass: wp.array[wp.float32],
    body_response_cols: wp.array[int],
) -> AnchorFrames:
    """Compute frames P and Q, the midpoint M, and the weight w.

    X_WP = X_WA `joint_X_p` and X_WQ = X_WB `joint_X_c`. When `lbA < 0`, A is
    the world, `joint_X_p` is X_WP, and A adds nothing to w. A body with no
    Jacobian columns (`body_response_cols`) also adds nothing. The midpoint
    is located from each COM as

        p_BcmM_W = p_BcmQo_W - ½ p_PoQo_W,
        p_AcmM_W = p_AcmPo_W + ½ p_PoQo_W.

    Args:
        env: Environment index.
        joint: Global index of the loop-closing joint.
        lbB: Env-local index of body B.
        lbA: Env-local index of body A, or -1 for the world.
        bodies_per_env: Bodies per environment.
        joint_X_p: Newton `joint_X_p`, X_AP per joint.
        joint_X_c: Newton `joint_X_c`, X_BQ per joint.
        body_q: X_WB per body.
        body_com: p_BoBcm_B per body [m].
        body_mass: Body mass [kg].
        body_response_cols: Jacobian columns per body; 0 for a body that
            does not respond to forces.

    Returns:
        The closure's `AnchorFrames`.
    """
    out = AnchorFrames()
    bB = env * bodies_per_env + lbB

    X_WB = body_q[bB]
    X_WQ = X_WB * joint_X_c[joint]
    p_BcmQ_W = wp.transform_get_translation(X_WQ) - wp.transform_point(
        X_WB, body_com[bB]
    )
    w_delassus = wp.float32(0.0)
    if body_response_cols[bB] > 0:
        w_delassus = wp.float32(1.0) / wp.max(body_mass[bB], _MIN_MASS)

    X_WP = joint_X_p[joint]
    p_AcmP_W = _ZERO3
    if lbA >= 0:
        bA = env * bodies_per_env + lbA
        X_WA = body_q[bA]
        X_WP = X_WA * X_WP
        p_AcmP_W = wp.transform_get_translation(X_WP) - wp.transform_point(
            X_WA, body_com[bA]
        )
        if body_response_cols[bA] > 0:
            w_delassus += wp.float32(1.0) / wp.max(body_mass[bA], _MIN_MASS)

    p_PoQo_W = wp.transform_get_translation(
        X_WQ
    ) - wp.transform_get_translation(X_WP)
    q_WP = wp.transform_get_rotation(X_WP)

    # M is the midpoint of P and Q, so both bodies are loaded at one point.
    p_BcmM_W = p_BcmQ_W - wp.float32(0.5) * p_PoQo_W
    p_AcmM_W = p_AcmP_W + wp.float32(0.5) * p_PoQo_W

    out.p_BcmM_W = p_BcmM_W
    # p_AcmM - p_BcmM = p_AcmBcm for any M.
    out.p_AcmBcm_W = p_AcmM_W - p_BcmM_W
    out.p_PoQo_W = p_PoQo_W
    out.q_WP = q_WP
    out.q_PQ = wp.quat_inverse(q_WP) * wp.transform_get_rotation(X_WQ)
    out.w_delassus = w_delassus
    return out


@wp.func
def angular_delassus_weight(
    env: int,
    lbB: int,
    lbA: int,
    bodies_per_env: int,
    body_inertia: wp.array[wp.mat33],
    body_response_cols: wp.array[int],
) -> wp.float32:
    """Return w_r = 3/tr(I_A) + 3/tr(I_B) [1/(kg·m²)] for rotational rows.

    tr(I)/3 is invariant under rotation, so the body-frame inertia is used
    directly. The world (`lbA < 0`) and bodies with no Jacobian columns add
    nothing; each tr(I)/3 is floored at `_MIN_INERTIA`.
    """
    bB = env * bodies_per_env + lbB
    w = wp.float32(0.0)
    if body_response_cols[bB] > 0:
        w = wp.float32(1.0) / wp.max(
            wp.trace(body_inertia[bB]) / wp.float32(3.0), _MIN_INERTIA
        )
    if lbA >= 0:
        bA = env * bodies_per_env + lbA
        if body_response_cols[bA] > 0:
            w += wp.float32(1.0) / wp.max(
                wp.trace(body_inertia[bA]) / wp.float32(3.0), _MIN_INERTIA
            )
    return w


@wp.func
def seat_slot(
    env: int,
    slot: int,
    lbB: int,
    lbA: int,
    frames: AnchorFrames,
    pairs: BodyPairSlots,
):
    """Record the body pair of `slot` and mark the slot and bodies active.

    The set clears `active` and `body_active` before any member builds, so a
    row that returns without calling this stays inactive.
    """
    bodies_per_env = pairs.bodies_per_env
    pairs.body_b_local[env, slot] = lbB
    pairs.body_a_local[env, slot] = lbA
    pairs.active[env, slot] = 1
    pairs.body_active[env * bodies_per_env + lbB] = 1
    if lbA >= 0:
        pairs.p_AcmBcm_W[env, slot] = frames.p_AcmBcm_W
        pairs.body_active[env * bodies_per_env + lbA] = 1


# -- Velocities ---------------------------------------------------------


@wp.func
def shift_to_M(V_rel: wp.spatial_vector, p_BcmM: wp.vec3) -> wp.spatial_vector:
    """Return Φ(p_BcmM) V_rel = [v + ω × p_BcmM; ω], the velocity at M."""
    w = wp.spatial_bottom(V_rel)
    return wp.spatial_vector(wp.spatial_top(V_rel) + wp.cross(w, p_BcmM), w)


@wp.func
def frame_velocity(
    env: int,
    slot: int,
    p_BcmM: wp.vec3,
    pairs: BodyPairSlots,
    V_WBcm_W: wp.array[wp.spatial_vector],
) -> wp.spatial_vector:
    """Return V_ABm_W at the current iterate.

    V_ABcm_W = V_WBcm_W - Φ(p_AcmBcm_W) V_WAcm_W (with V_WAcm_W = 0 for the
    world), shifted to M by `shift_to_M`.
    """
    bodies_per_env = pairs.bodies_per_env
    VB = V_WBcm_W[env * bodies_per_env + pairs.body_b_local[env, slot]]
    v = wp.spatial_top(VB)
    w = wp.spatial_bottom(VB)
    lbA = pairs.body_a_local[env, slot]
    if lbA >= 0:
        VA = V_WBcm_W[env * bodies_per_env + lbA]
        wA = wp.spatial_bottom(VA)
        v = v - (wp.spatial_top(VA) + wp.cross(wA, pairs.p_AcmBcm_W[env, slot]))
        w = w - wA
    return shift_to_M(wp.spatial_vector(v, w), p_BcmM)


@wp.func
def frame_trial_velocity(
    alpha: wp.float32,
    env: int,
    slot: int,
    p_BcmM: wp.vec3,
    pairs: BodyPairSlots,
    V_WBcm_W: wp.array[wp.spatial_vector],
    delta_V_WBcm_W: wp.array[wp.spatial_vector],
) -> wp.spatial_vector:
    """Return V_ABm_W at the line-search point v + αΔv.

    The body Jacobians are fixed during the solve, so each body velocity is
    exactly `V_WBcm_W + α delta_V_WBcm_W`, where `delta_V_WBcm_W` is the body
    velocity of Δv.
    """
    bodies_per_env = pairs.bodies_per_env
    bB = env * bodies_per_env + pairs.body_b_local[env, slot]
    VB = V_WBcm_W[bB] + alpha * delta_V_WBcm_W[bB]
    v = wp.spatial_top(VB)
    w = wp.spatial_bottom(VB)
    lbA = pairs.body_a_local[env, slot]
    if lbA >= 0:
        bA = env * bodies_per_env + lbA
        VA = V_WBcm_W[bA] + alpha * delta_V_WBcm_W[bA]
        wA = wp.spatial_bottom(VA)
        v -= wp.spatial_top(VA) + wp.cross(wA, pairs.p_AcmBcm_W[env, slot])
        w -= wA
    return shift_to_M(wp.spatial_vector(v, w), p_BcmM)


# -- Impulse ------------------------------------------------------------


@wp.func
def write_pair_impulse(
    env: int,
    slot: int,
    p_BcmM: wp.vec3,
    gamma_lin: wp.vec3,
    gamma_ang: wp.vec3,
    pairs: BodyPairSlots,
    Gamma_BBcm_W: wp.array2d[wp.spatial_vector],
    minus_Gamma_AAcm_W: wp.array2d[wp.spatial_vector],
):
    """Store the impulse at M as seen at Bcm and (negated) at Acm.

    With f = `gamma_lin` [N·s] and τ = `gamma_ang` [N·m·s] the impulse on B
    at M,

        Γ_BBcm_W  = [f; τ + p_BcmM × f],
        -Γ_AAcm_W = [f; τ + p_BcmM × f + p_AcmBcm_W × f].
    """
    Gamma_ang = gamma_ang + wp.cross(p_BcmM, gamma_lin)
    Gamma_BBcm_W[env, slot] = wp.spatial_vector(gamma_lin, Gamma_ang)
    minus_Gamma_AAcm_W[env, slot] = wp.spatial_vector(
        gamma_lin, Gamma_ang + wp.cross(pairs.p_AcmBcm_W[env, slot], gamma_lin)
    )


__all__ = [
    "AnchorFrames",
    "anchor_frames",
    "angular_delassus_weight",
    "frame_trial_velocity",
    "frame_velocity",
    "seat_slot",
    "shift_to_M",
    "write_pair_impulse",
]
