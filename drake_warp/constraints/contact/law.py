"""Lagged Hunt–Crossley normal impulse γ_N(v_N) and its antiderivative.

Notation (k_s, d, f_e0, v_N, γ_N) is defined in `contact/__init__.py`.
"""

import warp as wp

wp.set_module_options({"enable_backward": False})


# Coefficient of the cubic term of the Hunt and Crossley potential.
_TWO_THIRDS = 2.0 / 3.0


@wp.func
def hc_impulse_and_derivative(
    dt: wp.float32,
    vn: wp.float32,
    fe0: wp.float32,
    k: wp.float32,
    d: wp.float32,
) -> wp.vec2:
    """Normal impulse γ_N and its slope dγ_N/dv_N.

        γ_N(v_N)  = h (f_e0 - h k_s v_N)₊ (1 - d v_N)₊               [N·s]
        dγ_N/dv_N = -h (h k_s (1 - d v_N) + d (f_e0 - h k_s v_N))     [kg]

    Both are zero where either factor is clamped. A separated contact
    (f_e0 < 0) produces an impulse only if v_N < f_e0 / (h k_s).

    Args:
        dt: Time step h [s].
        vn: Normal velocity v_N [m/s].
        fe0: Signed elastic force f_e0 [N].
        k: Stiffness k_s [N/m].
        d: Dissipation d [s/m].

    Returns:
        `vec2(γ_N, dγ_N/dv_N)`.
    """
    fe = fe0 - dt * k * vn
    if fe <= wp.float32(0.0):
        return wp.vec2(wp.float32(0.0), wp.float32(0.0))
    damping = wp.float32(1.0) - d * vn
    if damping <= wp.float32(0.0):
        return wp.vec2(wp.float32(0.0), wp.float32(0.0))
    gn = dt * fe * damping
    dgn_dvn = -dt * (k * dt * damping + d * fe)
    return wp.vec2(gn, dgn_dvn)


@wp.func
def hc_antiderivative(
    dt: wp.float32,
    vn: wp.float32,
    fe0: wp.float32,
    k: wp.float32,
    d: wp.float32,
) -> wp.float32:
    """Antiderivative -ℓ_N(v_N) of the normal impulse [J].

    With -dℓ_N/dv_N = γ_N and ℓ_N(0) = 0, and the release velocity
    v_b = min(f_e0 / (h k_s), 1/d) beyond which γ_N = 0,

        -ℓ_N(v_N) = h (v f_e0 - ½ h k_s v² - ½ d f_e0 v² + ⅓ d h k_s v³),
        v = min(v_N, v_b).

    The `1e-20` guards keep v_b finite as k_s or d tends to zero. Arguments
    are as in `hc_impulse_and_derivative`.
    """
    vd = wp.float32(1.0) / (d + wp.float32(1.0e-20))
    vx = fe0 / dt / (k + wp.float32(1.0e-20))
    v_hat = wp.min(vx, vd)
    v = wp.min(vn, v_hat)
    df = -dt * k * v
    return dt * (
        v * (fe0 + wp.float32(0.5) * df)
        - d * v * v / wp.float32(2.0) * (fe0 + wp.float32(_TWO_THIRDS) * df)
    )
