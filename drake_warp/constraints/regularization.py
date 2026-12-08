"""Near-rigid regularization shared by limits, couplers, and loop closures.

The potential and its parameters are defined in `constraints/__init__.py`.
"""

import warp as wp

wp.set_module_options({"enable_backward": False})


@wp.func
def near_rigid_parameters(h: wp.float32, beta: wp.float32) -> wp.vec2:
    """Return `(τ_d, R/w)`, the near-rigid time constant and scale.

    With h_e = max(h, 10⁻⁴ s):

        τ_d = β h_e / π                          [s]
        R/w = β² h_e² / (4π² h (h + τ_d))        [-]

    so a row with inverse-inertia weight w has regularization R and bias
    velocity v̂ = -g/(h + τ_d). R/w is computed as ρ²/(4(1 + ρ)) with
    ρ = τ_d/h, which avoids squaring a small h. The floor h_e bounds the
    implied spring stiffness as h shrinks.

    Args:
        h: Time step [s], h > 0.
        beta: Near-rigid stabilization β [-], β > 0.

    Returns:
        `vec2(τ_d, R/w)`.
    """
    tau_d = (beta / wp.pi) * wp.max(h, 1.0e-4)
    ratio = tau_d / h
    r_scale = 0.25 * ratio * (ratio / (1.0 + ratio))
    return wp.vec2(tau_d, r_scale)
