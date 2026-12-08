"""Near-rigid loop-closure constraints between two body-fixed frames.

Newton records a loop closure as a joint left out of the articulation tree.
Its two frames are P, fixed on body A (the joint's parent, `joint_X_p`), and
Q, fixed on body B (its child, `joint_X_c`). A may be the world (local index
-1). Weld, hinge, ball, universal, and distance constraints each penalize
part of the residual between P and Q with the near-rigid potential of
`constraints/__init__.py`. Tree joints are handled by `dynamics/`.

Notation
--------
Po, Qo     origins of P and Q.
M          the midpoint of Po and Qo. As a point subscript (p_BcmM_W) M is
           this point, not the mass matrix.
Am, Bm     material points of A and B that coincide with M.
V_ABm_W    the relative spatial velocity at M,
           V_ABm_W = Φ(p_BcmM_W) V_ABcm_W = [v_AmBm_W; ω_AB_W].
Π          a constant row selection; each constraint's velocity is
           v_c = Π V_ABm_W (for example Π = [I, 0] for a ball).
g          the position residual of those rows; v̂ = -g/(h + τ_d).
w, w_r     inverse-inertia approximations for translational and rotational
           rows: w = 1/m_A + 1/m_B [1/kg] and
           w_r = 3/tr(I_A) + 3/tr(I_B) [1/(kg·m²)], with I the body's
           rotational inertia about its COM. The world and bodies with no
           Jacobian columns (prescribed bodies) contribute zero; a row with
           w = 0 is inactive.
R⁻¹, R_r⁻¹ the near-rigid R⁻¹ built from w [kg] and from w_r [kg·m²].
ΔV_ABcm_W  the pair velocity of the search direction Δv
           (`delta_V_ABcm_W`), so Δv_c = J_c Δv = Π Φ(p_BcmM_W) ΔV_ABcm_W.

The impulse γ_c acts on B at M, and the same impulse with opposite sign acts
on A at M, so the pair conserves angular momentum however far P and Q have
drifted. Assembly reads the impulse and curvature about Bcm:

    Γ_BBcm_W = Φ(p_BcmM_W)ᵀ Πᵀ γ_c,
    G = Φ(p_BcmM_W)ᵀ Πᵀ G_c Π Φ(p_BcmM_W) = [[G_vv, G_wvᵀ], [G_wv, G_ww]],

with linear-linear block G_vv [kg], angular-linear block G_wv [kg·m] and
angular-angular block G_ww [kg·m²]. Below, [p]× is the cross-product matrix
of p = p_BcmM_W.

Each constraint's line-search link returns (dℓ/dα, d²ℓ/dα², ℓ) at v + αΔv.
Since every ℓ_c here is piecewise quadratic in v_c,

    dℓ_c/dα = -γ_cᵀ Δv_c,     d²ℓ_c/dα² = Δv_cᵀ G_c Δv_c.
"""

from drake_warp.constraints.holonomic.ball import BallConstraint, BallData
from drake_warp.constraints.holonomic.base import HolonomicConstraint
from drake_warp.constraints.holonomic.distance import (
    DistanceConstraint,
    DistanceData,
)
from drake_warp.constraints.holonomic.hinge import HingeConstraint, HingeData
from drake_warp.constraints.holonomic.universal import (
    UniversalConstraint,
    UniversalData,
)
from drake_warp.constraints.holonomic.weld import WeldConstraint, WeldData

__all__ = [
    "BallConstraint",
    "BallData",
    "DistanceConstraint",
    "DistanceData",
    "HingeConstraint",
    "HingeData",
    "HolonomicConstraint",
    "UniversalConstraint",
    "UniversalData",
    "WeldConstraint",
    "WeldData",
]
