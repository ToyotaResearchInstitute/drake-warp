"""Convex constraint potentials, impulses, and curvature for the velocity solve.

Each constraint c contributes a convex potential ℓ_c(v_c) [J] on its
constraint velocity v_c = J_c v + b_c and supplies, at a given v_c,

    γ_c = -∂ℓ_c/∂v_c      impulse            [N·s or N·m·s]
    G_c = ∂²ℓ_c/∂v_c²     curvature, PSD     [kg, kg·m², or kg·m]

The solve (`solve/`) accumulates ℓ_c, the gradient term -J_cᵀ γ_c and the
Hessian term J_cᵀ G_c J_c. During a solve q is frozen, so J_c and b_c are
fixed. See the top-level package docstring for frame notation.

Constraint families
-------------------
DOF constraints (`dof/`) act on one generalized velocity, v_c = v_i, or on
a small clique of DOFs (the mimic coupler, J_c = [1, -a], and fixed
tendons, J_c = [J_1 … J_W]).

Body-pair constraints (`base.py`, `pairs.py`) act on the relative spatial
velocity of body B measured in body A, taken at B's COM:

    v_c = V_ABcm_W = V_WBcm_W - Φ(p_AcmBcm_W) V_WAcm_W,
    J_c = J_B - Φ(p_AcmBcm_W) J_A,

where J_B maps v to V_WBcm_W (plus a bias b_B for prescribed root motion).
When A is the world, J_A = 0. The impulse Γ_BBcm_W acts on B at Bcm; the
equal and opposite impulse on A, shifted to Acm, is stored negated as
-Γ_AAcm_W = Φ(p_AcmBcm_W)ᵀ Γ_BBcm_W, and assembly subtracts it. Contact and
loop closures are body-pair constraints. Each environment has S body-pair
slots, one per potential constraint; slot arrays have shape [E, S].

Near-rigid regularization
-------------------------
Limits, mimic couplers, and loop closures use a near-rigid quadratic
potential (`regularization.py`, after ICF). For a position residual g, it
penalizes the gap between v_c and the bias velocity v̂ that removes g:

    h_e = max(h, 10⁻⁴ s),      τ_d = β h_e / π                   [s]
    v̂ = -g / (h + τ_d),        R = β² h_e² / (4π² h (h + τ_d)) · w
    ℓ_c = ½ (v_c - v̂)ᵀ R⁻¹ (v_c - v̂),
    γ_c = R⁻¹ (v̂ - v_c),       G_c = R⁻¹.

β is `DrakeParams.beta` [-]. w approximates the row's inverse inertia
(Delassus diagonal), so R⁻¹ has the units of G_c: w = 1/A_ii for a DOF row,
J_c diag(A)⁻¹ J_cᵀ for a coupler, and a sum over the two bodies of 1/mass
(linear rows) or 3/trace(inertia) (angular rows of hinge and universal;
the weld uses 1/mass on all six rows) for a loop closure. A
one-sided row (a limit, v_c ≥ v̂) uses the same potential only where
v_c < v̂, and is zero otherwise. Code stores R⁻¹ as `Rinv` and v̂ as `vhat`.
"""
