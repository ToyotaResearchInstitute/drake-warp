"""Compliant point contact with friction, one constraint per body pair.

Newton's collision pipeline reports contact points. All contacts between the
same two bodies A and B form a patch, which is one body-pair constraint on
V_ABcm_W (see `constraints/__init__.py`). B is always dynamic. Relative
contact velocity includes prescribed body motion. The material is stationary
in its body frame.

Notation
--------
For one contact point C of a patch, with coincident material points Ac on A
and Bc on B:

    p_BcmC_W     position of C from B's COM, in W                       [m]
    n̂            unit contact normal from A into B, in W                [-]
    v_r          v_W_AcBc_W, the velocity of Bc relative to Ac, in W  [m/s]
                 v_r = [I, 0] Φ(p_BcmC_W) V_ABcm_W
    v_N, v_T     normal and tangential parts: v_N = n̂·v_r (positive when
                 separating), v_T = v_r - v_N n̂                      [m/s]
    φ            signed distance between the surfaces at q_n, negative in
                 penetration                                            [m]
    k_s, d       Hunt–Crossley stiffness [N/m] and dissipation [s/m]
    f_e0         signed elastic force -k_s φ at q_n, negative when
                 separated                                              [N]
    v_N0, v_T0   v_N and |v_T| at the input velocity v_n               [m/s]

Normal impulse (lagged Hunt–Crossley, ICF):

    γ_N(v_N) = h (f_e0 - h k_s v_N)₊ (1 - d v_N)₊                    [N·s]

f_e0 stays signed, so a separated, approaching contact engages only if the
step closes the gap. The normal potential is ℓ_N = -∫ γ_N dv_N.

Friction. The friction bound uses the lagged normal force

    f_N0 = (f_e0)₊ (1 - d v_N0)₊                                        [N]

and a coefficient μ from the Stribeck curve at s = v_T0 / v_s:

    μ = μ_d + (μ_s - μ_d) (1 - sig(s - 10)) / (1 + sig(10)),
    sig(x) = x / sqrt(1 + x²),

which decreases monotonically from the static coefficient μ_s to the dynamic
coefficient μ_d. Both coefficients are dimensionless. The stiction speed
v_s is `DrakeParams.contact_stiction_tolerance` [m/s].
With the regularization R_t = σ w [1/kg], where σ is
`DrakeParams.contact_sigma` and w = 2.65 (1/m_A + 1/m_B) is ICF's
inverse-mass heuristic (not an exact Delassus operator), the friction
potential is

    u_s = max(v_s, μ R_t h f_N0)                                      [m/s]
    ℓ_T = μ h f_N0 (sqrt(|v_T|² + u_s²) - u_s),
    γ_T = -μ h f_N0 v_T / sqrt(|v_T|² + u_s²).

Per contact, γ = γ_T + γ_N n̂ is the impulse on Bc from A, in W [N·s]. A
patch sums its contacts' potentials and shifts each γ and its 3x3 Hessian
from C to Bcm with Φ(p_BcmC_W).

Materials are stored per contact and combined with Drake's rules
(`material.py`). Newton's `shape_material_kd` is not Hunt–Crossley
dissipation and is unused.
"""
