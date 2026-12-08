"""Spatial algebra, array helpers, and dense Cholesky kernels.

These modules do not depend on the solver model. Spatial vectors follow the
package notation (`drake_warp/__init__.py`): [linear; angular] order and
Drake monogram names. Additional symbols used here:

    ω, α         angular velocity [rad/s] and angular acceleration [rad/s²].
    A_WBp_W      spatial acceleration of point Bp of body B, measured in W,
                 expressed in W, [m/s²; rad/s²].
    F_BBp_W      spatial force (wrench) on body B at point Bp, in W [N; N·m].
    I_BBcm_E     rotational inertia of B about Bcm, expressed in E [kg·m²].
"""
