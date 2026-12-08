"""Articulated-body dynamics: the momentum operator A, input r, and Jacobians.

Each step, at the frozen input configuration q_n, this package computes

    A = M + diag(armature) + h·diag(damping)
    r = A v_n - h k = (M + diag(armature)) v_n + h τ
    J_B                   per body B, the 6 x nv map from v to V_WBcm_W

with M, τ and k as defined in the top-level package docstring. It forms no
free-motion velocity and performs no linear solve; the convex solve owns the
Hessian H.

Notation
--------
Within dynamics, a tree joint connects parent body P to child body B. Its
mobilizer frames follow Drake: F is fixed on P (`joint_X_p` = X_PF) and the
outboard frame M is fixed on B (`joint_X_c` = X_BM); Mo is M's origin. As a
subscript, M names this frame, never the mass matrix.

    s_i        motion-subspace column of DOF i, the 6-vector V_PBcm_W per
               unit v_i (`joint_S_s[i]`). Columns of J_B are the s_i of B's
               supporting DOFs, shifted to Bcm.
    A_XY_E     spatial acceleration of Y measured in X, expressed in E
               [m/s²; rad/s²]. Standalone A denotes the momentum operator.
    M_BBcm_W   6x6 spatial inertia of body B about Bcm, in W:
               [[m_B I, 0], [0, I_BBcm_W]] with mass m_B and rotational
               inertia I_BBcm_W.
    F_B        net spatial force on body B about Bcm, in W [N; N·m].

All spatial vectors in this package are [linear; angular], referenced at the
body COM and expressed in W, matching Newton's `body_qd`.
"""
