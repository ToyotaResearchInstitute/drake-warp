"""Forward kinematics, mass matrix, Jacobians, and r for tree articulations.

`FreeMotion` runs three passes over the trimmed tree (loop-closing joints
excluded) at the input state:

1. Recursive Newton–Euler with zero joint acceleration (`kernels_id.py`):
   body poses, COM velocities V_WBcm_W and bias accelerations root to tip,
   then the generalized force τ tip to root.
2. Composite rigid bodies (`kernels_crb.py`): the per-articulation blocks
   of M.
3. Body Jacobians J_B (`kernels_jacobian.py`), on demand.

It then forms r = (M + diag(armature)) v_n + h τ. Adding h·diag(damping)
to form A is done by `dynamics/matrix.py`.
"""

from drake_warp.dynamics.free_motion.motion import FreeMotion

__all__ = ["FreeMotion"]
