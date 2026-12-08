"""Position integration and optional state observables after the solve.

Integration advances q_{n+1} = q_n + h N(q_n) v_{n+1} (`integrate.py`).
Reactions (`reactions.py`) reconstruct body accelerations and joint
reaction wrenches from v_{n+1}; they must run before output forward
kinematics, which reuses the dynamics scratch arrays. `joint_load.py`
computes the external load on each joint DOF from the same solve.
"""
