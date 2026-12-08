"""DOF constraints: drives, limits, joint friction, passive springs, mimic
couplers, and fixed tendons.

A drive, limit, friction, or spring row acts on one generalized velocity,
v_c = v_i (J_c = e_i), so its G_c lands on the diagonal of H. A mimic
coupler is a two-DOF clique with J_c = [1, -a] and adds a symmetric 2x2
block. A fixed tendon is a clique over its joints, J_c = [J_1 … J_W], with
passive damping and an implicit, effort-limited PD drive. Units
follow the DOF's joint type: for a prismatic DOF v_c is [m/s],
γ_c [N·s] and G_c [kg]; for a revolute DOF [rad/s], [N·m·s] and [kg·m²].
"""
