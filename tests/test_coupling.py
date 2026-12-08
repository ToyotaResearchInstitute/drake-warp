"""Exercise SolverDrake through Newton's coupled solver entry points."""

import unittest

import newton
import numpy as np
import warp as wp
from newton.solvers.experimental.coupled import SolverCoupled, SolverCoupledADMM

from drake_warp import SolverDrake


class TestDrakeCoupling(unittest.TestCase):
    def setUp(self):
        self.builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        self.bodies = []
        self.entries = []
        for name, x in (("left", 0.0), ("right", 1.0)):
            body = self.builder.add_link(
                xform=wp.transform(wp.vec3(x, 0.0, 0.0), wp.quat_identity()),
                mass=1.0,
                inertia=wp.mat33(np.eye(3)),
            )
            joint = self.builder.add_joint_free(child=body)
            self.builder.add_articulation([joint])
            self.bodies.append(body)
            self.entries.append(
                SolverCoupled.Entry(
                    name=name, solver=SolverDrake, bodies=[body], joints=[joint]
                )
            )

    def test_coupled_step_routes_body_force(self):
        model = self.builder.finalize(device="cpu")
        solver = SolverCoupled(model, self.entries)
        state_in, state_out = model.state(), model.state()
        state_in.body_f.assign(
            np.array([[0, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0]], dtype=np.float32)
        )

        solver.step(state_in, state_out, None, None, 0.01)

        np.testing.assert_allclose(
            state_out.body_qd.numpy(),
            [[0, 0, 0, 0, 0, 0], [0.02, 0, 0, 0, 0, 0]],
            atol=1e-6,
        )

    def test_admm_exchanges_momentum_across_joint(self):
        # The coupler owns this joint. Each Drake entry owns its FREE root.
        self.builder.add_joint_ball(parent=self.bodies[0], child=self.bodies[1])
        model = self.builder.finalize(device="cpu")
        solver = SolverCoupledADMM(
            model,
            self.entries,
            SolverCoupledADMM.Config(
                iterations=2, joint_proximal_bodies=False, baumgarte=0.1
            ),
        )
        state_in, state_out = model.state(), model.state()
        newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)

        solver.step(state_in, state_out, None, None, 0.01)

        # The initially separated joint anchors move toward one another.
        velocity = state_out.body_qd.numpy()[:, :3]
        self.assertGreater(velocity[0, 0], 0.0)
        self.assertLess(velocity[1, 0], 0.0)
        np.testing.assert_allclose(velocity.sum(axis=0), 0.0, atol=1e-6)

    def test_articulated_endpoint_restart(self):
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        link = builder.add_link(mass=2.0, inertia=wp.mat33(np.eye(3)))
        joint = builder.add_joint_revolute(parent=-1, child=link)
        builder.add_articulation([joint])
        model = builder.finalize(device="cpu")
        solver = SolverDrake(model)
        solver.coupling_notify_iteration_restarts(True)
        state, out = model.state(), model.state()
        solver.step(state, out, None, None, 0.01)
        model.joint_X_p.fill_(
            wp.transform(wp.vec3(0.01, 0.0, 0.0), wp.quat_identity())
        )
        solver.step(state, out, None, None, 0.01)
        velocity = out.body_qd.numpy()
        self.assertAlmostEqual(velocity[0, 0], 1.0)
        solver.coupling_notify_input_state_update(
            state, newton.StateFlags.JOINT_QD, iteration_restart=True, dt=0.01
        )
        solver.step(state, out, None, None, 0.01)
        np.testing.assert_allclose(out.body_qd.numpy(), velocity)

        mass = wp.zeros(1, device=model.device)
        solver.coupling_eval_effective_mass(
            wp.array(
                [int(solver.EndpointKind.BODY)], dtype=int, device=model.device
            ),
            wp.array([link], dtype=int, device=model.device),
            wp.zeros(1, dtype=wp.vec3, device=model.device),
            mass,
        )
        self.assertEqual(mass.numpy()[0], 2.0)
