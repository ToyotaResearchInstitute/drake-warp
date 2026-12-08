"""Theo Jansen's Strandbeest walking down a gentle hill.

Adapted from Drake's `examples/multibody/strandbeest`. Twelve Jansen legs hang
off one crossbar, held together by 36 BALL loop closures. There is no motor:
gravity on the slope turns the crank through the stance legs.

`SchemaResolverPhysx` reads the initial joint angles that close the loops
at zero crank angle.

Run headlessly with:
    uv run --extra examples python examples/strandbeest.py \
        --viewer null --num-frames 600 --test [--world-count 4]
"""

import os

import newton
import newton.examples
import numpy as np
import warp as wp
from newton.usd import SchemaResolverNewton, SchemaResolverPhysx

from drake_warp import DrakeParams, SolverDrake

SLOPE = 0.06  # ground pitch about y, descending toward +x [rad]
MU_STATIC = 1.0  # ground friction; the feet carry the same value [-]
MU_DYNAMIC_RATIO = 0.6  # Drake's mu_dynamic / mu_static [-]
FOOT_CLEARANCE = 2.0e-3  # gap under the lowest foot at t = 0 [m]
WORLD_SPACING = 2.5  # between neighbouring machines, across the slope [m]


class Example:
    def __init__(self, viewer, args=None):
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = 4
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0
        self.viewer = viewer
        self.world_count = args.world_count if args else 1

        beest = newton.ModelBuilder(up_axis=newton.Axis.Z)
        paths = beest.add_usd(
            os.path.join(
                os.path.dirname(__file__), "assets", "strandbeest.usda"
            ),
            schema_resolvers=[SchemaResolverNewton(), SchemaResolverPhysx()],
        )
        self.crossbar = paths["path_body_map"]["/strandbeest/crossbar"]
        crank = paths["path_joint_map"][
            "/strandbeest/joints/joint_crossbar_crank"
        ]
        self.closures = [
            (
                beest.joint_parent[j],
                wp.vec3(*beest.joint_X_p[j].p),
                beest.joint_child[j],
                wp.vec3(*beest.joint_X_c[j].p),
            )
            for j in range(beest.joint_count)
            if beest.joint_type[j] == newton.JointType.BALL
        ]

        # Height of the crossbar above its lowest foot sphere.
        stance = -min(
            wp.transform_point(
                beest.body_q[beest.shape_body[s]], beest.shape_transform[s].p
            )[2]
            - beest.shape_scale[s][0]
            for s in range(beest.shape_count)
            if beest.shape_flags[s] & int(newton.ShapeFlags.COLLIDE_SHAPES)
        )

        # Stand each machine square on the hill, spread across the slope.
        # The hill is shared, so it is added outside every world.
        self.downhill = np.array([np.cos(SLOPE), 0.0, -np.sin(SLOPE)])
        normal = np.array([np.sin(SLOPE), 0.0, np.cos(SLOPE)])
        tilt = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), SLOPE)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        for world in range(self.world_count):
            y = (world - 0.5 * (self.world_count - 1)) * WORLD_SPACING
            p = (stance + FOOT_CLEARANCE) * normal + np.array([0.0, y, 0.0])
            builder.add_world(beest, xform=wp.transform(wp.vec3(*p), tilt))
        builder.add_shape_box(
            body=-1,
            xform=wp.transform(wp.vec3(*(65.0 * self.downhill - normal)), tilt),
            hx=85.0,
            hy=max(30.0, 0.5 * self.world_count * WORLD_SPACING + 2.0),
            hz=1.0,
            cfg=newton.ModelBuilder.ShapeConfig(mu=MU_STATIC),
        )
        self.model = builder.finalize()
        self.crank_coord = int(self.model.joint_q_start.numpy()[crank])
        self.bodies_per_world = beest.body_count

        self.solver = SolverDrake(
            self.model,
            config=DrakeParams(contact_mu_dynamic_ratio=MU_DYNAMIC_RATIO),
        )
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        newton.eval_fk(
            self.model, self.model.joint_q, self.model.joint_qd, self.state_0
        )
        self.collision_pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.collision_pipeline.contacts()

        self.start = self._crossbar_position()
        self.last_crank = self._crank_angle()
        self.crank_turn = 0.0
        self.worst_gap = 0.0

        self.viewer.set_model(self.model)
        # The worlds are already laid out on the hill; don't offset them.
        self.viewer.set_world_offsets((0.0, 0.0, 0.0))
        standoff = 0.5 * (self.world_count - 1) * WORLD_SPACING + 6.0
        self.viewer.set_camera(wp.vec3(2.0, -standoff, 1.5), -10.0, 90.0)
        self.capture()

    def capture(self):
        self.graph = None
        if wp.get_device().is_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def simulate(self):
        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)
            self.collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.step(
                self.state_0,
                self.state_1,
                self.control,
                self.contacts,
                self.sim_dt,
            )
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.simulate()
        self.sim_time += self.frame_dt

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.state_0)
        self.viewer.end_frame()

    def _crossbar_position(self) -> np.ndarray:
        """Each world's crossbar origin, shape [world_count, 3] [m]."""
        body_q = self.state_0.body_q.numpy()
        return body_q[self.crossbar :: self.bodies_per_world, :3].copy()

    def _crank_angle(self) -> np.ndarray:
        """Each world's crank coordinate, shape [world_count] [rad]."""
        joint_q = self.state_0.joint_q.numpy()
        return joint_q.reshape(self.world_count, -1)[:, self.crank_coord].copy()

    def test_post_step(self):
        """Track the worst loop-closure gap and the total crank rotation."""
        X_WB = [wp.transform(*x) for x in self.state_0.body_q.numpy()]
        for world in range(self.world_count):
            base = world * self.bodies_per_world
            for a, p_A, b, p_B in self.closures:
                gap = wp.transform_point(
                    X_WB[base + a], p_A
                ) - wp.transform_point(X_WB[base + b], p_B)
                self.worst_gap = max(self.worst_gap, float(wp.length(gap)))
        crank = self._crank_angle()
        step = crank - self.last_crank
        self.crank_turn += np.abs((step + np.pi) % (2.0 * np.pi) - np.pi)
        self.last_crank = crank

    def test_final(self):
        """The loops held and every machine walked downhill, crank turning."""
        # Near-rigid closures drift under load; at 4 substeps the worst gap
        # is about 0.16 mm over 10 s.
        if not self.worst_gap < 5.0e-4:
            raise ValueError(f"a loop closure opened by {self.worst_gap:.2e} m")
        travelled = (self._crossbar_position() - self.start) @ self.downhill
        if not travelled.min() > 0.5:
            raise ValueError(f"only travelled {travelled.min():.3f} m downhill")
        if not self.crank_turn.min() > 2.0 * np.pi:
            raise ValueError(
                f"crank turned {self.crank_turn.min() / (2.0 * np.pi):.2f} rev"
            )

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.set_defaults(world_count=1)
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    newton.examples.run(Example(viewer, args), args)
