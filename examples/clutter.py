"""Drop 40 spheres and boxes into a bin.

Adapted from the clutter example in https://arxiv.org/abs/2312.03908 (Section
XII-A). Four columns of 10 objects, alternating 10 cm diameter spheres and 10 cm
cubes, fall into an open 80 x 80 x 80 cm box.

Run headlessly with:
    uv run --extra examples python examples/clutter.py \
        --viewer null --num-frames 200 --test
"""

import newton
import newton.examples
import numpy as np
import warp as wp

from drake_warp import DrakeParams, SolverDrake

# From the ICF paper.
OBJECT_COUNT_PER_COLUMN = 10
SPHERE_RADIUS = 0.05  # [m]
BOX_HALF = 0.05  # cube half-extent [m]
DENSITY = 1000.0  # water [kg/m^3]
MU = 1.0  # all surfaces [-]
BIN_HALF = 0.4  # interior half-extent of the 80 cm box [m]

WALL_HALF_THICKNESS = 0.025  # [m]
WALL_OPACITY = 0.3  # display only, so the pile shows through [-]
COLUMN_OFFSET = 0.2  # column centres at (±offset, ±offset) [m]
FIRST_HEIGHT = 0.15  # centre height of each column's lowest object [m]
SPACING = 0.15  # vertical pitch between objects in a column [m]
JITTER = 0.01  # bound on random lateral offsets [m]
GAP = 0.01  # contact detection gap [m]
SEED = 0


class Example:
    def __init__(self, viewer, args=None):
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = 2
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0
        self.viewer = viewer

        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        builder.default_shape_cfg.mu = MU
        builder.default_shape_cfg.density = DENSITY
        builder.rigid_gap = GAP
        self._add_bin(builder)

        rng = np.random.default_rng(SEED)
        columns = [
            (sx * COLUMN_OFFSET, sy * COLUMN_OFFSET)
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
        ]
        for c, (x, y) in enumerate(columns):
            for i in range(OBJECT_COUNT_PER_COLUMN):
                dx, dy = rng.uniform(-JITTER, JITTER, size=2)
                axis = rng.normal(size=3)
                angle = rng.uniform(0.0, 2.0 * np.pi)
                xform = wp.transform(
                    wp.vec3(x + dx, y + dy, FIRST_HEIGHT + i * SPACING),
                    wp.quat_from_axis_angle(
                        wp.normalize(wp.vec3(*axis)), float(angle)
                    ),
                )
                body = builder.add_body(xform=xform, label=f"object_{c}_{i}")
                # Alternate shapes in a checkerboard: column c sits at grid
                # cell (c // 2, c % 2), so neighbouring columns are offset.
                if (c // 2 + c % 2 + i) % 2 == 0:
                    builder.add_shape_sphere(
                        body,
                        radius=SPHERE_RADIUS,
                        color=wp.vec3(0.25, 0.45, 0.85),
                    )
                else:
                    builder.add_shape_box(
                        body,
                        hx=BOX_HALF,
                        hy=BOX_HALF,
                        hz=BOX_HALF,
                        color=wp.vec3(0.85, 0.45, 0.25),
                    )
        self.model = builder.finalize()

        self.solver = SolverDrake(self.model, config=DrakeParams())
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        newton.eval_fk(
            self.model, self.model.joint_q, self.model.joint_qd, self.state_0
        )
        self.collision_pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.collision_pipeline.contacts()

        self.viewer.set_model(self.model)
        self.viewer.set_camera(wp.vec3(0.0, -2.2, 1.4), -25.0, 90.0)
        self.capture()

    @staticmethod
    def _add_bin(builder):
        """Add the floor and four walls of the open box as static shapes."""
        builder.add_ground_plane()
        h = BIN_HALF + WALL_HALF_THICKNESS
        wall = dict(
            body=-1,
            hz=BIN_HALF,
            color=wp.vec3(0.6, 0.6, 0.6),
            opacity=WALL_OPACITY,
        )
        for sign in (-1.0, 1.0):
            builder.add_shape_box(
                xform=wp.transform(
                    wp.vec3(sign * h, 0.0, BIN_HALF), wp.quat_identity()
                ),
                hx=WALL_HALF_THICKNESS,
                hy=BIN_HALF + 2.0 * WALL_HALF_THICKNESS,
                **wall,
            )
            builder.add_shape_box(
                xform=wp.transform(
                    wp.vec3(0.0, sign * h, BIN_HALF), wp.quat_identity()
                ),
                hx=BIN_HALF,
                hy=WALL_HALF_THICKNESS,
                **wall,
            )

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

    def test_final(self):
        """Every object settled inside the bin, above the floor.

        Spheres may keep rolling without along the floor, so only vertical
        motion must stop and horizontal speeds must be small.
        """
        body_q = self.state_0.body_q.numpy()
        body_qd = self.state_0.body_qd.numpy()
        p = body_q[:, :3]
        # Allow the default contact stiffness's penetration under the pile.
        slack = 5.0e-3
        inside = np.abs(p[:, :2]).max() + SPHERE_RADIUS
        if not inside < BIN_HALF + slack:
            raise ValueError(f"an object left the bin ({inside:.3f} m)")
        lowest = p[:, 2].min() - max(SPHERE_RADIUS, BOX_HALF)
        if not lowest > -slack:
            raise ValueError(f"an object sank {-lowest:.4f} m into the floor")
        sinking = np.abs(body_qd[:, 2]).max()
        if not sinking < 0.01:
            raise ValueError(f"pile still settling at {sinking:.3f} m/s")
        speed = np.linalg.norm(body_qd[:, :3], axis=1).max()
        if not speed < 0.1:
            raise ValueError(f"an object still moving at {speed:.3f} m/s")

    @staticmethod
    def create_parser():
        return newton.examples.create_parser()


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    newton.examples.run(Example(viewer, args), args)
