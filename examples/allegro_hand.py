"""Allegro hands flail at random around a cube.

The Allegro hand and cube come from `newton-assets`. Each finger joint
tracks a smooth random target about a curled pose, so the fingers knock the
cube about without grasping it. The palm faces up, tipped so the cube rests
in the corner between the curled fingers and the thumb. A cube that falls
out of its hand is dropped back in.

Run with:
    uv run examples/allegro_hand.py --headless --test [--world-count 4]

Headless runs print timing at the end.
"""

import newton
import newton.examples
import newton.utils
import numpy as np
import warp as wp
from frame_timer import FrameTimer

from drake_warp import SolverDrake

ASSET = "wonik_allegro"
MODEL_FILE = "usd/allegro_left_hand_with_cube.usda"

# Finger drives, per joint [N·m/rad], [N·m·s/rad], and [kg·m²].
FINGER_KE = 150.0
FINGER_KD = 5.0
FINGER_ARMATURE = 1.0e-2
# Mean finger pose [rad] and the amplitude of the motion about it [rad], by
# joint number within a finger: the spread, then three flexions.
CAGE_Q = (0.0, 0.9, 0.9, 0.9)
THUMB_CAGE_Q = (1.2, 0.3, 0.6, 0.6)
AMPLITUDE = (0.2, 0.4, 0.4, 0.4)
FREQUENCY = (0.5, 2.0)  # range of the motion's frequencies [Hz]
SEED = 0

# Hand rotation about the world x and y axes, through the palm origin. It
# tips the fingertips and the thumb side of the palm down [rad].
HAND_TILT = (0.5, -0.5)
# Cube start in the palm frame: x toward the fingertips, z out of the palm.
CUBE_IN_PALM = (0.01, 0.0, 0.06)  # [m]
SPAWN_LIFT = 0.03  # respawned cubes drop from this high above the start [m]
DROPPED = 0.15  # a cube this far from its spawn point has dropped [m]
CONTACT_GAP = 0.01  # [m]
WORLD_SPACING = 0.4  # display-only pitch between worlds [m]


@wp.kernel(enable_backward=False)
def _flail(
    seed: int,
    clock: wp.array[wp.float32],
    finger_coord: wp.array[wp.int32],
    cage_q: wp.array[wp.float32],
    amplitude: wp.array[wp.float32],
    frequency_low: float,
    frequency_high: float,
    target_q: wp.array2d[wp.float32],
):
    """Move each finger target smoothly and at random about `cage_q`.

    Thread (w, i) handles finger joint i of world w, at coordinate
    `finger_coord[i]` of `target_q` viewed per world. The target is
    `cage_q + amplitude·(sin(2π f₁ t + φ₁) + sin(2π f₂ t + φ₂))/2` at time
    t = `clock[0]` [s], with frequencies and phases drawn once per (w, i).
    """
    w, i = wp.tid()
    rng = wp.rand_init(seed, w * finger_coord.shape[0] + i)
    t = clock[0]
    s = float(0.0)
    for _ in range(2):
        f = wp.randf(rng, frequency_low, frequency_high)
        phase = wp.randf(rng, 0.0, 2.0 * wp.pi)
        s += 0.5 * wp.sin(2.0 * wp.pi * f * t + phase)
    target_q[w, finger_coord[i]] = cage_q[i] + amplitude[i] * s


@wp.kernel(enable_backward=False)
def _tick(dt: float, clock: wp.array[wp.float32]):
    clock[0] = clock[0] + dt


@wp.kernel(enable_backward=False)
def _respawn_dropped(
    cube_body: int,
    cube_coord: int,
    cube_dof: int,
    cube_articulation: int,
    articulations_per_world: int,
    spawn_q: wp.array[wp.float32],
    dropped_distance: float,
    body_q: wp.array2d[wp.transform],
    joint_q: wp.array2d[wp.float32],
    joint_qd: wp.array2d[wp.float32],
    world_reset: wp.array[wp.bool],
    articulation_reset: wp.array[wp.bool],
    drops: wp.array[wp.int32],
):
    """Put each dropped cube back at its spawn pose, at rest.

    Thread w handles world w. `body_q`, `joint_q`, and `joint_qd` are viewed
    per world, and the cube's body, coordinates, and DOFs start at the given
    world-local indices. `spawn_q` is the cube's free-joint pose
    [p, q_xyzw]. A respawn flags the cube's world in `world_reset` and its
    articulation in `articulation_reset`, and counts in `drops`.
    """
    w = wp.tid()
    p_spawn = wp.vec3(spawn_q[0], spawn_q[1], spawn_q[2])
    p = wp.transform_get_translation(body_q[w, cube_body])
    dropped = wp.length(p - p_spawn) > dropped_distance
    world_reset[w] = dropped
    a = w * articulations_per_world + cube_articulation
    articulation_reset[a] = dropped
    if not dropped:
        return
    drops[w] = drops[w] + 1
    for i in range(7):
        joint_q[w, cube_coord + i] = spawn_q[i]
    for i in range(6):
        joint_qd[w, cube_dof + i] = 0.0


class Example:
    def __init__(self, viewer, args=None):
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = 4
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0
        self.viewer = viewer
        self.world_count = args.world_count if args else 1
        self.timer = FrameTimer(
            args, self.frame_dt, self.sim_substeps, self.world_count
        )

        hand = self._build_hand()
        tilt = wp.quat_rpy(*HAND_TILT, 0.0)
        p_palm = hand.body_q[self.palm].p
        xform = wp.transform(p_palm - wp.quat_rotate(tilt, p_palm), tilt)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        for _ in range(self.world_count):
            builder.add_world(hand, xform=xform)
        builder.add_ground_plane()
        self.model = builder.finalize()

        # Respawned cubes drop in from above where they start.
        start = self.model.joint_q.numpy()[self.cube_coord :][:7]
        start[2] += SPAWN_LIFT
        self.spawn_q = wp.array(start, dtype=wp.float32)

        self.solver = SolverDrake(self.model)
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        newton.eval_fk(
            self.model, self.model.joint_q, self.model.joint_qd, self.state_0
        )
        self.collision_pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.collision_pipeline.contacts()

        E = self.world_count
        self.clock = wp.zeros(1, dtype=wp.float32)  # [s]
        # Worlds and articulations whose cube respawned this frame. The
        # world mask has the shape [E + 1] that `SolverDrake.reset` takes;
        # the last entry, the global world, stays False.
        self.world_reset = wp.zeros(E + 1, dtype=wp.bool)
        self.articulation_reset = wp.zeros(
            self.model.articulation_count, dtype=wp.bool
        )
        self.drops = wp.zeros(E, dtype=wp.int32)
        self.cube_turn = np.zeros(E)  # total cube rotation, for checks [rad]

        self.viewer.set_model(self.model)
        self.viewer.set_world_offsets((WORLD_SPACING, WORLD_SPACING, 0.0))
        self.viewer.set_camera(wp.vec3(0.25, -0.35, 0.75), -35.0, 125.0)
        self.capture()

    def _build_hand(self) -> newton.ModelBuilder:
        """Load a hand and its cube, and set up the finger drives."""
        hand = newton.ModelBuilder(up_axis=newton.Axis.Z)
        hand.default_shape_cfg.gap = CONTACT_GAP
        hand.add_usd(
            str(newton.utils.download_asset(ASSET) / MODEL_FILE),
            enable_self_collisions=False,
            ignore_paths=[".*Dummy", ".*CollisionPlane"],
            hide_collision_shapes=True,
            load_static_visual_shapes=False,
        )

        # The cube is the last body, on the last joint, a free joint, and
        # is its own articulation.
        self.cube_body = hand.body_count - 1
        cube_joint = hand.joint_count - 1
        self.cube_coord = hand.joint_q_start[cube_joint]
        self.cube_dof = hand.joint_qd_start[cube_joint]
        self.cube_articulation = hand.articulation_count - 1
        self.articulations_per_world = hand.articulation_count

        # Square the cube up on the palm.
        self.palm = next(
            b
            for b, label in enumerate(hand.body_label)
            if label.endswith("/palm_link")
        )
        X_WP = hand.body_q[self.palm]
        X_WC = wp.transform(
            wp.transform_point(X_WP, wp.vec3(*CUBE_IN_PALM)), X_WP.q
        )
        hand.joint_q[self.cube_coord : self.cube_coord + 7] = list(X_WC)

        # Finger joints are labelled `<finger>_joint_<number>`.
        position = int(newton.JointTargetMode.POSITION)
        coords, cage, amplitude = [], [], []
        for j in range(hand.joint_count):
            if hand.joint_type[j] != newton.JointType.REVOLUTE:
                continue
            finger, _, number = (
                hand.joint_label[j].rsplit("/", 1)[-1].split("_")
            )
            number = int(number)
            q = (THUMB_CAGE_Q if finger == "thumb" else CAGE_Q)[number]
            coord, dof = hand.joint_q_start[j], hand.joint_qd_start[j]
            hand.joint_q[coord] = q
            hand.joint_target_q[coord] = q
            hand.joint_target_ke[dof] = FINGER_KE
            hand.joint_target_kd[dof] = FINGER_KD
            hand.joint_armature[dof] = FINGER_ARMATURE
            hand.joint_target_mode[dof] = position
            coords.append(coord)
            cage.append(q)
            amplitude.append(AMPLITUDE[number])
        self.finger_coord = wp.array(coords, dtype=wp.int32)
        self.cage_q = wp.array(cage, dtype=wp.float32)
        self.amplitude = wp.array(amplitude, dtype=wp.float32)
        return hand

    def capture(self):
        self.graph = None
        if wp.get_device().is_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def _control(self):
        """Respawn dropped cubes and move the finger targets."""
        E = self.world_count
        wp.launch(
            _respawn_dropped,
            dim=E,
            inputs=[
                self.cube_body,
                self.cube_coord,
                self.cube_dof,
                self.cube_articulation,
                self.articulations_per_world,
                self.spawn_q,
                DROPPED,
                self.state_0.body_q.reshape((E, -1)),
                self.state_0.joint_q.reshape((E, -1)),
                self.state_0.joint_qd.reshape((E, -1)),
                self.world_reset,
                self.articulation_reset,
                self.drops,
            ],
        )
        self.solver.reset(
            self.state_0,
            world_mask=self.world_reset,
            flags=newton.StateFlags.NONE,
        )
        newton.eval_fk(
            self.model,
            self.state_0.joint_q,
            self.state_0.joint_qd,
            self.state_0,
            mask=self.articulation_reset,
        )
        wp.launch(
            _flail,
            dim=(E, self.finger_coord.shape[0]),
            inputs=[
                SEED,
                self.clock,
                self.finger_coord,
                self.cage_q,
                self.amplitude,
                *FREQUENCY,
                self.control.joint_target_q.reshape((E, -1)),
            ],
        )
        wp.launch(_tick, dim=1, inputs=[self.frame_dt, self.clock])

    def simulate(self):
        self._control()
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
        with self.timer.physics():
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

    def test_post_step(self):
        """Accumulate how far each cube has turned."""
        body_qd = self.state_0.body_qd.numpy()
        omega = body_qd.reshape(self.world_count, -1, 6)[:, self.cube_body, 3:]
        self.cube_turn += np.linalg.norm(omega, axis=1) * self.frame_dt

    def test_final(self):
        """Cubes rarely fall out, and every one is knocked about.

        Over the default 20 s, about one hand in three drops its cube, and
        each cube turns four to seven revolutions.
        """
        drops = int(self.drops.numpy().sum())
        allowed = 1 + self.world_count // 2
        if not drops <= allowed:
            raise ValueError(f"{drops} cubes dropped, more than {allowed}")
        if not np.all(np.isfinite(self.state_0.body_q.numpy())):
            raise ValueError("the simulation diverged")
        turns = self.cube_turn / (2.0 * np.pi)
        w = int(turns.argmin())
        if not turns[w] > 2.0:
            raise ValueError(f"world {w}'s cube turned only {turns[w]:.1f} rev")

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.set_defaults(num_frames=1200)
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    example = Example(viewer, args)
    newton.examples.run(example, args)
    example.timer.print()
