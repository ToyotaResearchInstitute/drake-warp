"""Unitree G1 humanoids walk at random under a pretrained policy.

The G1 model and its locomotion policy come from `newton-assets`. The policy
was trained in MuJoCo Warp. It reads the base velocity, the gravity
direction, a velocity command, the joint positions and velocities, and its
last action, and returns joint position targets at 50 Hz for PD drives.

Each robot starts facing a random way and every few seconds draws a new
forward, lateral, and turning velocity command. A robot that falls is stood
back up where it lies. The commands, the policy, and the recovery run on the
device for all worlds at once, captured in the same CUDA graph as the
physics.

Run with:
    uv run examples/g1_locomotion.py --headless --test [--world-count 4]

Headless runs print timing at the end.
"""

import newton
import newton.examples
import newton.utils
import numpy as np
import warp as wp
import yaml
from frame_timer import FrameTimer
from warp_nn.runtime import OnnxRuntime

from drake_warp import SolverDrake

ASSET = "unitree_g1"
MODEL_FILE = "usd/g1_isaac.usd"
POLICY_FILE = "rl_policies/mjw_g1_29DOF.onnx"
CONFIG_FILE = "rl_policies/g1_29dof.yaml"

BASE_HEIGHT = 0.76  # pelvis height when standing up [m]
MU = 0.75  # friction of the feet and the ground [-]

# Velocity commands, drawn uniformly per world: forward [m/s], lateral
# [m/s], and turning [rad/s] in the pelvis frame, each held for a time drawn
# from COMMAND_HOLD [s].
COMMAND_LOW = (-0.3, -0.3, -0.5)
COMMAND_HIGH = (0.8, 0.3, 0.5)
COMMAND_HOLD = (2.0, 5.0)
SEED = 0

# A robot has fallen once its pelvis is below FALLEN_HEIGHT [m] or its
# pelvis z axis has tipped more than 60° from vertical.
FALLEN_HEIGHT = 0.5
FALLEN_UPRIGHTNESS = 0.5  # cosine of the tip angle [-]

WORLD_SPACING = 3.0  # display-only pitch between worlds [m]


@wp.kernel(enable_backward=False)
def _draw_commands(
    seed: int,
    frame_dt: float,
    command_low: wp.vec3,
    command_high: wp.vec3,
    hold_low: float,
    hold_high: float,
    draws: wp.array[wp.int32],
    hold: wp.array[wp.float32],
    command: wp.array[wp.vec3],
):
    """Count down each world's command and draw a new one when it expires.

    Thread w handles world w. `hold` is the time left on the command [s],
    and `draws` counts the world's draws so that each draw is fresh.
    """
    w = wp.tid()
    hold[w] = hold[w] - frame_dt
    if hold[w] > 0.0:
        return
    rng = wp.rand_init(seed, w * 65536 + draws[w])
    draws[w] = draws[w] + 1
    command[w] = wp.vec3(
        wp.randf(rng, command_low[0], command_high[0]),
        wp.randf(rng, command_low[1], command_high[1]),
        wp.randf(rng, command_low[2], command_high[2]),
    )
    hold[w] = wp.randf(rng, hold_low, hold_high)


@wp.kernel(enable_backward=False)
def _stand_up_fallen(
    default_q: wp.array[wp.float32],
    base_height: float,
    fallen_height: float,
    fallen_uprightness: float,
    joint_q: wp.array2d[wp.float32],
    joint_qd: wp.array2d[wp.float32],
    last_action: wp.array2d[wp.float32],
    fallen: wp.array[wp.bool],
    falls: wp.array[wp.int32],
):
    """Stand each fallen robot up where it lies, facing the same way.

    Thread w handles world w. `joint_q` and `joint_qd` are viewed per world,
    shapes [E, 7 + n] and [E, 6 + n], with the floating base first. A fallen
    robot returns to `default_q` at rest, keeping its position across the
    ground and its heading, and its last action is cleared. `fallen` marks
    the worlds reset this frame, and `falls` counts each world's falls.
    """
    w = wp.tid()
    q_WB = wp.quat(joint_q[w, 3], joint_q[w, 4], joint_q[w, 5], joint_q[w, 6])
    up = wp.quat_rotate(q_WB, wp.vec3(0.0, 0.0, 1.0))
    down = joint_q[w, 2] < fallen_height or up[2] < fallen_uprightness
    fallen[w] = down
    if not down:
        return
    falls[w] = falls[w] + 1

    forward = wp.quat_rotate(q_WB, wp.vec3(1.0, 0.0, 0.0))
    yaw = wp.atan2(forward[1], forward[0])
    q_heading = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), yaw)
    joint_q[w, 2] = base_height
    for i in range(4):
        joint_q[w, 3 + i] = q_heading[i]
    for i in range(default_q.shape[0]):
        joint_q[w, 7 + i] = default_q[i]
    for i in range(joint_qd.shape[1]):
        joint_qd[w, i] = 0.0
    for i in range(last_action.shape[1]):
        last_action[w, i] = 0.0


@wp.kernel(enable_backward=False)
def _observe(
    joint_q: wp.array2d[wp.float32],
    joint_qd: wp.array2d[wp.float32],
    default_q: wp.array[wp.float32],
    command: wp.array[wp.vec3],
    last_action: wp.array2d[wp.float32],
    obs: wp.array2d[wp.float32],
):
    """Assemble each world's policy observation.

    Thread w handles world w, with `joint_q` and `joint_qd` viewed per world
    as in `_stand_up_fallen`. The observation, shape [E, 12 + 3n], holds the
    pelvis COM velocity, angular velocity, and gravity direction in the
    pelvis frame, the command, the joint offsets from `default_q`, the joint
    velocities, and the last action.
    """
    w = wp.tid()
    q_WB = wp.quat(joint_q[w, 3], joint_q[w, 4], joint_q[w, 5], joint_q[w, 6])
    v_B = wp.quat_rotate_inv(
        q_WB, wp.vec3(joint_qd[w, 0], joint_qd[w, 1], joint_qd[w, 2])
    )
    w_B = wp.quat_rotate_inv(
        q_WB, wp.vec3(joint_qd[w, 3], joint_qd[w, 4], joint_qd[w, 5])
    )
    down_B = wp.quat_rotate_inv(q_WB, wp.vec3(0.0, 0.0, -1.0))
    for i in range(3):
        obs[w, i] = v_B[i]
        obs[w, 3 + i] = w_B[i]
        obs[w, 6 + i] = down_B[i]
        obs[w, 9 + i] = command[w][i]
    n = default_q.shape[0]
    for i in range(n):
        obs[w, 12 + i] = joint_q[w, 7 + i] - default_q[i]
        obs[w, 12 + n + i] = joint_qd[w, 6 + i]
        obs[w, 12 + 2 * n + i] = last_action[w, i]


@wp.kernel(enable_backward=False)
def _act(
    action: wp.array2d[wp.float32],
    default_q: wp.array[wp.float32],
    action_scale: float,
    target_q: wp.array2d[wp.float32],
    last_action: wp.array2d[wp.float32],
):
    """Set the joint targets `default_q + action_scale·action`.

    Thread (w, i) handles joint i of world w. `target_q` is viewed per world,
    shape [E, 7 + n]; the floating base takes no target. The action is kept
    for the next observation.
    """
    w, i = wp.tid()
    a = action[w, i]
    target_q[w, 7 + i] = default_q[i] + action_scale * a
    last_action[w, i] = a


class Example:
    def __init__(self, viewer, args=None):
        self.fps = 50  # the policy rate
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = 4
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0
        self.viewer = viewer
        self.world_count = args.world_count if args else 1
        self.timer = FrameTimer(
            args, self.frame_dt, self.sim_substeps, self.world_count
        )

        assets = newton.utils.download_asset(ASSET)
        with open(assets / CONFIG_FILE, encoding="utf-8") as f:
            config = yaml.safe_load(f)
        robot = self._build_robot(assets / MODEL_FILE, config)
        rng = np.random.default_rng(SEED)
        up = wp.vec3(0.0, 0.0, 1.0)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        for _ in range(self.world_count):
            yaw = float(rng.uniform(-np.pi, np.pi))
            heading = wp.quat_from_axis_angle(up, yaw)
            builder.add_world(robot, xform=wp.transform(wp.vec3(), heading))
        builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=MU))
        self.model = builder.finalize()

        self.solver = SolverDrake(self.model)
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        newton.eval_fk(
            self.model, self.model.joint_q, self.model.joint_qd, self.state_0
        )
        self.collision_pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.collision_pipeline.contacts()

        self._setup_policy(assets / POLICY_FILE, config)
        self._setup_checks()

        self.viewer.set_model(self.model)
        self.viewer.set_world_offsets((WORLD_SPACING, WORLD_SPACING, 0.0))
        self.viewer.set_camera(wp.vec3(3.0, -3.0, 1.5), -15.0, 135.0)
        self.capture()

    @staticmethod
    def _build_robot(path, config) -> newton.ModelBuilder:
        """Load the G1 standing in the policy's default pose."""
        robot = newton.ModelBuilder(up_axis=newton.Axis.Z)
        robot.default_shape_cfg.mu = MU
        robot.add_usd(
            str(path),
            collapse_fixed_joints=False,
            enable_self_collisions=False,
            joint_ordering="dfs",
            hide_collision_shapes=True,
        )
        robot.approximate_meshes("convex_hull")

        # The policy's joints follow the floating base in model order.
        names = [label.rsplit("/", 1)[-1] for label in robot.joint_label[1:]]
        if names != config["mjw_joint_names"]:
            raise ValueError("the G1 model's joints differ from the policy's")
        robot.joint_q[:7] = [0.0, 0.0, BASE_HEIGHT, 0.0, 0.0, 0.0, 1.0]
        robot.joint_q[7:] = config["mjw_joint_pos"]
        robot.joint_target_q[7:] = config["mjw_joint_pos"]
        position = int(newton.JointTargetMode.POSITION)
        gains = zip(
            config["mjw_joint_stiffness"],
            config["mjw_joint_damping"],
            config["mjw_joint_armature"],
            strict=True,
        )
        for i, (ke, kd, armature) in enumerate(gains, start=6):
            robot.joint_target_ke[i] = ke
            robot.joint_target_kd[i] = kd
            robot.joint_armature[i] = armature
            robot.joint_target_mode[i] = position
        return robot

    def _setup_policy(self, path, config):
        E = self.world_count
        n = len(config["mjw_joint_names"])
        self.action_scale = float(config["action_scale"])
        self.default_q = wp.array(config["mjw_joint_pos"], dtype=wp.float32)
        self.obs = wp.zeros((E, 12 + 3 * n), dtype=wp.float32)
        self.last_action = wp.zeros((E, n), dtype=wp.float32)
        self.policy = OnnxRuntime(str(path), device=self.model.device)
        self.policy_input = self.policy.inputs[0].name
        self.policy_output = self.policy.outputs[0].name
        self.policy.prepare({self.policy_input: self.obs})

        self.command = wp.zeros(E, dtype=wp.vec3)
        self.command_hold = wp.zeros(E, dtype=wp.float32)
        self.command_draws = wp.zeros(E, dtype=wp.int32)
        # Worlds stood up this frame, shape [E + 1] as `SolverDrake.reset`
        # takes it; the last entry, the global world, stays False.
        self.fallen = wp.zeros(E + 1, dtype=wp.bool)
        self.falls = wp.zeros(E, dtype=wp.int32)

    def capture(self):
        self.graph = None
        if wp.get_device().is_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def _control(self):
        """Recover fallen robots, update commands, and run the policy."""
        E = self.world_count
        joint_q = self.state_0.joint_q.reshape((E, -1))
        joint_qd = self.state_0.joint_qd.reshape((E, -1))
        wp.launch(
            _stand_up_fallen,
            dim=E,
            inputs=[
                self.default_q,
                BASE_HEIGHT,
                FALLEN_HEIGHT,
                FALLEN_UPRIGHTNESS,
                joint_q,
                joint_qd,
                self.last_action,
                self.fallen,
                self.falls,
            ],
        )
        self.solver.reset(
            self.state_0,
            world_mask=self.fallen,
            flags=newton.StateFlags.NONE,
        )
        newton.eval_fk(
            self.model,
            self.state_0.joint_q,
            self.state_0.joint_qd,
            self.state_0,
            mask=self.fallen[:E],
        )
        wp.launch(
            _draw_commands,
            dim=E,
            inputs=[
                SEED,
                self.frame_dt,
                wp.vec3(*COMMAND_LOW),
                wp.vec3(*COMMAND_HIGH),
                *COMMAND_HOLD,
                self.command_draws,
                self.command_hold,
                self.command,
            ],
        )
        wp.launch(
            _observe,
            dim=E,
            inputs=[
                joint_q,
                joint_qd,
                self.default_q,
                self.command,
                self.last_action,
                self.obs,
            ],
        )
        action = self.policy({self.policy_input: self.obs})[self.policy_output]
        wp.launch(
            _act,
            dim=self.last_action.shape,
            inputs=[
                action,
                self.default_q,
                self.action_scale,
                self.control.joint_target_q.reshape((E, -1)),
                self.last_action,
            ],
        )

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

    # ---- Checks ------------------------------------------------------------

    def _setup_checks(self):
        E = self.world_count
        self.tracking_error = [[] for _ in range(E)]  # per frame [m/s]
        self.settled_at = np.zeros(E)  # when tracking is next scored [s]
        self.last_command = np.zeros((E, 3))

    def test_post_step(self):
        """Score each world's planar velocity against its command.

        The velocity is taken in the pelvis heading frame. Scoring pauses
        for a second after each new command and each fall.
        """
        settle = 1.0  # [s]
        E = self.world_count
        joint_q = self.state_0.joint_q.numpy().reshape(E, -1)
        joint_qd = self.state_0.joint_qd.numpy().reshape(E, -1)
        command = self.command.numpy()
        fallen = self.fallen.numpy()[:E]
        changed = np.any(command != self.last_command, axis=1) | fallen
        self.settled_at[changed] = self.sim_time + settle
        self.last_command = command
        for w in np.flatnonzero(self.sim_time >= self.settled_at):
            x, y, z, s = joint_q[w, 3:7]
            yaw = np.arctan2(2.0 * (s * z + x * y), 1.0 - 2.0 * (y * y + z * z))
            c, s = np.cos(yaw), np.sin(yaw)
            vx, vy = joint_qd[w, :2]
            v = np.array([c * vx + s * vy, -s * vx + c * vy])
            error = np.linalg.norm(v - command[w, :2])
            self.tracking_error[w].append(error)

    def test_final(self):
        """Robots rarely fall, and each one walks as commanded.

        The policy was trained in MuJoCo Warp. Under this solver about one
        robot in eight falls in 20 s, so the check allows one fall per four
        worlds, plus one. A robot that stands still has a mean error near
        0.4 m/s.
        """
        falls = int(self.falls.numpy().sum())
        allowed = 1 + self.world_count // 4
        if not falls <= allowed:
            raise ValueError(f"{falls} falls, more than {allowed}")
        for w, errors in enumerate(self.tracking_error):
            if not errors:
                raise ValueError(f"world {w} never settled on a command")
            error = float(np.mean(errors))
            if not error < 0.25:
                raise ValueError(
                    f"world {w} missed its commanded velocity by"
                    f" {error:.3f} m/s on average"
                )

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.set_defaults(num_frames=1000)
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    example = Example(viewer, args)
    newton.examples.run(example, args)
    example.timer.print()
