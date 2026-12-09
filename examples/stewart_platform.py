"""Tilt a Stewart platform and catch a sliding block with feedback control.

The example exercises loop closures and distinct static/dynamic friction.
The controller estimates dynamic friction from block acceleration and starts
braking when its predicted stopping point reaches the target.

With ``--world-count N``, each of the N independent worlds has its own
platform and controller. Each starts its block at a slightly different position
and yaw, and draws its dynamic coefficient uniformly between ``--mu-dynamic``
and ``--mu-static``, so the slides differ. ``--mu-static`` is the same in
every world. World 0 matches the single-world run.

Run headlessly with:
    uv run --extra examples python examples/stewart_platform.py \
        --viewer null --test [--world-count 4]

The default 3600 frames give two slides each way for ``--test``. Headless runs
(``--viewer null`` or ``--headless``) print step timing at the end; the host
controller's time is reported separately from the physics.
"""

import enum
import os
from typing import NamedTuple

import newton
import newton.examples
import numpy as np
import warp as wp
from frame_timer import FrameTimer

from drake_warp import DrakeParams, SolverDrake

BLOCK = (0.08, 0.08, 0.05)  # block half-extents [m]
BLOCK_MASS = 2.0  # [kg]
GRAVITY = 9.81  # [m/s^2]

# Controller tuning. The slide slope is set by the static coefficient alone;
# the dynamic one is estimated from how the block accelerates once it slides.
# Tilt bound imposed by leg stroke [rad].
MAX_TILT = np.deg2rad(38.0)
# How far past `atan(mu_static)` the plate tilts, so the block still slides
# when the two coefficients are equal [rad].
SLIDE_MARGIN = np.deg2rad(1.0)
TILT_RATE = np.deg2rad(5.0)  # slow ramp up to the slide slope [rad/s]
# Return rate after stopping [rad/s].
LEVEL_RATE = np.deg2rad(15.0)
SLEW_RATE = np.deg2rad(90.0)  # cap on how fast the plate may tilt [rad/s]
# Angular-acceleration bound; limits normal-force transients [rad/s^2].
SLEW_ACCEL = 10.0
# Estimated first-order lag of the plate position servos [s].
PLATE_LAG = 0.05
SLIP_SPEED = 0.02  # speed across the plate that counts as breakaway [m/s]
STOP_SPEED = 0.01  # speed below which the block counts as stopped [m/s]
ESTIMATE_SPEED = (
    0.05  # speed above which the slide is used to estimate mu [m/s]
)
ESTIMATE_TIME = 0.03  # time constant of the dynamic friction estimate [s]
DWELL_TIME = 0.5  # pause on the level plate between slides [s]
TARGET = 0.4  # where to stop the block, from the plate's centre [m]
BRAKE_ACCEL = 2.0  # deceleration wanted for the stop [m/s^2]
BRAKE_TILT = np.deg2rad(20.0)  # furthest the plate may tip back to get it [rad]
HOLD_FRACTION = 0.5  # static hold limit as a fraction of atan(mu_static)

BLOCK_JITTER = 0.03  # bound on worlds' block offsets from the centre [m]
BLOCK_YAW_JITTER = np.deg2rad(15.0)  # bound on worlds' block yaw [rad]
WORLD_SPACING = 2.0  # display-only pitch between worlds' platforms [m]
SEED = 0


class Phase(enum.Enum):
    TILT = "tilt"  # ramping up until the block breaks away
    SLIDE = "slide"  # the block is moving; hold the plate still
    BRAKE = (
        "brake"  # tilt to the braking slope, and hold it until the block stops
    )
    LEVEL = "level"  # the block is stopped; bring the plate back to level


class Reading(NamedTuple):
    """Block and plate measurements for one control frame."""

    position: np.ndarray  # block origin in the plate's frame [m]
    velocity: (
        np.ndarray
    )  # block velocity across the plate, in the plate's frame [m/s]
    plate_rotation: (
        np.ndarray
    )  # plate orientation, as a world-from-plate rotation matrix
    world_velocity: np.ndarray  # block velocity in the world frame [m/s]


def _slew(
    tilt: float, rate: float, command: float, dt: float
) -> tuple[float, float]:
    """Step the tilt toward `command` within `SLEW_RATE` and `SLEW_ACCEL`.

    The discrete stopping-distance bound limits the rate near the command.
    Return the updated tilt and rate.
    """
    error = command - tilt
    step = SLEW_ACCEL * dt
    braking = (
        np.sqrt(2.0 * SLEW_ACCEL * abs(error) + 0.25 * step**2) - 0.5 * step
    )
    reach = min(SLEW_RATE, braking, abs(error) / dt)
    rate += float(
        np.clip(
            np.sign(error) * reach - rate, -SLEW_ACCEL * dt, SLEW_ACCEL * dt
        )
    )
    return tilt + rate * dt, rate


def _find(labels, suffix: str) -> int:
    """Index of the one label ending in `suffix`, as the asset names it."""
    return next(i for i, label in enumerate(labels) if label.endswith(suffix))


class LegGeometry(NamedTuple):
    """Leg anchors and the rest plate height, the same in every world."""

    base_anchor: np.ndarray  # (6, 3) base anchors in the world frame [m]
    plate_anchor: np.ndarray  # (6, 3) plate anchors in the plate frame [m]
    rest_length: np.ndarray  # (6,) assembled leg lengths [m]
    actuator_coord: np.ndarray  # (6,) actuator coordinates within a world
    plate_height: float  # plate origin height [m]


class PlateController:
    """Tilt one world's plate to send its block back and forth.

    Also records, per world, what `Example.test_final` checks.

    Args:
        mu_static: Static friction coefficient of the block on the plate.
        mu_dynamic: Dynamic friction coefficient of the block on the plate.
        frame_dt: Control period [s].
        legs: The platform's leg geometry.
    """

    def __init__(
        self,
        mu_static: float,
        mu_dynamic: float,
        frame_dt: float,
        legs: LegGeometry,
    ):
        self.mu_static = mu_static
        self.mu_dynamic = mu_dynamic
        self.slide_tilt = float(np.arctan(mu_static)) + SLIDE_MARGIN
        self.frame_dt = frame_dt
        self.legs = legs

        # `direction` is the way the block is being sent along the plate's y
        # (+1 or -1), and `tilt` the commanded slope downhill that way [rad].
        self.phase = Phase.TILT
        self.direction = 1.0
        self.tilt = 0.0
        self.tilt_rate = 0.0
        self.brake_tilt = 0.0
        self.mu_estimate = 0.0  # running estimate of the dynamic coefficient
        self.last_world_velocity = np.zeros(3)
        self.phase_timer = 0.0

        # Accumulated by `update` and `record`, asserted by `check`.
        self.breakaway_tilts = []  # plate slope when each slide started [rad]
        self.slides = []  # (start, end) of each completed slide along y [m]
        self._slide_start = 0.0
        self.max_excursion = 0.0
        self.max_slip_speed = 0.0
        self.slide_rolls = []  # plate roll over each slide's hold [rad]
        self._holding = False
        self._hold_time = 0.0
        self.brake_start_tilts = []  # commanded slope at brake start [rad]
        self._last_phase = self.phase

    def update(self, reading: Reading):
        """Update the tilt command from block position and velocity.

        TILT ramps toward atan(mu_static) + SLIDE_MARGIN. SLIDE holds that
        slope, estimates friction, and predicts the stopping point. BRAKE
        holds the braking slope until the block stops. LEVEL returns the
        plate to horizontal and reverses direction after a dwell.

        Position and velocity are expressed in the plate frame. The scalar
        v below is signed along the current slide direction [m/s].
        """
        y = float(reading.position[1])
        v = self.direction * float(reading.velocity[1])
        dt = self.frame_dt
        measured = self._measure_mu(reading)
        command = self.tilt

        if self.phase is Phase.TILT:
            command = min(self.tilt + TILT_RATE * dt, self.slide_tilt)
            if v > SLIP_SPEED:
                self.phase = Phase.SLIDE
                self.breakaway_tilts.append(self.tilt)
                # Dynamic friction is no more than static, so start there.
                self.mu_estimate = self.mu_static
                self.brake_tilt = self._brake_tilt(self.mu_estimate)

        elif self.phase is Phase.SLIDE:
            command = self.slide_tilt
            if v > ESTIMATE_SPEED:
                blend = dt / ESTIMATE_TIME
                self.mu_estimate = float(
                    np.clip(
                        self.mu_estimate
                        + blend * (measured - self.mu_estimate),
                        0.0,
                        1.0,
                    )
                )
                self.brake_tilt = self._brake_tilt(self.mu_estimate)
            if self._stopping_point(reading) >= TARGET:
                self.phase = Phase.BRAKE

        elif self.phase is Phase.BRAKE:
            command = self.brake_tilt
            if v < STOP_SPEED:
                self.phase = Phase.LEVEL
                self.phase_timer = 0.0

        elif self.phase is Phase.LEVEL:
            command = float(
                np.sign(self.tilt) * max(abs(self.tilt) - LEVEL_RATE * dt, 0.0)
            )
            if command == 0.0:
                self.phase_timer += dt
                if self.phase_timer >= DWELL_TIME:
                    self.slides.append((self._slide_start, y))
                    self._slide_start = y
                    self.phase = Phase.TILT
                    self.direction = -self.direction

        self.tilt, self.tilt_rate = _slew(
            self.tilt, self.tilt_rate, command, dt
        )

    def _brake_tilt(self, mu: float) -> float:
        """The slope at which a sliding block slows at `BRAKE_ACCEL`.

        At slope `phi` a sliding block accelerates at
        `g (sin(phi) - mu cos(phi))`, so the slope for a deceleration `a` is
        `atan(mu) - asin(a / (g sqrt(1 + mu^2)))`.
        The bounds limit the reverse tilt to an angle that supports static
        equilibrium after braking.
        """
        slope = np.arctan(mu) - np.arcsin(
            min(BRAKE_ACCEL / (GRAVITY * np.sqrt(1.0 + mu**2)), 1.0)
        )
        return float(
            max(slope, -BRAKE_TILT, -HOLD_FRACTION * np.arctan(self.mu_static))
        )

    def _stopping_point(self, reading: Reading) -> float:
        """Where the block stops if the plate starts braking this frame.

        The prediction includes slew limits, plate servo lag and Coulomb
        friction. For tangential position s, height h, slip velocity v,
        plate angular rate w and angular acceleration dw, the tangential
        acceleration a and normal force per unit mass N are

            a = g sin(slope) - mu N + w² s - dw h
            N = g cos(slope) - w² h - dw s - 2 w v.
        """
        dt, mu = self.frame_dt, self.mu_estimate
        s = self.direction * float(reading.position[1])
        h = float(reading.position[2])
        v = self.direction * float(reading.velocity[1])
        tilt, rate = self.tilt, self.tilt_rate
        slope, turn = self._plate_slope(reading), 0.0
        follow = 1.0 - np.exp(-dt / PLATE_LAG)
        for _ in range(int(10.0 / dt)):
            if v <= 0.0:
                break
            tilt, rate = _slew(tilt, rate, self.brake_tilt, dt)
            step = follow * (tilt - slope)
            slope += step
            turn, spin = step / dt, (step / dt - turn) / dt
            normal = (
                GRAVITY * np.cos(slope)
                - turn**2 * h
                - spin * s
                - 2.0 * turn * v
            )
            accel = (
                GRAVITY * np.sin(slope)
                - mu * max(normal, 0.0)
                + turn**2 * s
                - spin * h
            )
            s += v * dt + 0.5 * accel * dt * dt
            v += accel * dt
        return s

    def _plate_slope(self, reading: Reading) -> float:
        """The measured slope of the plate downhill toward `direction` [rad]."""
        # The plate normal is (0, -sin(roll), cos(roll)) for a roll about x.
        roll = float(
            np.arctan2(
                -reading.plate_rotation[1, 2], reading.plate_rotation[2, 2]
            )
        )
        return -self.direction * roll

    def _measure_mu(self, reading: Reading) -> float:
        """The friction coefficient implied by the block sliding forward.

        The contact is the only force on the block besides gravity, so the
        block's world acceleration less gravity is the contact force per unit
        mass. The ratio of its component against the slide to its component
        along the plate normal is the friction coefficient. Working in the
        world frame keeps the plate's own turning out of it: measured across
        the plate, the Euler and centripetal terms of the plate's rotation
        are as large as the friction of a slippery block.
        """
        acceleration = (
            reading.world_velocity - self.last_world_velocity
        ) / self.frame_dt
        self.last_world_velocity = reading.world_velocity
        force = acceleration + np.array([0.0, 0.0, GRAVITY])
        normal = float(force @ reading.plate_rotation[:, 2])
        along = float(force @ reading.plate_rotation[:, 1]) * self.direction
        return -along / normal if normal > 0.0 else 0.0

    def plate_pose(self) -> wp.transform:
        """The commanded plate pose: a roll about x, downhill to `direction`.

        One axis only, so the block slides along the plate's y in a straight
        line rather than a wander. A positive roll lifts the +y edge, so the
        downhill slope toward `direction` is a roll of `-direction * tilt`.
        """
        roll = -self.direction * self.tilt
        return wp.transform(
            wp.vec3(0.0, 0.0, self.legs.plate_height),
            wp.quat_rpy(roll, 0.0, 0.0),
        )

    def leg_targets(self) -> np.ndarray:
        """Inverse kinematics: the six actuator extensions that place the plate.

        Forward kinematics of a parallel mechanism needs a solve; the inverse is
        a subtraction. Each leg length is the distance between its two anchors,
        so the actuator target is how far that is from the assembled length.
        """
        pose = self.plate_pose()
        anchors = np.array(
            [
                wp.transform_point(pose, wp.vec3(*a))
                for a in self.legs.plate_anchor
            ]
        )
        return (
            np.linalg.norm(anchors - self.legs.base_anchor, axis=1)
            - self.legs.rest_length
        )

    # -- test ---------------------------------------------------------------

    def record(self, reading: Reading):
        """Record how far out and how fast the block goes across the plate."""
        self.max_excursion = max(
            self.max_excursion, float(np.linalg.norm(reading.position[:2]))
        )
        self.max_slip_speed = max(
            self.max_slip_speed, float(np.linalg.norm(reading.velocity[:2]))
        )
        # Only once the plate has settled on the slide slope: the slide starts
        # with the plate finishing its move there.
        holding = (
            self.phase is Phase.SLIDE
            and abs(self.tilt - self.slide_tilt) < 1e-6
        )
        self._hold_time = self._hold_time + self.frame_dt if holding else 0.0
        if self._hold_time > 5.0 * PLATE_LAG:
            if not self._holding:
                self.slide_rolls.append([])
            self.slide_rolls[-1].append(self._plate_slope(reading))
        self._holding = self._hold_time > 5.0 * PLATE_LAG
        if self._last_phase is Phase.SLIDE and self.phase is Phase.BRAKE:
            self.brake_start_tilts.append(self.tilt)
        self._last_phase = self.phase

    def check(self, room: float):
        """Check breakaway angles, steady slide slopes and edge clearance.

        The first slide starts from rest. Subsequent slides start after braking
        and allow a wider range of breakaway angles.

        Args:
            room: Furthest the block's centre may go from the plate's [m].

        Raises:
            ValueError: If a check fails.
        """
        if not np.isfinite(self.max_excursion) or not np.isfinite(
            self.max_slip_speed
        ):
            raise ValueError("the block's motion diverged")

        expected = np.arctan(self.mu_static)
        for i, tilt in enumerate(self.breakaway_tilts):
            below = np.deg2rad(1.0 if i == 0 else 5.0)
            if not expected - below <= tilt <= expected + np.deg2rad(2.0):
                raise ValueError(
                    f"breakaway {i} came at {np.rad2deg(tilt):.1f} deg, "
                    f"but mu_static = {self.mu_static} should hold the "
                    f"block to {np.rad2deg(expected):.1f} deg"
                )

        for i, tilt in enumerate(self.brake_start_tilts):
            if abs(tilt - self.slide_tilt) > np.deg2rad(0.1):
                raise ValueError(
                    f"slide {i} was braked from {np.rad2deg(tilt):.2f} deg, "
                    "not the slide slope "
                    f"{np.rad2deg(self.slide_tilt):.2f} deg"
                )
        for i, rolls in enumerate(self.slide_rolls):
            wobble = np.rad2deg(np.ptp(rolls))
            if wobble > 0.05:
                raise ValueError(
                    f"the plate moved {wobble:.2f} deg while holding for "
                    f"slide {i}"
                )

        if len(self.slides) < 2:
            raise ValueError(
                "expected a completed slide each way, got "
                f"{len(self.slides)}: {self.slides}"
            )
        for _, end in self.slides:
            if abs(end) < 0.5 * TARGET:
                raise ValueError(
                    f"a slide stopped at y = {end:.3f} m, short of "
                    f"+/-{0.5 * TARGET} m"
                )
        if {np.sign(end - start) for start, end in self.slides} != {-1.0, 1.0}:
            raise ValueError(
                f"the slides should alternate direction, got {self.slides}"
            )

        if self.max_excursion > room:
            raise ValueError(
                "the block slid off the plate: "
                f"{self.max_excursion:.3f} m out, room is {room:.3f} m"
            )


class Example:
    def __init__(self, viewer: newton.viewer.ViewerBase, args=None):
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = 4
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0
        self.viewer = viewer

        self.mu_static = float(getattr(args, "mu_static", 0.6)) if args else 0.6
        self.mu_dynamic = (
            float(getattr(args, "mu_dynamic", 0.3)) if args else 0.3
        )
        if not 0.0 < self.mu_dynamic <= self.mu_static:
            raise ValueError(
                "--mu-dynamic must be positive and no larger than "
                "--mu-static; "
                f"got {self.mu_dynamic} against {self.mu_static}."
            )
        # The steepest static coefficient the platform can still slide on.
        mu_static_max = float(np.tan(MAX_TILT - SLIDE_MARGIN))
        if self.mu_static > mu_static_max:
            raise ValueError(
                "--mu-static must be at most "
                f"{mu_static_max:.2f}, so the block "
                "slides on the steepest slope the platform can reach; "
                f"got {self.mu_static}."
            )

        self.world_count = args.world_count if args else 1
        self.timer = FrameTimer(
            args, self.frame_dt, self.sim_substeps, self.world_count
        )

        # One generator drawn in world order. World 0 keeps the centred,
        # unrotated block and the given coefficient of the single-world run.
        # Other worlds draw mu_dynamic from [--mu-dynamic, --mu-static].
        rng = np.random.default_rng(SEED)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverDrake.register_custom_attributes(builder)
        self.world_mu_dynamic = []  # dynamic coefficient per world [-]
        for w in range(self.world_count):
            dx, dy = rng.uniform(-BLOCK_JITTER, BLOCK_JITTER, size=2)
            yaw = rng.uniform(-BLOCK_YAW_JITTER, BLOCK_YAW_JITTER)
            mu_d = rng.uniform(self.mu_dynamic, self.mu_static)
            if w == 0:
                dx = dy = yaw = 0.0
                mu_d = self.mu_dynamic
            self.world_mu_dynamic.append(float(mu_d))
            world, self.plate, self.block = self._build_world(dx, dy, yaw)
            builder.add_world(world)
        self.model = builder.finalize()
        # Each world's shapes take its dynamic coefficient; shared shapes
        # (world -1) keep the unset value -1.
        shape_world = self.model.shape_world.numpy()
        world_mu_dynamic = np.array(self.world_mu_dynamic)
        self.model.drake.friction_dynamic.assign(
            np.where(
                shape_world >= 0, world_mu_dynamic[shape_world], -1.0
            ).astype(np.float32)
        )
        # Worlds are replicated contiguously, so world w's body b is
        # w * body_stride + b, and likewise for joint coordinates.
        self.body_stride = self.model.body_count // self.world_count
        self.coord_stride = self.model.joint_coord_count // self.world_count

        self.solver = SolverDrake(
            self.model,
            # Shape materials, for the per-shape dynamic coefficients.
            config=DrakeParams(use_shape_materials=True),
        )

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        newton.eval_fk(
            self.model, self.model.joint_q, self.model.joint_qd, self.state_0
        )

        self.collision_pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.collision_pipeline.contacts()

        self.plate_com = self.model.body_com.numpy()[self.plate].astype(
            np.float64
        )
        self.legs = self._leg_geometry()
        self.target_q = np.zeros(self.model.joint_coord_count, dtype=np.float32)
        self.controllers = [
            PlateController(self.mu_static, mu_d, self.frame_dt, self.legs)
            for mu_d in self.world_mu_dynamic
        ]

        self.viewer.set_model(self.model)
        self.viewer.set_world_offsets((WORLD_SPACING, WORLD_SPACING, 0.0))
        self.capture()

    def _build_world(self, dx: float, dy: float, yaw: float):
        """One world's platform, ground and block.

        Args:
            dx: Block offset from the plate's centre along x [m].
            dy: Block offset from the plate's centre along y [m].
            yaw: Block rotation about the plate normal [rad].

        Returns:
            The world's builder, and its plate and block body indices.
        """
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        SolverDrake.register_custom_attributes(builder)
        builder.default_shape_cfg.mu = self.mu_static
        # Shape materials combine stiffnesses in series, so equal shapes
        # give a contact at the solver's default stiffness.
        builder.default_shape_cfg.ke = 2.0 * DrakeParams().contact_stiffness
        builder.add_usd(
            os.path.join(
                os.path.dirname(__file__), "assets", "stewart_platform.usda"
            ),
            # The legs interpenetrate by design, so the mechanism's only real
            # contact is the block on the plate.
            enable_self_collisions=False,
            # The base is welded to the world by a FIXED joint. Collapsing it
            # would drop the body the six leg joints hang off.
            collapse_fixed_joints=False,
        )
        builder.add_ground_plane()

        plate = _find(builder.body_label, "platform")
        plate_top = float(
            builder.body_q[plate].p[2]
        ) + self._plate_half_thickness(builder)

        block = builder.add_body(
            xform=wp.transform(
                wp.vec3(dx, dy, plate_top + BLOCK[2]),
                wp.quat_rpy(0.0, 0.0, yaw),
            ),
            mass=BLOCK_MASS,
            label="block",
        )
        builder.add_shape_box(
            block,
            hx=BLOCK[0],
            hy=BLOCK[1],
            hz=BLOCK[2],
            color=wp.vec3(0.85, 0.25, 0.25),
        )
        return builder, plate, block

    # -- model introspection ------------------------------------------------
    @staticmethod
    def _plate_half_thickness(builder) -> float:
        """Half-height of the plate disc, so the block can be seated on it."""
        return float(
            builder.shape_scale[_find(builder.shape_label, "platform_geom")][1]
        )

    def _plate_radius(self) -> float:
        return float(
            self.model.shape_scale.numpy()[
                _find(self.model.shape_label, "platform_geom")
            ][0]
        )

    def _leg_geometry(self):
        """Per leg: base and plate anchors, assembled length, actuator coord.

        Read from world 0, the first match for each label; every world is
        the same.

        Wrist child frames define plate anchors. The prismatic parent-frame
        offset gives each assembled leg length.
        """
        labels = list(self.model.joint_label)
        X_p, X_c = self.model.joint_X_p.numpy(), self.model.joint_X_c.numpy()
        q_start = self.model.joint_q_start.numpy()
        base_q = self.model.body_q.numpy()[_find(self.model.body_label, "base")]

        def joint(name: str) -> int:
            return next(
                i for i, label in enumerate(labels) if label.endswith(name)
            )

        base_anchor, plate_anchor, rest_length, actuator_coord = [], [], [], []
        for leg in range(6):
            # The base body is unrotated, so its anchors need only a shift.
            base_anchor.append(base_q[:3] + X_p[joint(f"base_{leg}")][:3])
            plate_anchor.append(X_c[joint(f"wrist_{leg}")][:3])
            actuator = joint(f"actuator_{leg}")
            rest_length.append(X_p[actuator][2])
            actuator_coord.append(int(q_start[actuator]))
        return LegGeometry(
            np.array(base_anchor, dtype=np.float64),
            np.array(plate_anchor, dtype=np.float64),
            np.array(rest_length, dtype=np.float64),
            np.array(actuator_coord, dtype=np.int32),
            float(self.model.body_q.numpy()[self.plate][2]),
        )

    # -- sensing ------------------------------------------------------------

    def read_bodies(self) -> tuple[np.ndarray, np.ndarray]:
        """Copy every world's body poses and velocities to the host."""
        return (
            self.state_0.body_q.numpy().astype(np.float64),
            self.state_0.body_qd.numpy().astype(np.float64),
        )

    def sense(self, world: int, body_q, body_qd) -> Reading:
        """Read one world's block relative to its plate and to the world.

        The controller steers by the plate-relative reading, so only real
        sliding reads as motion. With the plate at origin `o`, rotation `R`,
        centre of mass `c`, linear velocity `v_c` and angular velocity `w`, the
        block at `p` with velocity `v` sits at `r = Rᵀ (p - o)` and moves at
        `Rᵀ (v - v_c - w × (p - c))`.
        """
        plate_index = world * self.body_stride + self.plate
        block_index = world * self.body_stride + self.block
        plate = wp.transform(*body_q[plate_index])
        rot = np.array(wp.quat_to_matrix(plate.q), dtype=np.float64).reshape(
            3, 3
        )
        origin = body_q[plate_index][:3]
        com = origin + rot @ self.plate_com

        block_p = body_q[block_index][
            :3
        ]  # the box's centre of mass is its origin
        v_plate, w_plate = body_qd[plate_index][:3], body_qd[plate_index][3:]
        relative = (
            body_qd[block_index][:3]
            - v_plate
            - np.cross(w_plate, block_p - com)
        )
        return Reading(
            rot.T @ (block_p - origin),
            rot.T @ relative,
            rot,
            body_qd[block_index][:3].copy(),
        )

    # -- simulation ---------------------------------------------------------

    def capture(self):
        if wp.get_device().is_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph
        else:
            self.graph = None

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
        # The controllers run once per frame, outside any graph capture: the
        # targets change every frame, but they land in the same buffer the
        # captured launch reads.
        with self.timer.host("controller"):
            body_q, body_qd = self.read_bodies()
            for w, controller in enumerate(self.controllers):
                controller.update(self.sense(w, body_q, body_qd))
                coords = w * self.coord_stride + self.legs.actuator_coord
                self.target_q[coords] = controller.leg_targets()
            self.control.joint_target_q.assign(self.target_q)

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

    # -- test ---------------------------------------------------------------

    def test_post_step(self):
        body_q, body_qd = self.read_bodies()
        for w, controller in enumerate(self.controllers):
            controller.record(self.sense(w, body_q, body_qd))

    def test_final(self):
        """Run every world's controller checks."""
        # Plate radius less the block's diagonal half-width: past that a
        # corner is over the edge.
        room = self._plate_radius() - float(np.hypot(BLOCK[0], BLOCK[1]))
        for w, controller in enumerate(self.controllers):
            try:
                controller.check(room)
            except ValueError as error:
                raise ValueError(f"world {w}: {error}") from None

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.set_defaults(num_frames=3600)
        parser.add_argument(
            "--mu-static",
            type=float,
            default=0.6,
            help="Static friction coefficient between the block and the plate.",
        )
        parser.add_argument(
            "--mu-dynamic",
            type=float,
            default=0.3,
            help="Dynamic friction coefficient; must be positive and "
            "<= --mu-static.",
        )
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    example = Example(viewer, args)
    newton.examples.run(example, args)
    example.timer.print()
