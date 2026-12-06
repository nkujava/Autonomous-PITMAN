"""Simulator loop that drives a Pursuer with PitStateMachine.

Shared by the scenario scripts under Scenarios/. Takes BeamNGpy objects but
does not import BeamNGpy itself.
"""

from __future__ import annotations

from math import atan2, cos, degrees, dist, hypot, isfinite, pi, sin
from time import monotonic, sleep
from typing import TYPE_CHECKING, Callable, Sequence

from .control import Command, clamp, wrap_angle
from .config_loader import load_pit_overrides, resolve_config_path
from .pit_state_machine import PitConfig, PitStateMachine, State, VehicleState, YawRateEstimator
from .recovery import DEFAULT_RECOVERY_CONTROLLER, RecoveryLane

if TYPE_CHECKING:
    from .planner import TrajectorySample

STEPS_PER_SECOND = 60
POLICE_LIGHTBAR = 1    # BeamNGpy set_lights lightbar: 0 off, 1 on, 2 higher intensity
CONTROL_INTERVAL_STEPS = 3   # 20 Hz control
ABORT_CHECK_TICKS = 5        # check for a player reset every 0.25 s
LINEUP_PLANNER_MAX_SPEED = 40.0

# Fallback sizes (length, width) in m when the bounding box cannot be read.
# Approximate (from info_*.json bboxes): full-size sedan, FCV hatchback, ETK 800 wagon, Covet.
FALLBACK_SIZES = {"fullsize": (5.3, 2.0), "vivace": (4.3, 1.8), "etk800": (4.7, 1.9), "covet": (3.9, 1.7)}
DEFAULT_SIZE = (4.8, 1.9)
ROAD_REFERENCE_INTERVAL = 0.5
ROAD_TOTAL_WIDTH = 7.0
MAX_ROAD_HALF_WIDTH = 7.5
ROAD_PROJECTION_TOLERANCE = 2.5
LINEUP_ROAD_EDGE_MARGIN = 0.35


def _road_lane_from_response(
    response: str, *, heading_hint: float, vehicle_width: float,
) -> tuple[RecoveryLane, float] | RecoveryLane | None:
    """Parse a closest-road projection and orient it consistently with traffic."""
    lane_and_radius = _parse_road_response(
        response, heading_hint=heading_hint, vehicle_width=vehicle_width,
    )
    return None if lane_and_radius is None else lane_and_radius[0]


def _parse_road_response(
    response: str, *, heading_hint: float, vehicle_width: float,
) -> tuple[RecoveryLane, float] | None:
    try:
        parts = [float(value) for value in response.split(",")]
    except (AttributeError, ValueError):
        return None
    if len(parts) not in (4, 5):
        return None
    x, y, dx, dy = parts[:4]
    raw_radius = parts[4] if len(parts) == 5 else 0.0
    norm = hypot(dx, dy)
    if (not all(isfinite(value) for value in (x, y, dx, dy, raw_radius, norm, heading_hint, vehicle_width))
            or norm < 1e-3 or vehicle_width <= 0.0):
        return None
    heading = atan2(dy, dx)
    if abs(wrap_angle(heading - heading_hint)) > pi / 2:
        heading = wrap_angle(heading + pi)
    road_half_width = clamp(raw_radius, ROAD_TOTAL_WIDTH / 2, MAX_ROAD_HALF_WIDTH) if raw_radius > 0.0 else ROAD_TOTAL_WIDTH / 2
    usable_half_width = max(0.5, road_half_width - vehicle_width / 2)
    return RecoveryLane(x, y, heading, usable_half_width), road_half_width


def _road_projection_lua(px: float, py: float, pz: float) -> str:
    """Return a Lua snippet projecting one world position onto its nearest road edge."""
    return f"""
        (function()
            local position = vec3({px:.6f}, {py:.6f}, {pz:.6f})
            local first, second = map.findClosestRoad(position)
            if not first or not second then return "" end
            local nodes = map.getMap().nodes
            local a_node, b_node = nodes[first], nodes[second]
            local a, b = a_node.pos, b_node.pos
            local dx, dy = b.x - a.x, b.y - a.y
            local length2 = dx * dx + dy * dy
            if length2 < 0.000001 then return "" end
            local fraction = ((position.x - a.x) * dx + (position.y - a.y) * dy) / length2
            fraction = math.max(0, math.min(1, fraction))
            local r = (a_node.radius and b_node.radius) and math.min(a_node.radius, b_node.radius) or 0
            return string.format("%.6f,%.6f,%.6f,%.6f,%.6f",
                a.x + fraction * dx, a.y + fraction * dy, dx, dy, r)
        end)()
    """


def _checked_road_lane(
    response: str, *, px: float, py: float, heading_hint: float, vehicle_width: float,
) -> RecoveryLane | None:
    parsed = _parse_road_response(
        response, heading_hint=heading_hint, vehicle_width=vehicle_width,
    )
    if parsed is None:
        return None
    lane, road_half_width = parsed
    if hypot(lane.x - px, lane.y - py) > road_half_width + ROAD_PROJECTION_TOLERANCE:
        return None
    return lane


def _road_lane_query(beamng, state: dict, *, heading_hint: float,
                     vehicle_width: float) -> RecoveryLane | None:
    """Find the nearest road centerline point and local tangent through BeamNG's map API."""
    px, py, pz = (float(value) for value in state["pos"][:3])
    command = f"return {_road_projection_lua(px, py, pz)}"
    response = beamng.control.queue_lua_command(command, response=True)
    return _checked_road_lane(
        response, px=px, py=py, heading_hint=heading_hint, vehicle_width=vehicle_width,
    )


def _road_lanes_query(
    beamng, pursuer_state: dict, lead_state: dict, *,
    pursuer_heading_hint: float, lead_heading_hint: float, vehicle_width: float,
) -> tuple[RecoveryLane | None, RecoveryLane | None]:
    """Query both Pursuer and Lead nearest-road references in a single BeamNG Lua call."""
    px, py, pz = (float(value) for value in pursuer_state["pos"][:3])
    lx, ly, lz = (float(value) for value in lead_state["pos"][:3])
    command = (
        f"return {_road_projection_lua(px, py, pz)} "
        f".. '|' .. {_road_projection_lua(lx, ly, lz)}"
    )
    response = beamng.control.queue_lua_command(command, response=True)
    if not isinstance(response, str) or "|" not in response:
        p_lane = _checked_road_lane(
            response, px=px, py=py, heading_hint=pursuer_heading_hint, vehicle_width=vehicle_width,
        )
        return p_lane, None
    pursuer_raw, lead_raw = response.split("|", 1)
    return (
        _checked_road_lane(
            pursuer_raw, px=px, py=py, heading_hint=pursuer_heading_hint, vehicle_width=vehicle_width,
        ),
        _checked_road_lane(
            lead_raw, px=lx, py=ly, heading_hint=lead_heading_hint, vehicle_width=vehicle_width,
        ),
    )


def _lineup_road_guard(
    pursuer: VehicleState, command: Command, lane: RecoveryLane, config: PitConfig,
    path: Sequence[TrajectorySample] = (), *, yaw_rate: float = 0.0,
) -> tuple[Command, bool]:
    """Brake and steer inward when a maneuver risks crossing the estimated road edge."""
    offset = lane.cross_track_error(pursuer.x, pursuer.y)
    lateral_speed = -pursuer.vx * sin(lane.heading) + pursuer.vy * cos(lane.heading)
    safe_half_width = lane.half_width - LINEUP_ROAD_EDGE_MARGIN
    if safe_half_width <= 0.0:
        return Command(steering=0.0, brake=1.0), True

    horizon = max(0.25, min(0.75, config.lineup_lookahead_time))
    projected_offset = (
        offset + lateral_speed * horizon
        + 0.5 * pursuer.forward_speed * yaw_rate * horizon**2
    )
    path_offset = next(
        (lane.cross_track_error(sample.x, sample.y) for sample in path[:20]
         if abs(lane.cross_track_error(sample.x, sample.y)) > lane.half_width),
        None,
    )
    if (abs(offset) <= lane.half_width and abs(projected_offset) <= lane.half_width
            and path_offset is None):
        return command, False

    if abs(offset) > lane.half_width:
        target_offset = (1.0 if offset >= 0.0 else -1.0) * safe_half_width * 0.65
    elif path_offset is not None:
        target_offset = (1.0 if path_offset >= 0.0 else -1.0) * safe_half_width * 0.65
    else:
        target_offset = clamp(
            offset * 0.5,
            -safe_half_width * 0.5,
            safe_half_width * 0.5,
        )
    station = (
        (pursuer.x - lane.x) * cos(lane.heading)
        + (pursuer.y - lane.y) * sin(lane.heading)
    )
    lookahead = max(config.lookahead, pursuer.forward_speed * config.lineup_lookahead_time)
    ahead = station + lookahead
    aim_x = lane.x + cos(lane.heading) * ahead - sin(lane.heading) * target_offset
    aim_y = lane.y + sin(lane.heading) * ahead + cos(lane.heading) * target_offset
    to_x, to_y = aim_x - pursuer.x, aim_y - pursuer.y
    angle = atan2(pursuer.hx * to_y - pursuer.hy * to_x,
                  pursuer.hx * to_x + pursuer.hy * to_y)
    max_guard_steering = min(
        config.max_steering,
        config.max_steering * 15.0 / max(pursuer.forward_speed, 15.0),
    )
    steering = clamp(-config.steer_gain * angle, -max_guard_steering, max_guard_steering)
    # Apply lighter braking when only future path samples touch the edge from inside the road.
    urgent = abs(offset) > lane.half_width or abs(projected_offset) > lane.half_width
    guard_brake = config.recover_brake if urgent else min(config.recover_brake, 0.12)
    return Command(
        steering=steering,
        throttle=0.0,
        brake=max(command.brake, guard_brake),
    ), True


def _mpc_fallback_category(reason: str) -> str:
    """Return a stable log category while preserving the full first reason."""
    normalized = reason.lower()
    if "forward speed" in normalized and "outside [" in normalized:
        return "planner forward-speed bound"
    if "lateral speed" in normalized:
        return "planner lateral-speed bound"
    if "outside the mpc model speed range" in normalized:
        return "MPC speed bound"
    if "outside the mpc model envelope" in normalized:
        return "MPC state envelope"
    if "no rollout" in normalized:
        return "planner motion limits"
    if "previous curvature" in normalized:
        return "planner curvature limit"
    if "no timely solver result" in normalized:
        return "MPC solver fallback"
    if "path reference" in normalized:
        return "MPC path-reference fallback"
    if normalized.startswith("planner:"):
        return "planner fallback"
    return "MPC fallback"


def vehicle_size(vehicle) -> tuple[float, float]:
    """(length, width) from BeamNGpy ``Vehicle.get_bbox()``, else a fallback."""
    try:
        box = vehicle.get_bbox()
        length = dist(box["front_bottom_left"], box["rear_bottom_left"])
        width = dist(box["front_bottom_left"], box["front_bottom_right"])
        if 2.0 < length < 10.0 and 1.0 < width < 4.0:
            return length, width
        print(f"  {vehicle.vid}: implausible bbox {length:.2f} x {width:.2f} m", flush=True)
    except Exception as error:  # noqa: BLE001 - any failure falls back
        print(f"  {vehicle.vid}: could not read bbox ({error})", flush=True)
    size = FALLBACK_SIZES.get(getattr(vehicle, "model", None), DEFAULT_SIZE)
    print(f"  {vehicle.vid}: using fallback size {size[0]} x {size[1]} m", flush=True)
    return size


def run_pit_trial(
    beamng, lead, pursuer, *,
    lead_step: Callable[[dict], dict | None] | None = None,
    timeout: float = 90.0,
    pursuer_gear: int = 2,
    pit_config: str | None = "default",
    recovery_controller: str = DEFAULT_RECOVERY_CONTROLLER,
    recovery_lane: RecoveryLane | None = None,
    lineup_mpc_max_speed: float | None = None,
    recovery_mpc_max_speed: float | None = None,
    focus: str | None = None,
    realtime: bool = False,
    abort: Callable[[], bool] | None = None,
    trial_sample: Callable[..., None] | None = None,
    **config_overrides,
) -> PitStateMachine:
    """Step the simulator until the machine reaches STOP and parks, or ``timeout`` s.

    ``lead_step(state)`` returns ``vehicle.control`` kwargs for Lead each tick;
    pass None when Lead is driven by BeamNG's AI or by the player. ``focus`` is
    the vehicle id the camera/player is switched to (default: the Pursuer).
    ``realtime=True`` lets the simulator run freely at wall-clock speed and
    polls at the control rate instead of pausing and stepping deterministically;
    use it when a human drives. ``abort()`` is checked a few times per second;
    when it returns True (e.g. the player pressed R) the trial stops at once
    so the caller can restart it. ``pit_config`` names a file in
    controller/configs/ (or is a path, or None for PitConfig defaults);
    ``config_overrides`` are applied on top of it. ``recovery_controller``
    selects the feedback controller used in RECOVER. ``recovery_lane`` optionally
    gives MPC a surveyed straight reference. ``trial_sample`` observes telemetry
    throughout the run. Returns the state machine so callers
    can inspect ``transitions`` and ``pit_attempts``.
    ``lineup_mpc_max_speed`` experimentally extends PATH_TRACKING only; RECOVER
    retains its normal MPC speed envelope.
    """
    overrides = {}
    if pit_config is not None:
        overrides = load_pit_overrides(pit_config)
        print(f"  PIT config: {resolve_config_path(pit_config)}", flush=True)
    overrides.update(config_overrides)
    lead_size, pursuer_size = vehicle_size(lead), vehicle_size(pursuer)
    config = PitConfig.for_vehicles(*lead_size, *pursuer_size, **overrides)
    side_label = (
        f"auto (initial {'right' if config.side > 0 else 'left'})"
        if config.side_mode == "auto" else ('right' if config.side > 0 else 'left')
    )
    print(f"  Lead {getattr(lead, 'model', '?')} {lead_size[0]:.2f}x{lead_size[1]:.2f} m, "
          f"Pursuer {getattr(pursuer, 'model', '?')} {pursuer_size[0]:.2f}x{pursuer_size[1]:.2f} m; "
          f"line-up {config.lineup_behind:.2f} m behind, {config.lineup_lateral:.2f} m to the "
          f"{side_label}", flush=True)
    pursuer_model = getattr(pursuer, "model", None)
    mpc_vehicle_model = "etk800" if pursuer_model == "etk800" else None
    machine = PitStateMachine(
        config, recovery_controller=recovery_controller, recovery_lane=recovery_lane,
        recovery_max_speed=recovery_mpc_max_speed,
        vehicle_model=mpc_vehicle_model,
    )
    print(f"  Recovery controller: {recovery_controller}", flush=True)
    lineup_mpc = None
    lineup_planner = None
    if recovery_controller == "mpc":
        reference = (
            "configured lane" if recovery_lane is not None
            else "nearest BeamNG road centerline"
        )
        print(f"  MPC reference: {reference}", flush=True)
        from .mpc_recovery import (
            MAX_EXPERIMENTAL_PATH_SPEED, MAX_MODEL_SPEED, MAX_PATH_TRACKING_THROTTLE,
            MIN_MODEL_SPEED, MPCMode, MPCRecoveryController, THROTTLE_GAIN,
        )
        from .planner import (
            PlannerLimits, RecedingHorizonPlanner, recoverable_lateral_speed_limit,
        )

        if lineup_mpc_max_speed is not None and (
            not isfinite(lineup_mpc_max_speed)
            or not MAX_MODEL_SPEED < lineup_mpc_max_speed <= MAX_EXPERIMENTAL_PATH_SPEED
        ):
            raise ValueError(
                f"lineup_mpc_max_speed must be greater than {MAX_MODEL_SPEED:g} and "
                f"at most {MAX_EXPERIMENTAL_PATH_SPEED:g} m/s."
            )
        active_recovery_max_speed = recovery_mpc_max_speed or MAX_MODEL_SPEED
        path_tracking_max_speed = lineup_mpc_max_speed or MAX_MODEL_SPEED
        planner_max_speed = (
            max(LINEUP_PLANNER_MAX_SPEED, path_tracking_max_speed + 1.0)
            if lineup_mpc_max_speed is not None else LINEUP_PLANNER_MAX_SPEED
        )
        lineup_goal_speed_limit = (
            path_tracking_max_speed
            if lineup_mpc_max_speed is not None else LINEUP_PLANNER_MAX_SPEED
        )
        lineup_planner = RecedingHorizonPlanner(
            limits=PlannerLimits(
                max_speed=planner_max_speed,
                max_acceleration=max(
                    config.lineup_terminal_acceleration,
                    THROTTLE_GAIN * MAX_PATH_TRACKING_THROTTLE,
                ),
                max_deceleration=config.lineup_terminal_deceleration,
                max_lateral_acceleration=6.0,
            ),
        )
        lineup_lane_width = max(3.0, config.lineup_lateral + 1.0)
        lineup_mpc = MPCRecoveryController(
            config,
            lane=RecoveryLane(0.0, 0.0, 0.0, half_width=lineup_lane_width),
            path_tracking_max_speed=path_tracking_max_speed,
            vehicle_model=mpc_vehicle_model,
        )
        print(
            f"  RECOVER MPC speed envelope: {MIN_MODEL_SPEED:.1f}-{active_recovery_max_speed:.1f} m/s; "
            f"LINE_UP MPC envelope: {MIN_MODEL_SPEED:.1f}-{path_tracking_max_speed:.1f} m/s "
            f"({MIN_MODEL_SPEED * 2.23694:.0f}-{path_tracking_max_speed * 2.23694:.0f} mph); "
            f"planner range: 0.0-{planner_max_speed:.1f} m/s. "
            f"Outside its envelope, LINE_UP uses state-machine control.",
            flush=True,
        )
        if lineup_mpc_max_speed is not None:
            print(
                "  WARNING: LINE_UP speed extension is experimental; the vehicle fit "
                "above 21 m/s is extrapolated.",
                flush=True,
            )
        print("  MPC modes: LINE_UP=PATH_TRACKING; RECOVER=RECOVERY.", flush=True)
        print(
            f"  LINE_UP handoff: {config.chase_distance:.1f} m, "
            f"minimum speed {config.chase_handoff_min_speed:.1f} m/s; "
            f"staged approach, closing speed capped at {config.max_closing_speed:.1f} m/s.",
            flush=True,
        )
    aborted = False

    beamng.vehicles.switch(focus or pursuer.vid)
    if realtime:
        beamng.control.resume()
    else:
        beamng.control.pause()
        beamng.settings.set_deterministic(steps_per_second=STEPS_PER_SECOND)
    ai_active = False

    def hand_to_ai(lead_speed: float) -> float:
        speed_limit = max(0.0, lead_speed + config.chase_speed_margin)
        pursuer.ai.set_target(lead.vid, "chase")
        pursuer.ai.set_speed(speed_limit, "limit")
        pursuer.ai.set_aggression(config.chase_aggression)
        return speed_limit

    def take_back_from_ai() -> None:
        pursuer.ai.set_mode("disabled")
        # The AI may leave its own gearbox mode; restore ours before driving.
        pursuer.set_shift_mode("realistic_automatic")
        pursuer.control(gear=pursuer_gear, throttle=0.0, brake=0.0, parkingbrake=0.0)

    try:
        take_back_from_ai()   # also clears any AI left running from before a reset
        # Police lights on from the start (no effect on a car without a light bar).
        pursuer.set_lights(lightbar=POLICE_LIGHTBAR, headlights=1)
        for vehicle in (lead, pursuer):
            vehicle.sensors.poll("state")
        start = pursuer.state["time"]
        pursuer_yaw = YawRateEstimator()
        pursuer_yaw.update(VehicleState.from_beamng(pursuer.state))
        road_lane = recovery_lane
        lead_road_lane = recovery_lane
        last_road_query = float("-inf")
        last_good_road_time = None
        last_good_lead_road_time = None
        road_reference_warning = False
        road_reference_reported = recovery_lane is not None
        lineup_active = False
        lineup_phase = None
        reported_side = machine.active_side
        chase_speed_limit = None
        printed = 0
        last_mpc_log_signature = None
        lineup_peak_speed = 0.0
        lineup_peak_yaw_rate = 0.0
        lineup_peak_lateral_accel = 0.0
        lineup_peak_steering = 0.0
        recovery_started = None
        next_tick_time = monotonic()
        print(f"  t=  0.00s start in {machine.state.value}", flush=True)

        tick = 0
        while pursuer.state["time"] - start < timeout:
            tick += 1
            if abort is not None and tick % ABORT_CHECK_TICKS == 0 and abort():
                aborted = True
                print("  Reset detected: stopping this trial so it restarts fresh.", flush=True)
                return machine
            if lead_step is not None:
                lead_cmd = lead_step(lead.state)
                if lead_cmd:
                    lead.control(**lead_cmd)
            pursuer_state = VehicleState.from_beamng(pursuer.state)
            lead_state = VehicleState.from_beamng(lead.state)
            if recovery_lane is None and pursuer_state.time - last_road_query >= ROAD_REFERENCE_INTERVAL:
                heading_hint = (
                    road_lane.heading if road_lane is not None
                    else machine._road_heading if machine._road_heading is not None
                    else pursuer_state.heading if machine.state is State.RECOVER
                    else lead_state.heading
                )
                queried_lane, queried_lead_lane = _road_lanes_query(
                    beamng, pursuer.state, lead.state,
                    pursuer_heading_hint=heading_hint,
                    lead_heading_hint=lead_state.heading,
                    vehicle_width=pursuer_size[1],
                )
                last_road_query = pursuer_state.time
                if queried_lead_lane is not None:
                    lead_road_lane = queried_lead_lane
                    last_good_lead_road_time = pursuer_state.time
                if queried_lane is not None:
                    road_lane = queried_lane
                    last_good_road_time = pursuer_state.time
                    road_reference_warning = False
                    if not road_reference_reported:
                        print(
                            f"  Road reference: center=({road_lane.x:.1f}, {road_lane.y:.1f}) m, "
                            f"heading={road_lane.heading:.2f} rad, usable half-width="
                            f"{road_lane.half_width:.1f} m.",
                            flush=True,
                        )
                        road_reference_reported = True
                elif road_lane is None and not road_reference_warning:
                    print(
                        "  WARNING: no BeamNG road reference is available yet; "
                        "RECOVER will brake if one cannot be acquired.",
                        flush=True,
                    )
                    road_reference_warning = True
                elif road_reference_warning:
                    print("  Road reference query failed; retaining the last valid road estimate.",
                          flush=True)
                    road_reference_warning = False
            if (road_lane is not None and last_good_road_time is not None
                    and pursuer_state.time - last_good_road_time > 1.0):
                road_lane = None
            if (lead_road_lane is not None and last_good_lead_road_time is not None
                    and pursuer_state.time - last_good_lead_road_time > 1.0):
                lead_road_lane = None
            yaw_rate = pursuer_yaw.update(pursuer_state)
            lineup_lateral_speed_limit = None
            if (lineup_planner is not None
                    and machine.state in (State.CHASE, State.LINE_UP)
                    and (machine.lineup_stabilizing or (
                        0.0 <= pursuer_state.forward_speed
                        <= lineup_planner.limits.max_speed + 1e-8
                    ))):
                lineup_lateral_speed_limit = recoverable_lateral_speed_limit(
                    pursuer_state.forward_speed,
                )
            cmd = machine.update(
                pursuer_state, lead_state, road_lane=road_lane,
                lead_road_lane=lead_road_lane,
                lineup_lateral_speed_limit=lineup_lateral_speed_limit,
            )
            if machine.active_side != reported_side:
                reported_side = machine.active_side
                flank = "right" if reported_side > 0 else "left"
                print(
                    f"  t={pursuer_state.time - start:6.2f}s PIT side -> {flank} "
                    f"({machine.side_decision_reason})",
                    flush=True,
                )
            if machine.state is State.LINE_UP:
                phase = machine.lineup_phase
                if phase != lineup_phase:
                    longitudinal, lateral = machine.lead_frame(pursuer_state, lead_state)
                    print(
                        f"  LINE_UP phase={phase}; Lead-relative position="
                        f"({longitudinal:+.1f} m longitudinal, {lateral:+.1f} m lateral), "
                        f"speed={pursuer_state.forward_speed:.1f}/{lead_state.forward_speed:.1f} m/s, "
                        f"target={machine.lineup_target_speed(pursuer_state, lead_state):.1f} m/s.",
                        flush=True,
                    )
                    lineup_phase = phase
            else:
                lineup_phase = None
            road_reference_missing = machine.state is State.RECOVER and road_lane is None
            if road_reference_missing:
                cmd = Command(steering=0.0, throttle=0.0, brake=1.0)
                machine._recovery.reset()
            mpc_mode = None
            mpc_fallback = None
            mpc_fallback_route = None
            lineup_path = ()
            lineup_mpc_used = False
            if lineup_mpc is not None and lineup_planner is not None:
                if machine.state is State.LINE_UP:
                    lineup_active = True
                    if machine.lineup_stabilization_commanded:
                        lateral_speed = (
                            -pursuer_state.vx * pursuer_state.hy
                            + pursuer_state.vy * pursuer_state.hx
                        )
                        mpc_fallback = (
                            f"lateral speed {lateral_speed:+.2f} m/s; "
                            "temporary stability-only LINE_UP response"
                        )
                        mpc_fallback_route = "bounded steering, no throttle, limited braking"
                    else:
                        active_speed_limit = (
                            path_tracking_max_speed
                            if pursuer_state.forward_speed <= path_tracking_max_speed
                            else lineup_goal_speed_limit
                        )
                        goal_speed = min(
                            machine.lineup_target_speed(pursuer_state, lead_state),
                            active_speed_limit,
                        )
                        plan = lineup_planner.plan(
                            pursuer_state,
                            previous_curvature=yaw_rate / max(pursuer_state.forward_speed, 1.0),
                            goal=machine.lineup_planner_goal(
                                pursuer_state, lead_state, min_lookahead=config.lookahead,
                            ),
                            goal_speed=goal_speed,
                        )
                        lineup_path = plan.samples
                        if plan.samples:
                            mpc_command = lineup_mpc.command(
                                pursuer_state, lead_state, road_heading=lead_state.heading,
                                yaw_rate=yaw_rate, lead_slow=False, mode=MPCMode.PATH_TRACKING,
                                path=plan.samples,
                            )
                            reason = lineup_mpc.last_fallback_reason
                            if reason is not None:
                                reason = f"{reason}; using state-machine line-up control"
                                mpc_fallback_route = "state-machine LINE_UP command"
                            else:
                                cmd = mpc_command
                                lineup_mpc_used = True
                        else:
                            reason = f"planner: {plan.failure or 'no trajectory'}"
                            mpc_fallback_route = "state-machine LINE_UP command"
                        mpc_fallback = reason
                    mpc_mode = MPCMode.PATH_TRACKING.value
                elif lineup_active:
                    lineup_mpc.reset()
                    lineup_active = False
                if machine.state is State.RECOVER and recovery_controller == "mpc":
                    mpc_mode = MPCMode.RECOVERY.value
                    mpc_fallback = machine.recovery_fallback_reason
                    if road_reference_missing:
                        mpc_fallback = "nearest-road reference unavailable; controlled braking"
                        mpc_fallback_route = "full brake until a road reference is acquired"
                    if not road_reference_missing and mpc_fallback is not None:
                        if "low-speed recovery throttle" in mpc_fallback:
                            mpc_fallback_route = "bounded low-speed recovery control"
                        else:
                            mpc_fallback_route = "MPC safe braking/neutral-steering command"
            road_edge_guard = False
            road_edge_limit = None
            if (machine.state is State.LINE_UP and road_lane is not None
                    and (
                        recovery_lane is not None
                        or (
                            last_good_road_time is not None
                            and pursuer_state.time - last_good_road_time <= 1.0
                        )
                    )):
                road_edge_limit = road_lane.half_width
                cmd, road_edge_guard = _lineup_road_guard(
                    pursuer_state, cmd, road_lane, config, lineup_path, yaw_rate=yaw_rate,
                )
                if road_edge_guard:
                    mpc_fallback_route = "road-corridor guard"
            if lineup_mpc is not None and lineup_active and (road_edge_guard or not lineup_mpc_used):
                lineup_mpc.reset(previous_steering=cmd.steering)
            if mpc_mode is None:
                if last_mpc_log_signature is not None:
                    print(
                        f"  [MPC] mode ended; controller state={machine.state.value}.",
                        flush=True,
                    )
                    last_mpc_log_signature = None
            elif mpc_fallback is None:
                signature = (mpc_mode, "active")
                if signature != last_mpc_log_signature:
                    print(
                        f"  [MPC] mode={mpc_mode} active "
                        f"(pursuer speed={pursuer_state.forward_speed:.2f} m/s).",
                        flush=True,
                    )
                    last_mpc_log_signature = signature
            else:
                category = _mpc_fallback_category(mpc_fallback)
                signature = (mpc_mode, category)
                if signature != last_mpc_log_signature:
                    route = f"; route={mpc_fallback_route}" if mpc_fallback_route else ""
                    print(
                        f"  [MPC] mode={mpc_mode} fallback={category}{route}: "
                        f"{mpc_fallback} (pursuer speed="
                        f"{pursuer_state.forward_speed:.2f} m/s).",
                        flush=True,
                    )
                    last_mpc_log_signature = signature
            if machine.state is State.LINE_UP:
                speed = abs(pursuer_state.forward_speed)
                lineup_peak_speed = max(lineup_peak_speed, speed)
                lineup_peak_yaw_rate = max(lineup_peak_yaw_rate, abs(yaw_rate))
                lineup_peak_lateral_accel = max(
                    lineup_peak_lateral_accel, speed * abs(yaw_rate),
                )
                lineup_peak_steering = max(lineup_peak_steering, abs(cmd.steering))
            if cmd.ai_chase and not ai_active:
                chase_speed_limit = hand_to_ai(lead_state.forward_speed)
                print(
                    f"  CHASE AI speed limit={chase_speed_limit:.1f} m/s "
                    f"(Lead {lead_state.forward_speed:.1f} + "
                    f"{config.chase_speed_margin:.1f} m/s margin).",
                    flush=True,
                )
                ai_active = True
            elif (cmd.ai_chase and ai_active
                  and (chase_speed_limit is None or
                       abs(lead_state.forward_speed + config.chase_speed_margin
                           - chase_speed_limit) >= 0.5)):
                chase_speed_limit = max(
                    0.0, lead_state.forward_speed + config.chase_speed_margin,
                )
                pursuer.ai.set_speed(chase_speed_limit, "limit")
                print(
                    f"  CHASE AI speed limit updated to {chase_speed_limit:.1f} m/s "
                    f"(Lead {lead_state.forward_speed:.1f} + "
                    f"{config.chase_speed_margin:.1f} m/s margin).",
                    flush=True,
                )
            elif not cmd.ai_chase and ai_active:
                take_back_from_ai()
                ai_active = False
                chase_speed_limit = None
            if not ai_active:
                pursuer.control(steering=cmd.steering, throttle=cmd.throttle,
                                brake=cmd.brake, parkingbrake=cmd.parkingbrake)
            new_transitions = machine.transitions[printed:]
            if trial_sample is not None:
                relative_longitudinal, relative_lateral = machine.lead_frame(pursuer_state, lead_state)
                pit_entry = any(
                    transition.source is State.LINE_UP and transition.target is State.PIT
                    for transition in new_transitions
                )
                sample_fields = {
                    "lead_position": (
                        lead_state.x, lead_state.y, float(lead.state["pos"][2]),
                    ),
                    "lead_vx_m_s": lead_state.vx,
                    "lead_vy_m_s": lead_state.vy,
                    "lead_heading_deg": degrees(lead_state.heading),
                    "lead_forward_speed_m_s": lead_state.forward_speed,
                    "relative_longitudinal_m": relative_longitudinal,
                    "relative_lateral_m": relative_lateral,
                    "lineup_phase": machine.lineup_phase if machine.state is State.LINE_UP else None,
                    "pit_entry": pit_entry,
                    "road_edge_guard": road_edge_guard,
                    "road_edge_limit_m": road_edge_limit,
                    "road_edge_margin_m": (
                        road_lane.half_width
                        - abs(road_lane.cross_track_error(pursuer_state.x, pursuer_state.y))
                        if road_lane is not None else None
                    ),
                    "controller_mode": mpc_mode,
                    "control_route": mpc_fallback_route,
                    "fallback_reason": mpc_fallback,
                }
                if road_lane is not None:
                    sample_fields.update(
                        road_reference=("configured" if recovery_lane is not None else "nearest_road"),
                        road_reference_age_s=(
                            pursuer_state.time - last_good_road_time
                            if last_good_road_time is not None else None
                        ),
                        road_x_m=road_lane.x,
                        road_y_m=road_lane.y,
                        road_heading_deg=degrees(road_lane.heading),
                        road_half_width_m=road_lane.half_width,
                        cross_track_m=road_lane.cross_track_error(pursuer_state.x, pursuer_state.y),
                    )
                if machine.state is State.RECOVER:
                    if recovery_started is None:
                        recovery_started = pursuer_state.time
                    sample_fields.update(
                        recovery_elapsed_s=pursuer_state.time - recovery_started,
                        recovery_control=(
                            "controlled braking" if road_reference_missing
                            else mpc_fallback_route or recovery_controller
                        ),
                        fallback_reason=(
                            mpc_fallback or ("Road reference unavailable" if road_reference_missing else None)
                        ),
                        road_reference=("unavailable" if road_lane is None else
                                        "configured" if recovery_lane is not None else "nearest_road"),
                        road_reference_age_s=(pursuer_state.time - last_good_road_time)
                        if last_good_road_time is not None else None,
                        yaw_stability_limit_deg_s=degrees(config.stable_yaw_rate),
                        heading_stability_limit_deg=degrees(config.stable_heading_error),
                        stability_hold_s=config.stable_hold_time,
                        recovery_timeout_s=config.recover_timeout,
                    )
                    if road_lane is not None:
                        sample_fields.update(
                            road_x_m=road_lane.x, road_y_m=road_lane.y,
                            road_heading_deg=degrees(road_lane.heading),
                            road_half_width_m=road_lane.half_width,
                            heading_error_deg=degrees(wrap_angle(pursuer_state.heading - road_lane.heading)),
                            cross_track_m=road_lane.cross_track_error(pursuer_state.x, pursuer_state.y),
                        )
                else:
                    recovery_started = None
                trial_sample(
                    pursuer_state, cmd, z=float(pursuer.state["pos"][2]),
                    yaw_rate=yaw_rate, phase=machine.state.value,
                    reason=new_transitions[-1].reason if new_transitions else "",
                    **sample_fields,
                )
            for t in new_transitions:
                print(f"  t={t.time - start:6.2f}s {t.source.value} -> {t.target.value} "
                      f"({t.reason})", flush=True)
                if t.source is State.LINE_UP and lineup_peak_speed > 0.0:
                    print(
                        f"  LINE_UP peaks: speed={lineup_peak_speed:.1f} m/s, "
                        f"yaw={lineup_peak_yaw_rate * 180 / pi:.1f} deg/s, "
                        f"v*yaw={lineup_peak_lateral_accel:.1f} m/s^2 proxy, "
                        f"|steering|={lineup_peak_steering:.2f}.",
                        flush=True,
                    )
                    lineup_peak_speed = 0.0
                    lineup_peak_yaw_rate = 0.0
                    lineup_peak_lateral_accel = 0.0
                    lineup_peak_steering = 0.0
            printed = len(machine.transitions)
            if machine.done and cmd.parkingbrake > 0.0:
                break
            if realtime:
                step_period = CONTROL_INTERVAL_STEPS / STEPS_PER_SECOND
                now_wall = monotonic()
                if next_tick_time < now_wall - step_period:
                    next_tick_time = now_wall
                next_tick_time += step_period
                delay = next_tick_time - now_wall
                if delay > 0.0:
                    sleep(delay)
            else:
                beamng.control.step(CONTROL_INTERVAL_STEPS)
            for vehicle in (lead, pursuer):
                vehicle.sensors.poll("state")

        elapsed = pursuer.state["time"] - start
        lead_mph = hypot(*lead.state["vel"][:2]) / 0.44704
        print(f"  Finished in {machine.state.value} after {elapsed:.1f} s, "
              f"{machine.pit_attempts} PIT attempt(s); Lead at {lead_mph:.1f} mph.", flush=True)
        if lineup_peak_speed > 0.0:
            print(
                f"  LINE_UP peaks: speed={lineup_peak_speed:.1f} m/s, "
                f"yaw={lineup_peak_yaw_rate * 180 / pi:.1f} deg/s, "
                f"v*yaw={lineup_peak_lateral_accel:.1f} m/s^2 proxy, "
                f"|steering|={lineup_peak_steering:.2f}.",
                flush=True,
            )
        if not machine.done:
            print("  WARNING: timed out before reaching STOP.", flush=True)
    finally:
        if ai_active and not aborted:
            pursuer.ai.set_mode("disabled")
        if not aborted:  # after a reset the cars are already back at their spawns
            # In Arcade mode a held service brake can command reverse at a stop.
            pursuer.control(throttle=0.0, brake=0.0, parkingbrake=1.0)
        if not realtime:
            beamng.settings.set_nondeterministic()
            beamng.settings.remove_step_limit()
            beamng.control.resume()
    return machine
