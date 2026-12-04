"""Derive single-car recovery references from a verified two-way road preview."""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .control import wrap_angle
from .lane_geometry import PUBLISH_PERIOD, LaneObservation
from .mpc_recovery import CONTROL_PERIOD, HORIZON, MAX_MODEL_SPEED, MIN_MODEL_SPEED, THROTTLE_SLIP_LIMIT
from .planner import PlannerLimits, RecedingHorizonPlanner, TrajectorySample
from .recovery import RecoveryLane

if TYPE_CHECKING:
    from .pit_state_machine import PitConfig, VehicleState


@dataclass(frozen=True)
class VehicleFootprint:
    half_width: float
    half_length: float
    margin: float = 0.25

    def extents(self, heading_error: float) -> tuple[float, float]:
        """Project the bounding rectangle along and across the road frame."""
        c, s = abs(math.cos(heading_error)), abs(math.sin(heading_error))
        return self.half_length * c + self.half_width * s, self.half_width * c + self.half_length * s


@dataclass(frozen=True)
class RoadCorridor:
    lane: RecoveryLane
    stations: tuple[float, ...]
    left: tuple[float, ...]
    divider: tuple[float, ...]
    right: tuple[float, ...]
    footprint: VehicleFootprint

    @classmethod
    def from_observation(
        cls, observation: LaneObservation | None, now: float, footprint: VehicleFootprint,
    ) -> RoadCorridor | None:
        if (observation is None or observation.road_heading_rad is None
                or not 0.0 <= now - observation.time <= 1.5 * PUBLISH_PERIOD
                or len(observation.divider) < 2):
            return None
        x, y, _ = observation.divider[0]
        lane = RecoveryLane(x, y, observation.road_heading_rad, half_width=1.0)
        c, s = math.cos(lane.heading), math.sin(lane.heading)
        stations = tuple((px - x) * c + (py - y) * s for px, py, _ in observation.divider)
        if any(a >= b for a, b in zip(stations, stations[1:])):
            return None
        left, divider, right = [tuple(lane.cross_track_error(px, py) for px, py, _ in line)
                                for line in (observation.road_left, observation.divider, observation.road_right)]
        if len(left) != len(stations) or len(right) != len(stations):
            return None
        if any(not lo < middle < hi for lo, middle, hi in zip(right, divider, left)):
            return None
        width = max(max(left), -min(right)) + footprint.margin
        return cls(RecoveryLane(x, y, lane.heading, width), stations, left, divider, right, footprint)

    def station(self, x: float, y: float) -> float:
        return (x - self.lane.x) * math.cos(self.lane.heading) + (y - self.lane.y) * math.sin(self.lane.heading)

    def _interpolate(self, values: tuple[float, ...], station: float) -> float:
        i = min(bisect_right(self.stations, station) - 1, len(self.stations) - 2)
        fraction = (station - self.stations[i]) / (self.stations[i + 1] - self.stations[i])
        return values[i] + fraction * (values[i + 1] - values[i])

    def right_center(self, station: float) -> float:
        return 0.5 * (self._interpolate(self.divider, station) + self._interpolate(self.right, station))

    def right_goal(self, station: float) -> tuple[float, float]:
        offset = self.right_center(station)
        c, s = math.cos(self.lane.heading), math.sin(self.lane.heading)
        return self.lane.x + station * c - offset * s, self.lane.y + station * s + offset * c

    def bounds(self, station: float, heading_error: float, *, margin: float) -> tuple[float, float] | None:
        length, width = self.footprint.extents(heading_error)
        front = station + length
        if not self.stations[0] <= station or front > self.stations[-1]:
            return None
        # The preview begins at the observed car. Only use the surveyed part of the footprint span.
        rear = max(station - length, self.stations[0])
        span = (rear, *(x for x in self.stations if rear < x < front), front)
        lower = max(self._interpolate(self.right, x) for x in span) + width + margin
        upper = min(self._interpolate(self.left, x) for x in span) - width - margin
        return (lower, upper) if lower <= upper else None

    def contains(self, sample: TrajectorySample) -> bool:
        bounds = self.bounds(self.station(sample.x, sample.y), sample.heading - self.lane.heading,
                             margin=self.footprint.margin)
        offset = self.lane.cross_track_error(sample.x, sample.y)
        return bounds is not None and bounds[0] <= offset <= bounds[1]


@dataclass(frozen=True)
class RecoveryReference:
    phase: str
    lane: RecoveryLane | None = None
    bounds: tuple[tuple[float, float], ...] | None = None
    path: tuple[TrajectorySample, ...] = ()
    right_lane_offset: float | None = None
    right_lane_error: float | None = None
    edge_clearance: float | None = None
    plan_failure: str | None = None


class RoadRecovery:
    """Request a right-lane path only once the vehicle holds stable alignment."""

    def __init__(self, config: PitConfig, footprint: VehicleFootprint):
        self.config = config
        self.footprint = footprint
        self.stable_since: float | None = None
        self._settled = False

    def reference(self, state: VehicleState, yaw_rate: float, observation: LaneObservation | None) -> RecoveryReference:
        road = RoadCorridor.from_observation(observation, state.time, self.footprint)
        if road is None:
            self.stable_since = None
            self._settled = False
            return RecoveryReference("geometry_unavailable")
        station = road.station(state.x, state.y)
        if not road.stations[0] - 1e-5 <= station <= road.stations[-1]:
            self.stable_since = None
            self._settled = False
            return RecoveryReference("geometry_unavailable")
        station = max(road.stations[0], station)
        heading_error = wrap_angle(state.heading - road.lane.heading)
        offset = road.lane.cross_track_error(state.x, state.y)
        limits = road.bounds(station, heading_error, margin=0.0)
        clearance = min(offset - limits[0], limits[1] - offset) if limits else None
        right_center = road.right_center(station)
        right_error = offset - right_center

        # Allow the modest yaw and heading changes commanded by the return path.
        release_factor = 1.5 if self._settled else 1.0
        yaw_factor = 2.0 if self._settled else 1.0
        stable = (abs(yaw_rate) <= yaw_factor * self.config.stable_yaw_rate
                  and abs(heading_error) <= release_factor * self.config.stable_heading_error
                  and abs(state.sideslip()) <= release_factor * THROTTLE_SLIP_LIMIT
                  and MIN_MODEL_SPEED <= state.forward_speed <= MAX_MODEL_SPEED)
        if not stable:
            self.stable_since = None
        elif self.stable_since is None or self.stable_since > state.time:
            self.stable_since = state.time
        self._settled = (self.stable_since is not None
                         and state.time - self.stable_since >= self.config.stable_hold_time - 1e-6)

        c, s = math.cos(road.lane.heading), math.sin(road.lane.heading)
        road_speed = max(0.0, state.vx * c + state.vy * s)
        intervals = []
        for step in range(1, HORIZON + 1):
            future = step * CONTROL_PERIOD
            predicted_heading = heading_error + yaw_rate * min(future, 0.25)
            interval = road.bounds(station + future * road_speed, predicted_heading, margin=self.footprint.margin)
            intervals.append(interval or (-math.inf, math.inf))
        bounds = tuple(intervals)
        context = dict(lane=road.lane, bounds=bounds, right_lane_error=right_error, edge_clearance=clearance)
        if not self._settled:
            return RecoveryReference("stabilize", **context)
        if abs(right_error) <= 0.35 and abs(heading_error) <= math.radians(4):
            return RecoveryReference("right_lane", right_lane_offset=right_center, **context)

        speed = state.forward_speed
        lookahead = min(station + max(7.0, 0.95 * speed), road.stations[-1] - self.footprint.half_length)
        if lookahead < station + 4.0:
            return RecoveryReference("stabilize", plan_failure="insufficient verified road ahead", **context)
        planner = RecedingHorizonPlanner(limits=PlannerLimits(max_speed=speed, max_deceleration=1.2))
        result = planner.plan(
            state, previous_curvature=yaw_rate / speed, goal=road.right_goal(lookahead), goal_speed=speed,
            horizon_steps=HORIZON, within_bounds=road.contains,
        )
        if not result.samples:
            return RecoveryReference("stabilize", plan_failure=result.failure, **context)
        return RecoveryReference("return_right", path=result.samples, **context)
