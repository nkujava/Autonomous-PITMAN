"""Detect lane occupancy and publish a local preview of one verified road strip."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .pit_state_machine import VehicleState


Point = tuple[float, float, float]
PREVIEW_METERS = 30.0
PUBLISH_PERIOD = 0.1


def _point(value: Sequence[float]) -> Point:
    x, y, z = map(float, value)
    if not all(map(math.isfinite, (x, y, z))):
        raise ValueError("Road coordinates must be finite.")
    return x, y, z


def _interpolate(a: Point, b: Point, t: float) -> Point:
    return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t


def _offset(point: Point, center: Point, tangent: tuple[float, float]) -> float:
    return tangent[0] * (point[1] - center[1]) - tangent[1] * (point[0] - center[0])


@dataclass(frozen=True)
class CrossSection:
    left: Point
    middle: Point
    right: Point


class RoadStrip:
    """Interpolate world-space BeamNG road sections by centerline distance."""

    def __init__(self, road_id: str, edges: Sequence[Mapping[str, Sequence[float]]]) -> None:
        self.road_id = road_id
        self._sections: list[CrossSection] = []
        self._stations: list[float] = []
        for edge in edges:
            section = CrossSection(_point(edge["left"]), _point(edge["middle"]), _point(edge["right"]))
            distance = 0.0
            if self._sections:
                distance = math.dist(self._sections[-1].middle[:2], section.middle[:2])
                if distance < 1e-4:
                    continue
            self._sections.append(section)
            self._stations.append((self._stations[-1] if self._stations else 0.0) + distance)
        if len(self._sections) < 2:
            raise ValueError("A road strip needs at least two distinct centerline points.")

    @property
    def length(self) -> float:
        return self._stations[-1]

    def project(self, point: Point) -> float | None:
        """Find the closest station without matching a different elevation."""
        best_distance, best_station = math.inf, None
        for i, section in enumerate(self._sections[:-1]):
            a, b = section.middle, self._sections[i + 1].middle
            dx, dy = b[0] - a[0], b[1] - a[1]
            fraction = max(0.0, min(1.0, ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy)
                                    / (dx * dx + dy * dy)))
            projected = _interpolate(a, b, fraction)
            if abs(projected[2] - point[2]) > 2.5:
                continue
            distance = math.dist(point, projected)
            if distance < best_distance:
                best_distance = distance
                best_station = self._stations[i] + fraction * (self._stations[i + 1] - self._stations[i])
        return best_station

    def section_at(self, station: float, direction: int = 1) -> tuple[CrossSection, tuple[float, float]]:
        station = max(0.0, min(self.length, station))
        index = bisect_right(self._stations, station) - 1
        if direction < 0 and index > 0 and station == self._stations[index]:
            index -= 1
        i = min(index, len(self._sections) - 2)
        a, b = self._sections[i:i + 2]
        step = self._stations[i + 1] - self._stations[i]
        t = (station - self._stations[i]) / step
        tangent = (direction * (b.middle[0] - a.middle[0]) / step,
                   direction * (b.middle[1] - a.middle[1]) / step)
        left, middle, right = (_interpolate(a.left, b.left, t), _interpolate(a.middle, b.middle, t),
                               _interpolate(a.right, b.right, t))
        if _offset(left, middle, tangent) < _offset(right, middle, tangent):
            left, right = right, left
        return CrossSection(left, middle, right), tangent


@dataclass(frozen=True)
class LaneObservation:
    """World-space geometry ordered along the road, with positive offsets to the travel left."""

    time: float
    status: str
    road_id: str | None = None
    lane_id: str | None = None
    road_offset_m: float | None = None
    lane_offset_m: float | None = None
    road_heading_rad: float | None = None
    preview_length_m: float = 0.0
    lane_center: tuple[Point, ...] = ()
    divider: tuple[Point, ...] = ()
    road_left: tuple[Point, ...] = ()
    road_right: tuple[Point, ...] = ()
    geometry_source: str = "estimated_from_road_edges"
    frame: str = "world"


class LanePublisher:
    """Keep the latest 10 Hz observation and retain the direction of the first valid pose."""

    def __init__(
        self, road: RoadStrip, *, verified_start: float, verified_end: float, vehicle_width: float,
    ) -> None:
        if not (0.0 <= verified_start < verified_end <= road.length
                and math.isfinite(vehicle_width) and vehicle_width > 0.0):
            raise ValueError("Expected a valid surveyed station range and vehicle width.")
        self.road = road
        self._start, self._end = verified_start, verified_end
        self._half_car = vehicle_width / 2
        self.latest: LaneObservation | None = None
        self._direction: int | None = None
        self._last_time: float | None = None

    def publish(self, state: VehicleState, *, z: float) -> LaneObservation | None:
        """Return a new observation when due. A simulation reset clears match history."""
        if not math.isfinite(state.time):
            raise ValueError("Lane observations require finite simulation time.")
        if self._last_time is not None and state.time < self._last_time:
            self.latest = None
            self._direction = None
        self._last_time = state.time
        if self.latest is not None and state.time - self.latest.time < PUBLISH_PERIOD - 1e-6:
            return None
        self.latest = self._observe(state, z)
        return self.latest

    @staticmethod
    def _has_two_sides(section: CrossSection, tangent: tuple[float, float]) -> bool:
        return (_offset(section.left, section.middle, tangent) > 0.0
                and _offset(section.right, section.middle, tangent) < 0.0)

    def _observe(self, state: VehicleState, z: float) -> LaneObservation:
        point = state.x, state.y, z
        if not all(map(math.isfinite, (*point, state.hx, state.hy))):
            return LaneObservation(state.time, "unknown")
        station = self.road.project(point)
        if station is None or not self._start <= station <= self._end:
            return LaneObservation(state.time, "unknown")

        direction = self._direction
        if direction is None:
            _, tangent = self.road.section_at(station)
            alignment = tangent[0] * state.hx + tangent[1] * state.hy
            if abs(alignment) < 0.5:
                return LaneObservation(state.time, "unknown")
            direction = 1 if alignment > 0 else -1

        section, tangent = self.road.section_at(station, direction)
        if not self._has_two_sides(section, tangent):
            return LaneObservation(state.time, "unknown")
        cross_track = _offset(point, section.middle, tangent)
        left_bound = _offset(section.left, section.middle, tangent)
        right_bound = _offset(section.right, section.middle, tangent)
        along_error = sum((point[i] - section.middle[i]) * tangent[i] for i in (0, 1))
        if abs(along_error) > 1.0 or not right_bound - 2 <= cross_track <= left_bound + 2:
            return LaneObservation(state.time, "unknown")

        self._direction = direction

        side = "left" if cross_track > 0.0 else "right"
        lane_id, lane_offset = None, None
        if not right_bound <= cross_track <= left_bound:
            status = "off_road"
        elif abs(cross_track) <= self._half_car:
            status = "straddling"
        else:
            status = side
            native_left = (side == "left") == (direction > 0)
            lane_id = f"{self.road.road_id}:{'left' if native_left else 'right'}"
            lane_offset = cross_track - 0.5 * (left_bound if side == "left" else right_bound)

        length = min(PREVIEW_METERS, self._end - station if direction > 0 else station - self._start)
        distances = [*(float(step) for step in range(math.ceil(length))), length]
        preview: list[CrossSection] = []
        valid_length = 0.0
        for distance in distances:
            road_section, road_direction = self.road.section_at(station + direction * distance, direction)
            if not self._has_two_sides(road_section, road_direction):
                break
            preview.append(road_section)
            valid_length = distance
        lane_center = tuple(
            _interpolate(row.middle, row.left if side == "left" else row.right, 0.5)
            for row in preview
        ) if lane_id is not None else ()
        return LaneObservation(
            time=state.time, status=status, road_id=self.road.road_id, lane_id=lane_id,
            road_offset_m=cross_track, lane_offset_m=lane_offset,
            road_heading_rad=math.atan2(tangent[1], tangent[0]), preview_length_m=valid_length,
            lane_center=lane_center, divider=tuple(row.middle for row in preview),
            road_left=tuple(row.left for row in preview), road_right=tuple(row.right for row in preview),
        )
