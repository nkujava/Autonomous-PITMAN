"""Run and plot a repeatable single-car waypoint test."""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from controller import VehicleState  # noqa: E402
from controller.planner import (  # noqa: E402
    SAMPLE_PERIOD, RecedingHorizonPlanner, TrajectorySample,
)
from controller.control import wrap_angle  # noqa: E402


GOAL = (20.0, 2.0)
REPLAN_STEPS = 4
DISTURBANCE_TIME = 3.0
SIDEWAYS_OFFSET = 0.7
NOMINAL_SPEED_RESPONSE = 0.85
STRESS_SPEED_RESPONSE = 0.75


@dataclass
class Trial:
    states: list[VehicleState]
    previews: list[tuple[VehicleState, tuple[TrajectorySample, ...]]]
    disturbance: tuple[VehicleState, VehicleState] | None = None
    arrived: bool = False
    failure: str | None = None

    @property
    def final_error(self) -> float:
        state = self.states[-1]
        return math.hypot(state.x - GOAL[0], state.y - GOAL[1])


def _step(
    state: VehicleState, sample: TrajectorySample, speed_response: float,
) -> tuple[VehicleState, float]:
    """Propagate a synthetic car with weaker steering and lagged speed response."""
    curvature = 0.92 * sample.curvature
    speed = state.forward_speed + speed_response * (sample.target_speed - state.forward_speed)
    travel = 0.5 * (state.forward_speed + speed) * SAMPLE_PERIOD
    turn = travel * curvature
    heading = wrap_angle(state.heading + turn)
    hx, hy = math.cos(heading), math.sin(heading)
    return VehicleState(
        sample.time,
        state.x + travel * math.cos(state.heading + turn * 0.5),
        state.y + travel * math.sin(state.heading + turn * 0.5),
        speed * hx, speed * hy, hx, hy,
    ), curvature


def run_trial(
    *, sideways_offset: float = 0.0, speed_response: float = NOMINAL_SPEED_RESPONSE,
) -> Trial:
    if not 0.0 < speed_response <= 1.0:
        raise ValueError("Speed response must be between zero and one.")
    planner = RecedingHorizonPlanner(*GOAL)
    state = VehicleState(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0)
    trial = Trial([state], [])
    curvature = 0.0
    for _ in range(80):
        result = planner.plan(state, previous_curvature=curvature)
        if result.failure is not None:
            trial.failure = result.failure
            return trial
        if result.arrived:
            trial.arrived = True
            return trial
        trial.previews.append((state, result.samples))
        for sample in result.samples[:REPLAN_STEPS]:
            state, curvature = _step(state, sample, speed_response)
            if sideways_offset and math.isclose(state.time, DISTURBANCE_TIME, abs_tol=1e-6):
                shifted = replace(state, y=state.y + sideways_offset)
                trial.disturbance = state, shifted
                trial.states.append(state)
                state = shifted
            trial.states.append(state)
    trial.failure = "The synthetic car did not stop within the waypoint tolerance."
    return trial


def save_plot(baseline: Trial, disturbed: Trial, stress: Trial, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    if disturbed.disturbance is None:
        raise ValueError("The disturbed run ended before the offset was applied.")
    before, after = disturbed.disturbance
    fig = plt.figure(figsize=(11.5, 7.0), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(2.3, 1))
    position = fig.add_subplot(grid[0, :])
    error = fig.add_subplot(grid[1, 0])
    detail = fig.add_subplot(grid[1, 1])
    fig.suptitle("Fixed-waypoint planner · offline single-car test", fontsize=16, fontweight="bold")
    tolerance = RecedingHorizonPlanner(*GOAL).limits.goal_tolerance
    cases = (
        (baseline, "Baseline", "#62748b", "--"),
        (disturbed, "Sideways drift", "#1763a6", "-"),
        (stress, "Drift + slower speed response", "#972f46", "-."),
    )

    def draw_path(axis, states, **kwargs):
        axis.plot([s.x for s in states], [s.y for s in states], **kwargs)

    for trial, label, color, style in cases:
        split = trial.states.index(trial.disturbance[1]) if trial.disturbance else len(trial.states)
        draw_path(position, trial.states[:split], color=color, linestyle=style, label=label, linewidth=1.8)
        draw_path(position, trial.states[split:], color=color, linestyle=style, linewidth=1.8)
    before_plan = next(item for item in reversed(disturbed.previews) if item[0].time < before.time - 1e-6)
    after_plan = next(item for item in disturbed.previews if item[0] == after)
    for (start, samples), color, label in (
        (before_plan, "#bc6b20", "2 s forecast before drift"),
        (after_plan, "#21855e", "2 s forecast after replanning"),
    ):
        draw_path(position, (start, *samples), color=color, linestyle=":", linewidth=2, label=label)
    position.plot([before.x, after.x], [before.y, after.y], color="#bc6b20", marker="o",
                  markersize=4, linestyle=":", zorder=5)
    position.annotate(f"{after.y - before.y:+.1f} m sideways offset", (after.x, after.y),
                      xytext=(6, 14), textcoords="offset points", color="#8b4a14")
    position.scatter(0, 0, s=28, color="#182230", zorder=6)
    position.annotate("Start", (0, 0), xytext=(5, -14), textcoords="offset points")
    position.scatter(*GOAL, s=86, color="#182230", marker="*", label="Waypoint", zorder=7)
    position.set(xlabel="World x (m)", ylabel="World y (m)")
    position.set_aspect("equal", adjustable="datalim")
    position.margins(x=0.035, y=0.24)
    position.legend(loc="upper left", ncol=3, fontsize=8.5)

    for trial, _, color, style in cases:
        final = trial.states[-1]
        marker = "o" if trial.arrived else "X"
        distances = [math.hypot(s.x - GOAL[0], s.y - GOAL[1]) for s in trial.states]
        error.plot([s.time for s in trial.states], distances, color=color, linestyle=style, linewidth=2)
        error.scatter(final.time, distances[-1], color=color, marker=marker, s=25, zorder=5)
        draw_path(detail, trial.states[-18:], color=color, linestyle=style, linewidth=1.8)
        detail.scatter(final.x, final.y, color=color, marker=marker, s=48, zorder=6)
    error.axhspan(0.0, tolerance, color="#21855e", alpha=0.15, label=f"Within {tolerance:.1f} m")
    error.axvline(after.time, color="#bc6b20", linestyle=":", label="Disturbance")
    error.set(xlabel="Simulation time (s)", ylabel="Distance to waypoint (m)", ylim=(0, None))
    error.legend(loc="upper right", ncol=2, fontsize=8.5)

    detail.add_patch(Circle(GOAL, tolerance, fill=False, edgecolor="#21855e", linestyle="--"))
    detail.scatter(*GOAL, s=64, color="#182230", marker="*", zorder=7)
    detail.set(title="Waypoint close-up", xlabel="World x (m)", ylabel="World y (m)",
               xlim=(19.35, 20.7), ylim=(1.5, 2.5))
    detail.set_aspect("equal")
    if stress.failure is not None:
        detail.annotate("Overshoot", (stress.states[-1].x, stress.states[-1].y),
                        xytext=(4, 16), textcoords="offset points", color="#972f46", fontsize=8)

    for axis in (position, error, detail):
        axis.grid(color="#dce4ec", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts" / "planner_position.png")
    args = parser.parse_args()
    baseline = run_trial()
    disturbed = run_trial(sideways_offset=SIDEWAYS_OFFSET)
    stress = run_trial(sideways_offset=SIDEWAYS_OFFSET, speed_response=STRESS_SPEED_RESPONSE)
    save_plot(baseline, disturbed, stress, args.output)
    for name, trial in (("Baseline", baseline), ("Disturbed", disturbed), ("Lag stress", stress)):
        final = trial.states[-1]
        outcome = "arrived" if trial.arrived else f"failed ({trial.failure})"
        print(f"{name}: {outcome} at {final.time:.2f} s, "
              f"{trial.final_error:.3f} m from the waypoint at {final.speed:.3f} m/s.")
    print(f"Plot: {args.output.resolve()}")


if __name__ == "__main__":
    main()
