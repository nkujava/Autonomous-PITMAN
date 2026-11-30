# Autonomous-PITMAN

BeamNG.tech simulation of an autonomous police car performing a PIT maneuver and recovering afterwards. All vehicle state comes from simulator ground truth; there's no perception.

## Setup and run

From the repository root:

```powershell
py -V:3.12 -m pip install -r requirements.txt
py -V:3.12 Scripts/run_trials.py Configs/jv_hw_2_pit.yaml
py -V:3.12 -m unittest discover tests          # offline tests, no simulator needed
```
## PIT controller (`controller/`)

`pit_state_machine.py` drives the police car through these states:

`CHASE` → `LINE_UP` → `PIT` → `RECOVER` → `LINE_UP` (lead still moving) or `STOP` (lead stopped)

- **CHASE:** BeamNG's chase AI drives while the police car is more than 5 m from the line-up point. It returns only after 1 s more than 15 m back, and not within 5 s of a collision with lead (`chase_cooldown`).
- **LINE_UP:** matches lead's speed beside its rear quarter.
- **PIT:** steers into lead with rising throttle until it predicts its own loss of control.
- **RECOVER:** damps yaw and matches lead's speed. While lead is under 10 mph it never accelerates; it brakes and waits until lead passes 12 mph again.
- **STOP:** ends once lead's speed is about 0 after at least one PIT attempt.

All tunable parameters are in `controller/configs/*.yaml`, with angles in degrees. `pit_trial.py` runs the simulator loop.

The JV HW 1 trial config selects `pit_config: right_side`: approach behind and to the Lead's right, match speed beside its rear, then enter PIT. JV HW 2 remains on `left_side`.

Select the pursuer's recovery controller with `recovery_controller` in the scenario YAML under `Configs/`. `pd` is the default baseline and is implemented in [`controller/recovery.py`](controller/recovery.py).

Set `recovery_controller: mpc` to use the [linear MPC prototype](controller/mpc_recovery.py). In `LINE_UP`, the trial replans toward a moving waypoint and passes the trajectory to MPC in `PATH_TRACKING` mode. The planner waypoint stays forward along the safe side-offset line even after the staging point passes behind the pursuer; the state machine still uses its actual rear-stage and speed-match geometry for phase changes and PIT entry. State-machine steering also keeps a forward lookahead near a passed waypoint instead of turning back toward it. The left-side setup hands off from CHASE within 20 m only after the pursuer is moving and still behind the Lead's footprint; it keeps the default effectively uncapped chase speed. LINE_UP first targets a staging point behind the Lead and does not hand control back to CHASE while that staging waypoint is active; after staging, its closing-speed limit is 8 m/s. PIT entry also requires the vehicles to remain outside the estimated lateral footprint-overlap margin throughout the alignment hold. Before contact, yaw-only PIT warnings are deferred for `pit_contact_grace_time` (0.6 s by default), with an immediate exit for extreme yaw; sideslip and heading warnings are not deferred. The planner uses 1.5 m/s² acceleration and 6.0 m/s² lateral-acceleration limits. During RECOVER, the trial samples BeamNG's nearest road segment and supplies its centerline point and tangent to MPC; usable half-width is estimated from a 7 m road width minus half the pursuer width. The reference is sampled every 0.5 s, so it remains a local straight approximation on curved roads. If road data is unavailable, the vehicle brakes rather than using its off-road entry pose as a lane. An unstable recovery that exceeds its timeout now goes to controlled STOP rather than resuming LINE_UP. These changes are tested offline but still require a successful BeamNG trial.

The LINE_UP planner accepts speeds up to 40 m/s so it does not reject a handoff merely because the pursuer is above the MPC's 30 m/s model ceiling. The MPC remains limited to 6–30 m/s; above that range, or when the planned samples exceed its path-reference envelope, LINE_UP explicitly uses the state-machine steering and speed controller until the MPC can accept the path. This avoids claiming high-speed MPC support or silently imposing a 30 m/s speed cap. The MPC model updates its speed linearization in 2 m/s increments and uses a provisional ETK 800 fit above 18 m/s derived from single-car BeamNG telemetry around 18–21 m/s; applying it up to 30 m/s is extrapolation. A preliminary BeamNG test tracked a path up to 24.1 m/s without fallback, but recovery did not hold its configured stability thresholds at either 23.7 m/s or the 12 m/s requested-speed comparison, so recovery behavior is not yet validated. Runtime logs identify `PATH_TRACKING` and `RECOVERY` mode switches, fallback routes, and the bound/reason when a fallback occurs.

For `RECOVER` on a surveyed straight road segment, add an optional `recovery_lane` mapping with `origin: [x, y]` in world meters, `heading_deg` counterclockwise from world +x, and `half_width` in meters of usable space for the vehicle center. Without that mapping, recovery MPC holds a straight reference anchored at the pursuer's recovery-entry position. This local reference does not represent measured road edges.

The MPC uses provisional response coefficients. Calibrate steering, throttle, and braking against single-car BeamNG runs before interpreting results as lane recovery performance.

## Scenarios

| Scenario | Map | Pursue vs. lead | Config |
|---|---|---|---|
| [`jv_hw_1`](Scenarios/jv_hw_1/README.md) | Johnson Valley | Grand Marshal police vs. Cherrier FCV | `jv_hw_1_pit.yaml` |
| [`jv_hw_2`](Scenarios/jv_hw_2/README.md) | Johnson Valley | ETK 800 police vs. Ibishu Covet | `jv_hw_2_pit.yaml` |

To run a scenario that has no config, copy `Configs/jv_hw_2_pit.yaml` and change `scenario`, `level` and `prefab`.
