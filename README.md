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

The Johnson Valley trial configs select `pit_config: left_side`, which sets `side: -1` for both LINE_UP and the PIT approach. To return to the right-side approach, change `pit_config` to `default`.

Select the pursuer's recovery controller with `recovery_controller` in the scenario YAML under `Configs/`. `pd` is the default baseline and is implemented in [`controller/recovery.py`](controller/recovery.py).

Set `recovery_controller: mpc` to use the [linear MPC prototype](controller/mpc_recovery.py). In `LINE_UP`, the trial replans toward the moving line-up point beside Lead and passes the trajectory to MPC in `PATH_TRACKING` mode. Sustained predicted sideslip or yaw beyond the configured `lineup_max_slip` / `lineup_max_yaw_rate` limits transitions to `RECOVER`; a transient must persist for `lineup_slip_hold_time`. Recovery MPC targets Lead's forward speed within its 6–20 m/s model range, and uses a separate, higher acceleration cap for path tracking. If recovery speed falls below the MPC model's lower bound, it coasts while unstable and applies bounded throttle once stable enough to accelerate.

For `RECOVER` on a surveyed straight road segment, add an optional `recovery_lane` mapping with `origin: [x, y]` in world meters, `heading_deg` counterclockwise from world +x, and `half_width` in meters of usable space for the vehicle center. Without that mapping, recovery MPC holds a straight reference anchored at the pursuer's recovery-entry position. This local reference does not represent measured road edges.

The MPC uses provisional response coefficients. Calibrate steering, throttle, and braking against single-car BeamNG runs before interpreting results as lane recovery performance.

## Scenarios

| Scenario | Map | Pursue vs. lead | Config |
|---|---|---|---|
| [`jv_hw_1`](Scenarios/jv_hw_1/README.md) | Johnson Valley | Grand Marshal police vs. Cherrier FCV | `jv_hw_1_pit.yaml` |
| [`jv_hw_2`](Scenarios/jv_hw_2/README.md) | Johnson Valley | ETK 800 police vs. Ibishu Covet | `jv_hw_2_pit.yaml` |

To run a scenario that has no config, copy `Configs/jv_hw_2_pit.yaml` and change `scenario`, `level` and `prefab`.
