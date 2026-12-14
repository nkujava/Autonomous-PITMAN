# Autonomous-PITMAN

BeamNG.tech simulation of an autonomous police car performing a PIT maneuver and recovering afterwards. All vehicle state comes from simulator ground truth; there's no perception.

## Setup and run

From the repository root:

```powershell
py -V:3.13 -m pip install -r requirements.txt
py -V:3.13 Scripts/run_trials.py Configs/jv_hw_2_pit.yaml
py -V:3.13 -m unittest discover -s tests -v    # offline tests, no simulator needed
```
## PIT controller (`controller/`)

`pit_state_machine.py` drives the police car through these states:

`CHASE` → `LINE_UP` → `PIT` → `RECOVER` → `LINE_UP` (lead still moving) or `STOP` (lead stopped)

- **CHASE:** BeamNG's chase AI drives while the police car is farther than `chase_distance` from the line-up point (`5.0 m` default, `20.0 m` in `left_side`/`right_side` with `chase_handoff_min_speed: 6.0 m/s`). It returns only after `chase_reenter_hold` past `chase_distance + chase_hysteresis`, and not within `5 s` of a collision with lead (`chase_cooldown`).
- **LINE_UP:** stages behind the Lead, then closes toward the rear-quarter point with a distance-based speed profile that tapers toward the Lead's speed as it approaches. MPC aims ahead at the moving Lead target; the state machine only enters PIT after tighter position and speed tolerances hold for `entry_hold_time`.
- **PIT:** steers into lead with rising throttle until it predicts its own loss of control.
- **RECOVER:** damps yaw and matches lead's speed. While lead is under 10 mph it never accelerates; it brakes and waits until lead passes 12 mph again.
- **STOP:** ends once lead's speed is about 0 after at least one PIT attempt.

All tunable parameters are in `controller/configs/*.yaml`, with angles in degrees. `pit_trial.py` runs the simulator loop.

The JV HW 1 trial config selects `pit_config: right_side`: approach behind and to the Lead's right, match speed beside its rear, then enter PIT. JV HW 2 selects `pit_config: auto_side` (`side_mode: auto`), which picks Lead's open road flank from a rolling window (Lead left of road → pit right, Lead right of road → pit left) and waits in rear-side staging before committing to one side when Lead weaves across the center.

Select the pursuer's recovery controller with `recovery_controller` in the scenario YAML under `Configs/`. `pd` is the default baseline and is implemented in [`controller/recovery.py`](controller/recovery.py).

Set `recovery_controller: mpc` to use the [linear MPC controller](controller/mpc_recovery.py). In `LINE_UP`, the trial replans toward a projected moving waypoint and passes the trajectory to MPC in `PATH_TRACKING` mode. During the final approach the planner targets the actual rear-quarter position, projected 0.75 s ahead using the Lead's measured velocity, and its speed profile tapers the closing allowance toward zero at the point. The state machine independently requires speed error <= 0.5 m/s, longitudinal error <= 0.75 m, lateral error <= 0.6 m, heading tolerance, and no footprint overlap before PIT entry. State-machine LINE_UP steering uses a speed-scaled preview (`lineup_lookahead_time`, default 0.75 s) so high-speed fallbacks do not make sharp turns from the low-speed lookahead. MPC `PATH_TRACKING` also tapers steering slew above 15 m/s, and `RECOVERY` tapers steering slew above 30 m/s. The trial reports peak LINE_UP speed, yaw rate, `speed × yaw rate` lateral-acceleration proxy, and steering magnitude for BeamNG tuning. The `left_side` setup hands off from CHASE within 20 m only after the pursuer is moving (`>= 6.0 m/s`) and still behind the Lead's footprint. LINE_UP first targets a staging point behind the Lead and does not hand control back to CHASE while that staging waypoint is active; after staging, its closing-speed limit is 8 m/s. PIT entry also requires the vehicles to remain outside the estimated lateral footprint-overlap margin throughout the alignment hold. Before contact, yaw-only PIT warnings are deferred for `pit_contact_grace_time` (0.6 s by default), with an immediate exit for extreme yaw; sideslip and heading warnings are not deferred. The LINE_UP planner uses `max(lineup_terminal_acceleration, 3.0)` m/s² (`3.0 m/s²` default, matching `MAX_PATH_TRACKING_THROTTLE = 1.0`) acceleration and 2.5 m/s² deceleration limits with 6.0 m/s² lateral-acceleration limits, while `RECOVERY` throttle remains capped at `0.5`. During RECOVER, the trial samples BeamNG's nearest road segment and supplies its centerline point and tangent to MPC; usable half-width is estimated from a 7 m road width minus half the pursuer width. The reference is sampled every 0.5 s, so it remains a local straight approximation on curved roads. If road data is unavailable, the vehicle brakes rather than using its off-road entry pose as a lane. An unstable recovery that exceeds its timeout goes to controlled STOP rather than resuming LINE_UP.

By default (`jv_hw_1` / Grand Marshal), the LINE_UP planner accepts speeds up to 40 m/s while the 5-state MPC covers 6–30 m/s (outside that envelope, LINE_UP falls back to state-machine control). When the Pursuer is `etk800` (`jv_hw_2`), MPC selects a 6-state ETK 800 steering-lag model (`_etk800_prediction_model`) linearized in 2 m/s increments and parameterized across 10–45 m/s, scaling steering/jerk weights at higher speeds. [`Scenarios/jv_hw_2/pit.py`](Scenarios/jv_hw_2/pit.py) enables the extended 45 m/s (~100.7 mph) envelope for both `LINE_UP` and `RECOVER`, and [`Configs/jv_hw_2_pit_90mph.yaml`](Configs/jv_hw_2_pit_90mph.yaml) tests a 90 mph Lead with a 44 m/s MPC cap for both modes. Runtime logs identify `PATH_TRACKING` and `RECOVERY` mode switches, fallback routes, bounds, and LINE_UP peak speed/yaw/steering metrics.

Trial artifacts in `artifacts/runs/*/samples.csv` include every control-tick sample from CHASE through STOP, with both vehicles' world positions, velocities, and headings. `relative_longitudinal_m` and `relative_lateral_m` describe the Pursuer relative to the Lead's heading frame; `lineup_phase` distinguishes rear-side staging from speed matching, and `pit_entry` marks the exact sample where the state machine enters PIT. The nearest-road centerline and estimated usable half-width are also logged. During `LINE_UP`, a road-edge guard intervenes with inward steering/braking only when predicted positions or planned horizon waypoints approach the estimated 7 m physical corridor edge, without resisting normal PIT entry inside the road. RECOVER-specific controller and road-reference fields are populated during recovery.

For `RECOVER` on a surveyed straight road segment, add an optional `recovery_lane` mapping with `origin: [x, y]` in world meters, `heading_deg` counterclockwise from world +x, and `half_width` in meters of usable space for the vehicle center. Without that mapping, recovery MPC holds a straight reference anchored at the pursuer's recovery-entry position. This local reference does not represent measured road edges.

The MPC uses provisional response coefficients. Calibrate steering, throttle, and braking against single-car BeamNG runs before interpreting results as lane recovery performance.

## Single-car controller equations and recovery states

The fixed-waypoint and road-recovery tests use a linear model predictive controller (MPC). It solves at 20 Hz with 20 prediction steps, giving it a 1 s horizon. `PATH_TRACKING` follows timestamped trajectory samples. `RECOVERY` stabilizes the vehicle and can track a return path once the vehicle settles.

### Vehicle state

Let $(x,y)$ be the vehicle position in world meters, $(v_x,v_y)$ its world velocity, and $\psi$ its heading measured counterclockwise from world $+x$. The local road reference has origin $(x_0,y_0)$ and heading $\psi_r$.

| MPC state | Calculation | Meaning |
|---|---|---|
| $e_y$ | $-(x-x_0)\sin\psi_r+(y-y_0)\cos\psi_r$ | Cross-track error in meters, positive to the left of the road reference |
| $e_\psi$ | $\operatorname{wrap}(\psi-\psi_r)$ | Road-relative heading error in radians |
| $v_\perp$ | $-v_x\sin\psi+v_y\cos\psi$ | Lateral speed in the vehicle's frame, in m/s |
| $r$ | $\operatorname{wrap}(\psi_k-\psi_{k-1})/\Delta t$ | Measured yaw rate in rad/s |
| $e_v$ | $v_\parallel-v_{\mathrm{ref}}$ | Forward speed error in m/s, with $v_\parallel=v_x\cos\psi+v_y\sin\psi$ |

Sideslip $\beta=\operatorname{atan2}(v_\perp,v_\parallel)$ is used for the stability and throttle checks. The smooth recovery model, calibrated waypoint model, and ETK 800 vehicle model (`vehicle_model="etk800"`) also carry the previous steering command $\delta_{k-1}$ as a sixth state to account for steering response lag.

### Steering and acceleration

The inputs are normalized steering $\delta$ and commanded longitudinal acceleration $a$. Positive BeamNG steering turns right. Over each solve the MPC predicts the state $\mathbf{z}=[e_y,e_\psi,v_\perp,r,e_v]^\top$ using $\mathbf{z}_{k+1}=A\mathbf{z}_k+B\mathbf{u}_k$ with $\mathbf{u}=[\delta,a]^\top$. The six-state models append $\delta_{k-1}$ to $\mathbf{z}_k$. A planned sample supplies position, heading, curvature $\kappa$, and target speed $v_{\mathrm{path}}$. Its yaw-rate reference is $r^\star=\kappa v_{\mathrm{path}}$.

$$
\min_{\mathbf{u},\,s\ge 0}
\sum_{k=0}^{N-1}
\left[
 \left\|\mathbf{z}_{k+1}-\mathbf{z}_{k+1}^{\star}\right\|_Q^2
 + \left\|\mathbf{u}_k\right\|_R^2
 + \left\|\mathbf{u}_k-\mathbf{u}_{k-1}\right\|_S^2
 + 40s_k^2 + \lambda_k s_k
\right]
$$

$Q$ weights state tracking error, $R$ weights input effort, and $S$ penalizes changes in input. The solver limits steering magnitude, steering change per tick, and acceleration (capped at `throttle <= 1.0` in `PATH_TRACKING`, `throttle <= 0.5` in `RECOVERY`, and `brake <= 0.30`). At a step covered by the road preview, it applies the soft bounds $e_{y,\min,k}-s_k\le e_{y,k+1}\le e_{y,\max,k}+s_k$ with $\lambda_k=200$. The slack $s_k$ lets the solver look for a correction even when a road-edge violation is already predicted. Each tick applies the first input and solves again from the next measured state. Acceleration maps to throttle as $\max(a,0)/3$ and brake as $\max(-a,0)/6$, using empirical actuator gains. See the [MPC implementation](controller/mpc_recovery.py) and the [standalone steering model](Scripts/waypoint_mpc.py).

The baseline PD heading hold uses $\delta=\operatorname{clip}(k_\psi e_\psi+k_r r,-\delta_{\max},\delta_{\max})$. The heading term corrects alignment and the yaw-rate term damps rotation. See the [PD implementation](controller/recovery.py).

### Road-aware recovery phases

The standalone Johnson Valley test publishes up to 30 m of verified road geometry at 10 Hz. Recovery uses the two outer road edges, with a margin for the vehicle footprint and map uncertainty. The right-lane target is the midpoint between the divider and the right outer edge in the direction of travel.

| Phase in telemetry | Behavior |
|---|---|
| `disturbance` | The test harness applies a short steering input to create a repeatable disturbance. |
| `stabilize` | The MPC damps rotation and lateral motion. The divider can be crossed while the car settles. A missing or infeasible return path keeps the controller in stabilization. |
| `return_right` | After the stable hold, the receding-horizon planner generates a path toward the right lane and the MPC tracks it. Renewed instability returns the controller to `stabilize`. |
| `right_lane` | Once the car is settled within 0.35 m of the right-lane center and its heading error is within 4°, the MPC holds the right-lane reference. |
| `geometry_unavailable` | The runner uses its existing stabilization reference when fresh, verified road geometry is unavailable. |

The default return gate requires yaw rate within 8°/s, heading error within 10°, and sideslip within 4° for 0.5 s while the car is within the model's speed range. The return phase uses wider release thresholds so normal steering corrections can continue. See the [recovery phase logic](controller/road_recovery.py).

`run_mpc_recovery.py --waypoint-only` runs the fixed-waypoint test. `run_road_recovery.py --case divider` compares recovery profiles. Both write a unique folder under `artifacts/runs/` with `samples.csv`, `transitions.csv`, `summary.json`, and the full `report.json`.

## Scenarios

| Scenario | Map | Pursue vs. lead | Config |
|---|---|---|---|
| [`jv_hw_1`](Scenarios/jv_hw_1/README.md) | Johnson Valley | Grand Marshal police vs. Cherrier FCV | `jv_hw_1_pit.yaml` |
| [`jv_hw_2`](Scenarios/jv_hw_2/README.md) | Johnson Valley | ETK 800 police vs. Ibishu Covet (up to 45 m/s MPC) | `jv_hw_2_pit.yaml` |
| [`jv_hw_2`](Scenarios/jv_hw_2/README.md) | Johnson Valley | Same cars, 90 mph Lead (44 m/s MPC) | `jv_hw_2_pit_90mph.yaml` |

To run a scenario that has no config, copy `Configs/jv_hw_2_pit.yaml` and change `scenario`, `level` and `prefab`.
