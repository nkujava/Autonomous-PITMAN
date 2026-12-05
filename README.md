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
- **LINE_UP:** stages behind the Lead, then closes toward the rear-quarter point with a distance-based speed profile that tapers toward the Lead's speed as it approaches. MPC aims ahead at the moving Lead target; the state machine only enters PIT after tighter position and speed tolerances hold for `entry_hold_time`.
- **PIT:** steers into lead with rising throttle until it predicts its own loss of control.
- **RECOVER:** damps yaw and matches lead's speed. While lead is under 10 mph it never accelerates; it brakes and waits until lead passes 12 mph again.
- **STOP:** ends once lead's speed is about 0 after at least one PIT attempt.

All tunable parameters are in `controller/configs/*.yaml`, with angles in degrees. `pit_trial.py` runs the simulator loop.

The JV HW 1 trial config selects `pit_config: right_side`: approach behind and to the Lead's right, match speed beside its rear, then enter PIT. JV HW 2 remains on `left_side`.

Select the pursuer's recovery controller with `recovery_controller` in the scenario YAML under `Configs/`. `pd` is the default baseline and is implemented in [`controller/recovery.py`](controller/recovery.py).

Set `recovery_controller: mpc` to use the [linear MPC prototype](controller/mpc_recovery.py). In `LINE_UP`, the trial replans toward a projected moving waypoint and passes the trajectory to MPC in `PATH_TRACKING` mode. During the final approach the planner targets the actual rear-quarter position, projected 0.75 s ahead using the Lead's measured velocity, and its speed profile tapers the closing allowance toward zero at the point. The state machine independently requires speed error <= 0.5 m/s, longitudinal error <= 0.75 m, lateral error <= 0.6 m, heading tolerance, and no footprint overlap before PIT entry. State-machine LINE_UP steering uses a speed-scaled preview (`lineup_lookahead_time`, default 0.75 s) so high-speed MPC-envelope fallbacks do not make sharp turns from the low-speed lookahead. MPC `PATH_TRACKING` also tapers steering slew above 15 m/s; the RECOVER steering slew is unchanged. The trial reports peak LINE_UP speed, yaw rate, `speed × yaw rate` lateral-acceleration proxy, and steering magnitude for BeamNG tuning. The left-side setup hands off from CHASE within 20 m only after the pursuer is moving and still behind the Lead's footprint; it keeps the default effectively uncapped chase speed. LINE_UP first targets a staging point behind the Lead and does not hand control back to CHASE while that staging waypoint is active; after staging, its closing-speed limit is 8 m/s. PIT entry also requires the vehicles to remain outside the estimated lateral footprint-overlap margin throughout the alignment hold. Before contact, yaw-only PIT warnings are deferred for `pit_contact_grace_time` (0.6 s by default), with an immediate exit for extreme yaw; sideslip and heading warnings are not deferred. The LINE_UP planner uses 2.0 m/s² acceleration and 2.5 m/s² deceleration limits with 6.0 m/s² lateral-acceleration limits. During RECOVER, the trial samples BeamNG's nearest road segment and supplies its centerline point and tangent to MPC; usable half-width is estimated from a 7 m road width minus half the pursuer width. The reference is sampled every 0.5 s, so it remains a local straight approximation on curved roads. If road data is unavailable, the vehicle brakes rather than using its off-road entry pose as a lane. An unstable recovery that exceeds its timeout now goes to controlled STOP rather than resuming LINE_UP. These changes are tested offline but still require a successful BeamNG trial.

By default, the LINE_UP planner accepts speeds up to 40 m/s while MPC path tracking and RECOVER remain limited to 6–30 m/s; outside the active MPC envelope, LINE_UP uses state-machine control. The MPC model updates its speed linearization in 2 m/s increments and uses a provisional ETK 800 fit above 18 m/s derived from single-car BeamNG telemetry around 18–21 m/s, so even the standard 30 m/s ceiling is partly extrapolated. `Configs/jv_hw_2_pit_90mph.yaml` is a deliberately experimental test: it runs the same JV HW 2 setup with a 90 mph Lead and extends LINE_UP path tracking to 44 m/s (about 98.5 mph), with RECOVER still capped at 30 m/s. The high-speed fit is uncalibrated and can cause loss of control; this test is for observing the failure mode, not evidence that 90 mph MPC operation is safe or supported. Runtime logs identify `PATH_TRACKING` and `RECOVERY` mode switches, fallback routes, bounds, and LINE_UP peak speed/yaw/steering metrics. A preliminary BeamNG test tracked a path up to 24.1 m/s without fallback, but recovery did not hold its configured stability thresholds at either 23.7 m/s or the 12 m/s requested-speed comparison, so recovery behavior is not yet validated.

Trial artifacts in `artifacts/runs/*/samples.csv` include every control-tick sample from CHASE through STOP, with both vehicles' world positions, velocities, and headings. `relative_longitudinal_m` and `relative_lateral_m` describe the Pursuer relative to the Lead's heading frame; `lineup_phase` distinguishes rear-side staging from speed matching, and `pit_entry` marks the exact sample where the state machine enters PIT. The nearest-road centerline and estimated usable half-width are also logged. LINE_UP applies a braking/steering guard when its predicted position or planned path approaches the estimated road edge. This guard uses BeamNG's nearest road centerline and a fixed 7 m road-width estimate; it is a conservative correction, not surveyed boundary data. RECOVER-specific controller and road-reference fields are populated during recovery.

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

Sideslip $\beta=\operatorname{atan2}(v_\perp,v_\parallel)$ is used for the stability and throttle checks. The smooth recovery model and calibrated waypoint model also carry the previous steering command as a sixth state to account for steering response lag.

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

$Q$ weights state tracking error, $R$ weights input effort, and $S$ penalizes changes in input. The solver limits steering magnitude, steering change per tick, and acceleration. At a step covered by the road preview, it applies the soft bounds $e_{y,\min,k}-s_k\le e_{y,k+1}\le e_{y,\max,k}+s_k$ with $\lambda_k=200$. The slack $s_k$ lets the solver look for a correction even when a road-edge violation is already predicted. Each tick applies the first input and solves again from the next measured state. Acceleration maps to throttle as $\max(a,0)/3$ and brake as $\max(-a,0)/6$, using empirical actuator gains. See the [MPC implementation](controller/mpc_recovery.py) and the [standalone steering model](Scripts/waypoint_mpc.py).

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
| [`jv_hw_2`](Scenarios/jv_hw_2/README.md) | Johnson Valley | ETK 800 police vs. Ibishu Covet | `jv_hw_2_pit.yaml` |
| [`jv_hw_2`](Scenarios/jv_hw_2/README.md) | Johnson Valley | Same cars, 90 mph experimental Lead | `jv_hw_2_pit_90mph.yaml` |

To run a scenario that has no config, copy `Configs/jv_hw_2_pit.yaml` and change `scenario`, `level` and `prefab`.
