# jv_hw_2: Johnson Valley highway, faster police car

Same map, spawn points and route as [`jv_hw_1`](../jv_hw_1/README.md), with different cars:

| | Car | Stock figures |
|---|---|---|
| `pursue` | ETK 800 854 police (`etk800/854_police_A`) | AWD, 1696 kg, 0–60 mph 6.1 s, 151 mph |
| `lead` | Ibishu Covet DXi auto (`covet/DXi_A`) | FWD, 1046 kg, 0–60 mph 11.1 s, 114 mph |

```powershell
py -V:3.12 Scripts/run_trials.py Configs/jv_hw_2_pit.yaml
```

With `manual: n`, lead's AI drives the same route as `jv_hw_1`: up to 60 mph in `limit` mode, in lane. `manual: y` and **R** work as in `jv_hw_1`.

For the experimental high-speed check, run `Configs/jv_hw_2_pit_90mph.yaml`. It uses the same vehicles and route with a 90 mph Lead and a 44 m/s LINE_UP MPC limit. This extrapolates the provisional vehicle model well beyond its calibration range and may lose control; RECOVER remains capped at 30 m/s.
