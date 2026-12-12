# Physics tuning study

The extended study ([../extended-study/README.md](../extended-study/README.md)) found that the GRU gave slightly
more timely warnings and fewer uncredited alerts than Direct Physics. The GRU's network had been searched with
about 1,600 screened settings. Direct Physics had only nine fixed variants: three assumed noise levels times
three forecast sizes. This study gives Direct Physics a search with a comparable budget on the same
development data. It then freezes a new test with new trajectory seeds. The GRU and its rules are carried over
from the extended study unchanged.

Status: frozen on 2026-12-12 at 01:10 UTC (`protocol.json`, SHA-256
`c762ea8f3a44b32fea6cf38ea66a02ee6d0cd27ab86c4b137dad2b7bc602bf3d`). The final test has not been run; it waits
for a person to read the protocol.

## What is searched

`physics.py` exposes every part of Direct Physics as a knob. With the default knobs it reproduces the earlier
Direct Physics scores exactly.

| Part | Knobs |
| --- | --- |
| State estimator (windowed extended Kalman filter) | assumed sensor noise (continuous, 5% to 40%); prior covariance scale; process noise on position and velocity; covariance inflation before the forecasts; number of past readings (4 to 16) |
| Forecast points | scheme: scrambled Sobol, pseudo-random, unscented sigma points, Gauss-Hermite; number of points (8 to 256); sampled damping and drive amplitude (relative spread) |
| Score | first and last counted step of the first entry; a per-step weight tilt; partial credit for near misses by their distance to the barrier |

A calibration layer (logistic regression on the score's log-odds, the central forecast and the posterior spread)
is fitted on a separate split of 24 new settings. It is reported as a hybrid, because it is no longer pure physics.

## Stages (`tune.py`)

1. **screen**: mixed-integer differential evolution over the 15 knobs, 60 candidates per generation for 25
   generations (about 1,560 evaluations, similar to the GRU's 1,584 screened settings). Each evaluation reruns
   the estimator and the forecasts on the development splits. It is ranked with the earlier start/stop rule grid
   at a cap of four uncredited alerts per 100 drive periods. The earlier variants are in the first generation.
2. **promote**: the best 12 candidates and the earlier variants, rescored with two more sets of forecast points.
3. **rerank**: the best 6 promoted candidates and the earlier variants, each with the full alert rule family at
   cap 4. The best is frozen, even if it is an earlier variant.
4. **hybrid**: the calibration layer, fitted on the fit split.
5. **alerts**: the extended study's full rule search (grid, random rules, differential evolution, robustness to
   nudges, 50 development resamples, lead-protected rule) at caps 2 to 5. It runs for the tuned physics score,
   its combination with the GRU, and the hybrid.
6. **freeze**: `protocol.json`, with the same 15 test settings as the extended study and new seeds
   (917100-917108 in range, 917200-917205 out of range).

`run_all.sh` runs these and stops at the freeze. `final_test.py` runs only with `--confirm` set to the SHA-256
of `protocol.json`, after a person has read it.

## Files

- `inputs.py`: the readings behind each forecast origin, for the development splits, the fit split and the test
- `physics.py`: Direct Physics with every knob exposed; the calibration layer
- `rules.py`: the extended study's alert rule search, with the physics score named by the caller
- `tune.py`: the stages above
- `final_test.py`: the re-test
- `run_all.sh`: the development run, up to the freeze

The data cache (`data/`, about 0.1 GB before the test) is not committed.
