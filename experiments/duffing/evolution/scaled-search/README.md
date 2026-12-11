# Scaled search of network settings

This search screened many more settings for the gated recurrent unit (GRU) than the earlier searches, which used 76 training trials. It used the training, calibration and selection splits of the [evolution study](../README.md). It generated no test data. See [Terms and measurements](../../TERMS.md) for the scoring rules.

Its frozen test (`run_test.py`) was not run. The [extended study](../extended-study/README.md) replaced it. The extended study's final test scored this search's two frozen rules as an exploratory comparison.

## Procedure

1. **Screening.** Mixed-integer differential evolution searched 11 settings: width (8 to 128 units), past readings (4 to 16), network inputs (readings only, single forecast, Chebyshev forecasts or direct forecasts), output head (3 or 17 classes), a separate high-noise training set, one or two layers, batch size (64 to 512), dropout (0 to 0.3), and the logarithms of the learning rate, weight decay and positive-class weight. It screened 1,584 settings (44 per generation) with one seed and 6 epochs each.
2. **Promotion.** The best 24 settings were trained again with four seeds (931301 to 931304) and 14 epochs. Each was ranked by the objective of the mean score of its four seeds.
3. **Alert rules.** Every setting was scored with its best start and stop rule from a grid of 21 gaps (0 to 0.5) and 12 persistence values (1 to 12). Direct Physics 64 was tuned with the same grid.
4. **Freeze.** `search.py` wrote `protocol.json` and kept only the winner's checkpoints.

The objective was 0.65 times the timely recall on the selection split plus 0.35 times the recall on its high-noise, damping-bias copy. It subtracted 0.045 times the uncredited alerts per 100 drive periods above five (weighted the same way) and 0.1 times the Brier score. The threshold was set on the calibration split at no more than four uncredited alerts per 100 drive periods. Each trial was appended to `trials.jsonl`, so the search resumed after the container restarted.

The gap and persistence grids were widened during development after a trial Direct Physics 64 rule reached the edge of the first grid.

## Results on development data

| Rank | Settings | Objective of the four-seed mean |
| ---: | --- | ---: |
| 1 | 37 units, 13 past readings, direct forecasts, 3 classes, high-noise set, 1 layer, batch 128, dropout 0.16 | 0.9472 |
| 2 | 37 units, 16 past readings, direct forecasts, 3 classes, high-noise set, 1 layer, batch 128, dropout 0.08 | 0.9464 |
| 3 | 57 units, 9 past readings, direct forecasts, 3 classes, no high-noise set, 1 layer, batch 64, dropout 0.10 | 0.9463 |

The single seeds of the winner gave 0.932 to 0.946. The winner's rule had a threshold of 0.104, no gap and a persistence of 7 (`scaled_gru`). Direct Physics 64 with the same grid gave 0.9393, with a threshold of 0.172, no gap and a persistence of 8 (`physics_scaled`). The best settings were close, so the ranking among them is not reliable.

## Test result from the extended study

The extended study's final test scored `scaled_gru` and `physics_scaled` on its own trajectories: the nine in-range settings with 320 trajectories each, at nominal noise. These trajectories have different seeds from those listed in this protocol.

| Rule | Timely warnings out of 5,887 | Uncredited alerts per 100 drive periods |
| --- | ---: | ---: |
| `scaled_gru` | 5,651 (96.0%) | 2.94 |
| `physics_scaled` | 5,694 (96.7%) | 3.16 |

The recall difference was -0.73 percentage points (-1.17 to -0.31) and the alert difference was -0.21 (-0.38 to -0.04). This comparison is exploratory there. On those trajectories, with this rule grid, the GRU from the larger search gave fewer timely warnings than Direct Physics 64.

## Limits

- The selection splits are the ones the earlier searches used. A much larger search can fit them more closely.
- The primary comparison in `protocol.json` was never run as stated, because `run_test.py` was not run.

## Files

| File | Contents |
| --- | --- |
| `search.py` | Screening, promotion, rule tuning and freeze |
| `run_test.py` | The test for this protocol; not run |
| `protocol.json` | Frozen settings, rules and planned test |
| `trials.jsonl` | Every screened and promoted trial |
| `search.log` | Console output |
| `checkpoints/` | The four seeds of the winner |
