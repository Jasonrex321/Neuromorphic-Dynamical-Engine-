# Predicting state transitions in a damped, driven Duffing oscillator

I used the Duffing oscillator to test whether recent noisy measurements can give enough warning before a transition between wells. I then added a second, unobserved oscillator to see which parts of the method carry to more complicated dynamics.

## What counts as a warning

I label a switch when the simulated position first enters the opposite well's core, at displacement −0.4 or +0.4. A forecast uses only recent noisy displacement and the observed drive. Physics-based methods estimate position and velocity from those readings before propagating possible trajectories. The clean simulated trajectory supplies the event labels for scoring.

I credit a warning if it starts four to 16 ticks before the first entry into the opposite well, which is one-quarter to one drive period ahead. Each entry earns credit once. I check the number of timely warnings alongside uncredited alerts per 100 monitored drive periods. Thresholds are fixed before confirmation and the pooled operating limit is five uncredited alerts per 100 periods.

![A held-out trajectory, noisy readings, well cores, and the forecast score that triggered a timely warning](figures/duffing-warning-example.png)

## What the models achieved

| Ordinary confirmation model | Timely warnings | Uncredited per 100 periods |
| --- | ---: | ---: |
| Adaptive physics alone | 326 of 482 | 2.89 |
| Gated recurrent unit with readings only | 249 of 482 | 5.73 |
| Gated recurrent unit with readings and physics features | 418 of 482 | 4.40 |
| Feed-forward network with readings and physics features | 432 of 482 | 4.57 |
| Feed-forward network with physics features only, selected on development | 437 of 482 | 5.32 |

The feed-forward model with readings and physics features passed the pooled limit and passed in seven of 12 settings individually. The physics-features-only model had the most timely alerts among the rows above and missed the pooled limit on confirmation.

![Held-out recall against the uncredited warning rate for five locked model operating points](figures/duffing-warning-comparison.png)

In the coupled oscillator, I recalibrated thresholds on separate coupled trajectories. The gated recurrent unit gave **404 of 527 timely warnings at 3.53 uncredited per 100 periods**. The feed-forward comparator gave **383 of 527 at 2.43**. This tests one coupling strength with the second oscillator hidden from the predictor.

## Presentation outline

1. Start with a transition in the double-well oscillator and define the warning window using the trajectory figure.
2. Show noisy displacement and the drive as inputs. Explain how the observer estimates state before the physics forecast.
3. Show the gated recurrent unit in matrix form. Explain how the single physics forecast and Chebyshev features enter their respective models. The earlier comparison is archived in [single-forecast and Chebyshev results](../DuffingPairedWarning/runs/spf_chebyshev_fresh_v1/results.json).
4. Present the comparison figure and mark the five-warning limit. Point out the difference between pooled and setting-level performance.
5. Present the coupled comparison and its recalibration requirement. Use the frequency-ramp, missing-reading, timestamp, and runtime studies as backup evidence.

## Reproduce the evidence

The [experiment guide](../DuffingPairedWarning/exploration_study/README.md) explains the data, protocols, and follow-ups. Run these commands from the repository root with Python and NumPy to reconstruct the locked transition labels and alert counts.

```powershell
python -B DuffingPairedWarning/exploration_study/verify_exploration.py DuffingPairedWarning/runs/exploration_v1
python -B DuffingPairedWarning/exploration_study/verify_followups.py DuffingPairedWarning/runs
```

The figures were generated with Matplotlib using [presentation_figures.py](../DuffingPairedWarning/exploration_study/presentation_figures.py) and the saved confirmation record. To regenerate them in PowerShell, install the experiment dependencies and Matplotlib, then run:

```powershell
$root = (Resolve-Path DuffingPairedWarning).Path
$env:PYTHONPATH = $root + ';' + (Resolve-Path DuffingPairedWarning/adaptation_study).Path
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
python -B DuffingPairedWarning/exploration_study/presentation_figures.py DuffingPairedWarning/runs/exploration_v1 docs/figures
```
