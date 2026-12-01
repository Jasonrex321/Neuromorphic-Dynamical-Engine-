# Warning from imperfect measurements

**Status.** I kept this as the original proposal. The [completed transition study](DUFFING_TRANSITION_RESULTS.md) reports the first-entry protocol and the held-out results.

I want to know whether a model can give us enough warning to start high-rate diagnostic capture when the position sensor is imperfect. I will evaluate the warning against a logistic model and a causal state estimator that uses the known Duffing equation. All three models get the same sensor history and drive phase.

## Proposed operating point

| Item | Setting |
| --- | --- |
| Dynamics | Primary drive amplitude `A = 0.30` |
| Sensor input | 16 readings on the `T/16` grid, known drive phase, and an availability mask |
| Primary noise | Independent Gaussian position error with standard deviation equal to 10% of the clean training position standard deviation |
| Secondary conditions | Clean data, 5% and 20% noise, and a separate contiguous outage |
| Forecast target | Any opposing-core entry during the next drive period `T` |
| Proposed useful lead | From four to 16 sensor ticks before the entry, inclusive |
| Proposed alert budget | At most five uncredited alert episodes per 100 monitored drive periods |
| Primary score | Fraction of true switch episodes with a timely alert at the fixed operating point |

I will add noise to each complete trajectory before slicing windows. This gives overlapping windows a consistent measurement record. The clean simulator defines the event labels. It stays outside the model input and outside the live alert decision. I will include missed events during outages or abstentions in the primary score.

I will use a fixed re-arm rule and one-to-one matching of alerts to true switches. Late, duplicate, and false alerts use the uncredited-alert budget. I will fit thresholds on validation, report the achieved test budget, and use paired intervals over whole test trajectories. I will preserve the observed switch rate for operational scoring and also report directional recall, true lead times, model availability, and probability calibration.

## Procedure

1. Write the switch rule. Set the minimum warning time. Set the alert budget.
2. Give Owen and Pranav the data specification. Ask for an independent check of the switch labels.
3. Give Jack and Bryson the model input specification. Ask for one probability at each forecast time.
4. Make a new test split by trajectory. Keep the test data closed during model selection.
5. Check a true switch. Check a zero crossing that returns. Check a missing reading. Check a late alert.
6. Record the sample grid. Record the re-arm rule. Record the model settings. Lock the test protocol.
7. Run the test with the locked settings. Give a second team member the prediction log.
8. Show the timely warning rate. Show the uncredited alert rate. Show the confidence intervals.

## Four scoring examples

The first two rows use the saved Phase 2 trace `test-1`. The remaining rows use illustrative inputs for checking the warning scorer.

| Case | Expected score or label |
| --- | --- |
| Starts at `x = 1.376` and first reaches `x <= -0.4` on tick 9 | True right-to-left switch |
| Starts at `x = 0.705`, crosses zero, and only reaches `x = -0.229` | No switch during the forecast |
| A sensor reading is missing and the model abstains throughout a true event's warning window | Missed event with unavailable forecasts |
| An alert precedes a switch by three ticks | Late alert and no timely credit |

The older clean benchmark is a regression fixture. We need a fresh holdout to make the imperfect-measurement claim.
