# Terms and measurements

## Oscillator

- **Displacement.** Position relative to the center of the system.
- **Velocity.** The rate of change of displacement.
- **Damping coefficient.** The parameter that controls energy loss. Nominal damping is the reference value. Hidden damping is unavailable to the predictor. Damping drift is a gradual change in damping.
- **Driving force.** The periodic force that drives the oscillator. Amplitude is the maximum force. Frequency is the number of cycles per unit time. Phase gives the point in the cycle. A drive period is one complete cycle.
- **Well and switch.** The study uses displacement thresholds of −0.4 and +0.4 in the model units. Between the thresholds, the oscillator keeps its last well label. A switch occurs when it reaches the threshold of the opposite well.
- **Trajectory.** The sequence of positions and velocities over time.
- **Sample and forecast origin.** A sample is one position reading. The forecast origin is the sample at which a forecast starts. The main tests use 16 samples per drive period.

## Units

The study solves the equations without units. A physical oscillator of this type obeys this equation.

```text
m X'' + c X' - k1 X + k3 X^3 = F cos(W T + phi)
```

`X` is displacement in metres and `T` is time in seconds. The mass `m` is in kg. The damping constant `c` is in kg/s. The stiffness `k1` is in N/m and `k3` is in N/m^3. The force amplitude `F` is in N, and the drive angular frequency `W` is in rad/s.

Use the length `L = sqrt(k1/k3)` in metres and the natural rate `w0 = sqrt(k1/m)` in 1/s.

| Model quantity | Definition | Units check |
| --- | --- | --- |
| `x` | `X / L` | m / m |
| `t` | `w0 T` | (1/s) s |
| `v` | `X' / (L w0)` | (m/s) / (m/s) |
| `gamma` | `c / sqrt(m k1)` | (kg/s) / (kg/s) |
| `A` | `F sqrt(k3) / k1^(3/2)` | N / N |
| `omega` | `W / w0` | (1/s) / (1/s) |

The wells are at `X = -L` and `X = +L`. The switch thresholds are `X = -0.4 L` and `X = +0.4 L`. A drive period is `2 pi / (omega w0)` seconds. One sample is 1/16 of a drive period.

## State estimate and forecast

- **State.** The displacement and velocity at a given time. Some tests also include a damping estimate.
- **State estimator.** A calculation that uses the physics model and measurements to estimate the state. The code uses the name `observer` for this calculation.
- **Extended Kalman filter.** A state estimator that uses a physics forecast and corrects the state with each measurement. A local linear approximation updates the estimate of uncertainty.
- **Covariance and standard deviation.** The covariance matrix gives the spread of state errors and how those errors vary together. Standard deviation gives the spread of one variable.
- **Adaptive damping.** The state estimator updates its damping estimate from measurements. It stores the logarithm of damping. Process noise permits a change in that value between samples.
- **Runge-Kutta method of order four (RK4).** A numerical method that advances the equations in time. The compiled forecast uses four integration substeps per sample interval.
- **Dormand-Prince 8(5,3) solver (DOP853).** A numerical method that adjusts the time step to control error. It generates the reference trajectories in the later tests.
- **Single physics forecast.** A forecast that starts at the estimated state. The code uses the name `spf` for this forecast.
- **Ensemble forecast.** A set of forecasts that start at different possible states. A Sobol sequence gives points for sampling the uncertainty in the state.
- **Direct Physics 64.** A method that advances 64 possible states with the physics equations. Its score is the fraction with a timely first entry.
- **Chebyshev forecast.** This method advances 16 states near the estimated state with the physics equations. It fits a local polynomial of degree two. The polynomial estimates forecasts for sampled states.
- **First entry.** The earliest entry into the opposite well in a forecast window. The neural network can use the forecast and the fractions of early, timely, and other entries as inputs.
- **Selective Chebyshev.** An alert rule that starts with a single-forecast score. It uses both scores if the single-forecast score is in a set range or the forecast position is close to the opposite-well threshold.

## Neural network and training

- **Gated recurrent unit (GRU).** A neural network unit that keeps selected information from earlier readings. A hidden state stores this information. The readout converts the hidden state and other inputs to warning scores.
- **Training seed.** A number that starts a repeatable sequence of random values. Paired seeds let compared methods use the same random starting conditions.
- **Model ensemble.** A set of trained models. The experiment uses the mean of their scores.
- **Loss and gradient.** The loss measures prediction error. The gradient gives the rate of change of the loss with the model parameters. Backpropagation calculates the gradient through the operations in the model.
- **Adam and AdamW.** Adam is adaptive moment estimation. It uses estimates of gradients and squared gradients to update parameters. AdamW applies weight decay in a separate step. Weight decay decreases the magnitude of model weights.
- **Differential evolution.** A numerical search that uses differences between candidate settings to make new settings. The search keeps the better candidate in each comparison.
- **Genetic algorithm.** A search that combines and changes candidate settings. The search gives preference to candidates with better results.
- **Gauss-Newton correction.** A change to the state estimate that decreases squared measurement errors. Regularization limits the change. A prior gives an estimate from earlier information.
- **Residual, Jacobian, and finite difference.** A residual is the difference between a prediction and a measurement. A Jacobian contains rates of change of outputs with inputs. A finite difference estimates such a rate from small changes in input.
- **Correction gain.** The gain multiplies the state correction. A gain of zero gives no correction. A gain of one gives the full correction.
- **Joint training.** The training process updates network parameters with gradients through the state correction. It uses additional losses for state and displacement errors.
- **Checkpoint.** A file that contains saved model weights.

## Scoring

- **Training, selection, calibration, and test sets.** Training changes the model. Selection chooses a model or rule. Calibration sets thresholds. Testing measures performance on separate trajectories.
- **Alert threshold and persistence.** The rule starts an alert when the score reaches the start threshold for the specified number of consecutive samples. This number is the persistence. The early tests use one sample.
- **Hysteresis.** The rule uses a lower threshold to stop an alert. This gives a range in which an active alert stays active.
- **Warning lead.** The number of samples from the start of an alert to entry into the opposite well. A timely warning starts 4 to 16 samples before entry.
- **Eligible switch.** A switch with a complete warning window in the monitoring interval. Each eligible switch can receive one credit. A first timely alert for an entry near the boundary counts as an alert start but gives no credit or penalty.
- **Recall.** The fraction of eligible switches that have a timely warning.
- **Uncredited-alert rate.** The number of alert penalties per 100 monitored drive periods. Late alerts, early alerts, and duplicate alerts can give penalties.
- **Calibration limit and test sweep.** The calibration limit sets the maximum alert rate for threshold selection. The later tests used four uncredited alerts per 100 drive periods on calibration data. Their report limit for test data was five. A test sweep compares a range of thresholds on test data. Its results describe those test trajectories.
- **Nominal and high sensor noise.** In the later tests, the noise standard deviation equals 10 percent or 25 percent of the reference position scale, respectively.
- **Smoothing and noise adjustment.** Smoothing uses earlier scores and the current score to decrease sudden changes. A noise adjustment uses an estimate of sensor noise to change the score.
- **Median and percentiles.** The median is the middle value in ordered data. A percentile gives a value at a specified position in ordered data.
- **Root mean square error.** The square root of the mean of squared errors. The Brier score is the mean squared error of event probabilities. Negative log likelihood increases when the estimated probability of the measured result decreases.
- **Coverage.** The fraction of true damping values inside the reported intervals.
- **Paired bootstrap interval.** The procedure repeatedly samples the same trajectories for both methods at each oscillator setting. It estimates the uncertainty of their difference. The reported 95 percent interval uses the 2.5 and 97.5 percentiles of those differences.

## Software and files

- **NumPy, SciPy, and PyTorch.** Python packages for arrays, numerical methods, and neural networks, respectively.
- **Numba.** A compiler for numerical routines. Compilation converts a routine to machine instructions.
- **Python import path.** The `PYTHONPATH` setting gives Python additional locations to search for source files.
- **Cache.** Saved data or model parameters that a later run can use again.
- **File formats.** JavaScript Object Notation stores text data in `.json` files. A NumPy archive stores arrays in a `.npz` file. A comma-separated values file has the extension `.csv`.
- **SHA-256 checksum.** The 256-bit result of the Secure Hash Algorithm. A checksum helps detect file changes.

## Result field names

| Field | Meaning |
| --- | --- |
| `cheb_stt_gru` | Gated recurrent unit with Chebyshev forecasts. The original name uses `stt` for state transition tensor. A state transition tensor describes how a forecast changes when the starting state changes. |
| `direct_gru` | Gated recurrent unit with 16 direct physics forecasts. |
| `physics64`, `adaptive64` | Direct Physics 64 with fixed or adaptive damping, respectively. |
| `conditional_de` | Selective Chebyshev alert rule with settings from differential evolution. |
| `conditional_de_spf_only` | The same alert rule with a single physics forecast. |
| `hits`, `events`, `alerts` | Timely credited warnings, eligible switches, and alert starts, respectively. |
| `ms`, `p50`, `p95` | Milliseconds, median, and 95th percentile, respectively. |
| `rmse`, `state_rmse`, `first_entry_nll` | Root mean square error, root mean square state error, and negative log likelihood of the first entry. |
| `recall_ci_pp` | Confidence interval for the recall difference in percentage points. |
| `timing_mae_ticks` | Mean absolute error of the entry time in samples. |
