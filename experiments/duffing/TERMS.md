# Terms and measurements

## Oscillator and forecasts

- **Displacement and velocity.** Displacement is position relative to the center of the system. Velocity is the rate of change of displacement.
- **Damping.** The damping coefficient controls the loss of energy. Nominal damping is the supplied reference value. Hidden damping is unavailable to the predictor. Damping drift is a gradual change in damping.
- **Driving force.** Amplitude is the maximum force. Frequency is the number of cycles per unit time. Phase is the point in the cycle. One drive period is one complete cycle.
- **Trajectory and forecast origin.** A trajectory is the motion over time. The forecast origin is the sample at which a prediction starts. A sample is one observation or one forecast time step, as applicable.
- **State and observer.** The state contains displacement and velocity. Some observers also estimate damping. An observer uses measurements and a physics model to estimate the state.
- **Extended Kalman filter.** This observer makes a physics prediction and corrects it with each measurement. It uses a local linear approximation to track uncertainty.
- **Covariance and standard deviation.** Covariance gives the spread and the relation between errors in the state variables. Standard deviation gives the spread of one variable.
- **Runge–Kutta method of order four (RK4).** This numerical method advances the physics equations in time. Four integration substeps advance the model through one sample interval.
- **Dormand–Prince 8(5,3) solver (DOP853).** This numerical method adjusts the integration step size to control error. It generates the reference trajectories. An integration tolerance sets the error limit used by the solver.
- **Central forecast.** This forecast starts from the estimated state. An ensemble samples possible states and makes a forecast for each sample.
- **Sobol sequence.** This sequence distributes samples across the uncertainty range. Direct Physics 64 advances 64 samples with the physics equations.
- **Adaptive damping.** The observer updates its damping estimate from the measurements. The observer uses the logarithm of damping as a state variable. Process noise lets this variable change between observations.
- **Chebyshev forecast.** The method integrates 16 trajectories from selected points near the estimated state. It reconstructs a local polynomial of degree two from those trajectories. The polynomial estimates the motion for other sampled states.
- **First entry and forecast features.** A first entry is the earliest transition into the opposite well in the forecast window. The learned methods use the central forecast and summaries of early entry, timely entry, and no entry.

## Training and adjustment

- **Gated recurrent unit (GRU).** This neural network retains selected information from earlier measurements. Its hidden state is the stored numerical summary. A readout converts network inputs into prediction scores.
- **Training seed.** This number initializes a repeatable random sequence. Paired training seeds give compared methods the same random starting conditions. An ensemble of trained models averages their prediction scores.
- **Loss and gradient.** A loss measures prediction error. A gradient tells how the loss changes when a parameter changes. Backpropagation calculates the gradient through the operations in the model.
- **Adam and AdamW.** Adam is adaptive moment estimation. It uses stored estimates of gradients and squared gradients to update parameters. AdamW applies weight decay as a separate part of the update. Weight decay reduces the magnitude of model weights.
- **Gauss–Newton correction.** This method estimates a state change that reduces squared measurement errors. Regularization limits the change. A prior gives a starting estimate based on earlier information.
- **Residual, Jacobian, and finite difference.** A residual is the difference between a prediction and a measurement. A Jacobian gives the rates of change of outputs with respect to inputs. A finite difference estimates a rate from small input changes.
- **Correction gain.** The gain multiplies the correction. A gain of zero gives no correction. A gain of one gives the full correction. A frozen model keeps the same parameters during this adjustment.
- **Joint training.** The training process changes the network parameters and uses gradients through the correction step. Auxiliary losses also measure state and displacement errors during training.

## Warning rules and results

- **Data splits.** Training adjusts the model. Selection chooses the fitted model. Calibration chooses alert thresholds. The held-out test estimates performance on separate trajectories.
- **Alert threshold.** The method starts an alert when the score reaches the threshold from below. In the earlier tests, a continuous sequence above the threshold is one alert.
- **Timely warning and lead.** A warning is timely if it starts 4 to 16 samples before the first opposite-well entry. Lead is the number of samples between the warning and entry. Each entry receives at most one credit.
- **Eligible transition.** An eligible transition has a complete warning window inside the monitoring interval. A first timely alert for an entry near the boundary counts in total alerts. It receives neither detection credit nor an uncredited-alert penalty.
- **Recall and uncredited-alert rate.** Recall is the fraction of eligible transitions with a timely warning. The uncredited-alert rate counts penalties per 100 drive periods. Penalties include alerts with no timely entry and duplicate warnings.
- **Calibration cap and test sweep.** A cap is an upper limit on the calibration alert rate. The test can have a different rate. The test sweep compares scores at selected thresholds. It uses test labels and gives a descriptive result only. The saved tables use the original threshold grids. New runs also include the calibration thresholds.
- **Median and timing.** The median is the middle value of an ordered set. Warm timing measures repeated runs after startup. The central processing unit (CPU) is the processor that runs these benchmarks. One millisecond is one thousandth of a second.
- **Error and uncertainty measures.** Root mean square error is the square root of the mean squared error. A Brier score is the mean squared error of event probabilities. Negative log likelihood gives a larger loss when the model assigns a smaller probability to the observed outcome. Coverage is the fraction of true damping values in the reported intervals.
- **Paired bootstrap interval.** This procedure repeatedly samples the same trajectories for both methods within each oscillator setting. It estimates the uncertainty of their difference. The reported 95 percent interval uses the 2.5 and 97.5 percent points of the sampled differences.

## Software and file names

- **NumPy, SciPy, and PyTorch** are Python packages for array operations, numerical methods, and neural networks. **Numba** compiles the numerical routines. A **C compiler** builds the joint experiment's numerical routines.
- **Python import path.** The `PYTHONPATH` setting gives Python the directories to search for source files.
- **Cache.** A cache stores reference trajectories or trained model parameters for reuse. The cache key changes when the inputs that identify the saved data change.
- **JavaScript Object Notation (JSON).** This text format stores the results. The extension is `.json`. A file with a `.zip` extension is a compressed archive.

## Result field names

The result files keep the original field names so that existing analysis scripts can read them.

| Field | Meaning |
|---|---|
| `cheb_stt_gru` | Gated recurrent unit with Chebyshev forecast features. The historical name `stt` refers to a state transition tensor. A state transition tensor describes how a forecast changes when the starting state changes. |
| `direct_gru` | Gated recurrent unit with features from 16 direct physics forecasts. |
| `physics64`, `adaptive64` | Direct Physics 64 with fixed or adaptive damping, respectively. |
| `hits`, `events`, `alerts` | Timely credited warnings, eligible transitions, and all alert starts, respectively. |
| `ms`, `p50`, `p95` | Milliseconds, the median, and the value at the 95th percentile. A percentile gives a value at a specified position in ordered data. |
| `rmse`, `state_rmse`, `first_entry_nll` | Root mean square error, root mean square error of the state, and negative log likelihood of the first-entry prediction. |
| `recall_ci_pp` | Confidence interval for the recall difference in percentage points. A change from 40 percent to 45 percent is five percentage points. |
| `timing_mae_ticks` | Mean absolute timing error in sample steps. It is the average magnitude of the timing errors. |

## Alert rule experiments

- **Differential evolution.** This search changes groups of numerical settings. It keeps settings that give better results.
- **Genetic algorithm.** This search combines or changes candidate settings. It gives preference to candidates with better results.
- **Selective Chebyshev.** The method uses a direct forecast first. It adds Chebyshev information when the score or distance meets a condition.
- **Persistence.** The number of consecutive scores that must reach the start threshold before an alert starts.
- **Start and stop thresholds.** A high threshold starts an alert. A lower threshold stops the alert. Two different thresholds give hysteresis.
- **Nominal sensor noise.** The specified reference level of simulated measurement noise. The main test uses 10 percent of the clean position standard deviation. The high-noise test uses 25 percent.
- **Noise adjustment.** The method estimates noise from current and earlier readings. It uses this estimate to adjust the warning score.
- **Smoothing.** A calculation uses recent scores to decrease the effect of sudden changes in a single score.
- **Numerical compilation.** A compiler converts a numerical procedure to machine instructions. Numba compiles the state estimator for the speed test.
- **Checkpoint.** A file that stores the trained network weights. The network uses those weights to calculate scores.
- **SHA-256 checksum.** The 256-bit result of the Secure Hash Algorithm. It can identify changes in a file.
