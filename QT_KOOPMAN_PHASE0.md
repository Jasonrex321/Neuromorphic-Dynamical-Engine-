# Earlier quantum-tunneling and Koopman study

The proposed study examined neural network units with a quantum-tunneling activation function. An activation function calculates the output of a network unit. The plan compared an image classifier and a model with time-dependent oscillator states.

The plan also examined Koopman analysis. This method uses a linear operator to describe how selected measurements of a nonlinear system change with time.

## What was run

The current Duffing warning study does not use this plan. One earlier benchmark did test two of its parts. It forecast clean trajectories at one drive amplitude (0.30) and used 506 test windows, 139 of them with a switch. A smaller balanced switch error is better.

| Model | Balanced switch error | Position root mean square error |
| --- | ---: | ---: |
| Duffing equation with estimated velocity | 1.50% | 0.0967 |
| Reservoir with tanh activation | 1.85% | 0.0603 |
| Reservoir with quantum-tunneling activation | 8.88% | 0.1532 |
| Direct sigmoid model | 28.40% | 0.4064 |
| Sigmoid model with a Koopman rollout fit | 30.24% | 0.4210 |

The quantum-tunneling reservoir had an error 7.03 percentage points higher than the tanh reservoir (95 percent interval 5.05 to 9.12). This result stopped the quantum-tunneling work for this benchmark. The Koopman fit did not decrease the error of the sigmoid model. We did not repeat these tests on the noisy warning task.

See the [benchmark record](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/blob/4aedf25/Phase_0_Reading_Pack/Phase1_Review/phase2_reservoir/README.md).

## Earlier plan

See the [original study plan](https://github.com/Jasonrex321/Neuromorphic-Dynamical-Engine-/blob/8f277332865932d079e07da5bf6e108689dbc4e3/QT_KOOPMAN_PHASE0.md) for the model questions, proposed state variables, and references.
