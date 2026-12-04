# State refinement experiment

Read [Terms and measurements](../TERMS.md) before you use this procedure.

An extended Kalman filter estimates position and velocity from 16 displacement readings. The fixed correction uses one regularized Gauss–Newton step. The Chebyshev method moves its forecast samples to the corrected state and keeps the original covariance.

The learned correction uses a gain between zero and one. It learns the gain from the hidden state of the gated recurrent unit (GRU). The correction direction and the fitted GRU stay fixed during gain training. The runner uses Adam, the adaptive moment estimation optimizer, to learn the gain.

The test uses 320 held-out trajectories. The known-damping condition supplies the true constant damping. The hidden-damping condition supplies a nominal value of 0.20. Both conditions use the same underlying trajectories and measurement noise.

The main result is timely warning recall. The results also include state errors, uncredited-alert rates, and crossing-time errors. The crossing-time error applies when both the central forecast and reference show an entry in the forecast window. See [the summary](../README.md) for the comparison.

## Repeat the experiment

1. Install NumPy, SciPy, and PyTorch.
2. Open this directory in a shell that supports the command syntax below.
3. Run the command.

```bash
PYTHONPATH=../earlier-exploration python run_refinement.py ../earlier-exploration rerun.json
```

The runner compares numerical gradients with finite differences. It also checks the warning rules and verifies that later observations cannot affect an earlier prediction.
