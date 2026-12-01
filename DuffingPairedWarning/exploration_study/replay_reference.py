"""Replay one fresh setting through the archived NumPy observer and integrator."""

import argparse
from pathlib import Path

import numpy as np
import torch

from exploration_study import robustness_followup as U
from exploration_study import run_exploration as R
from exploration_study import scenarios as S


def main(run, output):
    torch.set_num_threads(2)
    meta = R.as_json(run / "protocol.json")
    calib = R.as_json(run / "calibration_lock.json")
    arm = R.as_json(run / "deployment_lock.json")["arm"]
    if arm != U.ARM:
        raise ValueError("This replay expects the locked physics-feature readout.")
    historical = R.as_json(R.BASELINE / "lock.json")
    n = historical["normalization"]
    norm = n["mean"], n["scale"], (np.array(n["prior_state"]), np.array(n["prior_cov"]))
    models = U.load_models(run)
    row = meta["seed_manifest"]["confirmation"][0]
    raw = S.raw(row, "ordinary", verify=True)
    original, _, _ = S.M.observations(
        row, (raw[0], raw[3], raw[1], raw[6], None), *norm[:2]
    )
    reference_state, reference_cov = S.M.posterior(
        original["windows"],
        original["phase"],
        row["drive"],
        row["frequency"],
        0.10 * norm[1],
        norm[2],
        historical["selected_q"],
    )
    valid = original["available"]
    well = original["well"][valid]
    lead_bins, center = S.M.forecast(
        reference_state,
        reference_cov,
        original["phase"],
        well,
        row["drive"],
        row["frequency"],
        True,
    )
    record = {
        k: original[k] for k in ("available", "well", "switch", "leads", "labels")
    }
    record["history"] = original["history"]
    record["physics"] = np.column_stack(
        (
            lead_bins,
            center * (-well[:, None]) / norm[1],
            reference_state[:, 2] - S.fast.LOG_NOMINAL,
            np.sqrt(reference_cov[:, 2, 2]),
        )
    ).astype("f4")
    record["forecasts"] = {"adaptive": lead_bins[:, 3:16].sum(1)}
    data, probabilities = R.score([record], {arm: models})
    with np.load(run / "ordinary.npz", allow_pickle=False) as values:
        span = slice(0, row["count"])
        for k in data:
            np.testing.assert_array_equal(data[k], values[k][span])
        differences = {}
        for key, score in probabilities.items():
            existing = values[f"score_{key}"][span]
            differences[key] = float(np.nanmax(np.abs(score - existing)))
            np.testing.assert_allclose(score, existing, rtol=0, atol=1e-6)
            threshold = float(calib["thresholds"][key])
            np.testing.assert_array_equal(score >= threshold, existing >= threshold)
            _, counts = R.summarize(data, score, threshold)
            np.testing.assert_array_equal(counts, values[f"count_{key}"][span])
    result = {
        "condition": row,
        "origins": int(valid.sum()),
        "max_probability_difference": differences,
        "alarm_states_equal": True,
        "warning_episodes_equal": True,
        "ordinary_archive_sha256": R.digest(run / "ordinary.npz"),
        "replay_source_sha256": R.digest(Path(__file__)),
    }
    R.original.dump(output, result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.run, args.output)
