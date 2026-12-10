"""Recompute trajectory-paired intervals for the follow-up contrasts."""

import argparse
import json
from pathlib import Path

import numpy as np

from verify_exploration import read

ROBUST = "exploration_robustness_v1"
TRANSFER = "exploration_transfer_v1"
TIMESTAMP = "exploration_timestamp_v1"
CONTRASTS = (
    ("gap_hold3_vs_hold0", ROBUST, "gap", "frozen_hold3", "frozen_hold0"),
    (
        "coupled_gru_vs_feedforward",
        TRANSFER,
        "confirmation",
        "recalibrated_gru16",
        "recalibrated_feedforward16",
    ),
    (
        "coupled_gru_retrain_vs_recalibrate",
        TRANSFER,
        "confirmation",
        "trained_gru16",
        "recalibrated_gru16",
    ),
    (
        "timestamps_adaptive",
        TIMESTAMP,
        "confirmation",
        "aware_adaptive",
        "snapped_adaptive",
    ),
    (
        "timestamps_learned",
        TIMESTAMP,
        "confirmation",
        "aware_physics_features",
        "snapped_physics_features",
    ),
)


def calculate(root):
    iterations, seed = 4000, 657901
    results = {}
    for key, run, condition, left, right in CONTRASTS:
        doc = read(root / run / "protocol.json")
        rows = doc["splits"]["confirmation"] if run == TRANSFER else doc["confirmation"]
        bounds = np.cumsum([0] + [r["count"] for r in rows])
        with np.load(root / run / f"{condition}.npz", allow_pickle=False) as data:
            a, b = (data[f"count_{name}"] for name in (left, right))
        np.testing.assert_array_equal(a[:, 1], b[:, 1])
        assert len(a) == bounds[-1]
        rng = np.random.default_rng(seed)
        index = np.concatenate(
            [
                rng.integers(lo, hi, size=(iterations, hi - lo))
                for lo, hi in zip(bounds[:-1], bounds[1:], strict=True)
            ],
            axis=1,
        )
        difference = (a - b)[index].sum(axis=1)
        events = a[index, 1].sum(axis=1)
        periods = a[index, 4].sum(axis=1) / 16
        results[key] = {
            "recall_pp_95": np.quantile(
                difference[:, 0] * 100 / events, [0.025, 0.975]
            ).tolist(),
            "uncredited_per_100_95": np.quantile(
                difference[:, 2] * 100 / periods, [0.025, 0.975]
            ).tolist(),
        }
    return {
        "iterations": iterations,
        "seed": seed,
        "unit": "trajectory within setting",
        "contrasts": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    args = parser.parse_args()
    print(json.dumps(calculate(args.runs), indent=2))
