"""Test whether recalibration or retraining restores coupled-system warning."""

import argparse
from pathlib import Path

import numpy as np
import torch

from exploration_study import run_exploration as R
from exploration_study.verify_exploration import verify_scores

ARMS = ("physics_features", "feedforward16", "gru16")
SEED = 647901


def main(primary, out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    source = R.as_json(primary / "protocol.json")
    previous = R.as_json(R.BASELINE / "lock.json")
    n = previous["normalization"]
    norm = n["mean"], n["scale"], (np.array(n["prior_state"]), np.array(n["prior_cov"]))
    q = previous["selected_q"]
    splits = {
        k: [
            r | {"seed": 654000 + i * 100 + j}
            for j, r in enumerate(source["seed_manifest"][k])
        ]
        for i, k in enumerate(
            ("train", "select", "calibration", "development", "confirmation")
        )
    }
    new = ((0.263, 1.123), (0.281, 1.301), (0.317, 1.094), (0.354, 1.247))
    for i, row in enumerate(splits["confirmation"]):
        row["drive"], row["frequency"] = new[i // 3]
    R.original.dump(
        out / "protocol.json",
        {
            "splits": splits,
            "epochs": 6,
            "fit_seed": SEED,
            "coupling": 0.055,
            "test": "Same single-oscillator observer and sensors. Compare frozen, recalibrated, and retrained readouts.",
            "primary_lock_sha256": R.digest(primary / "calibration_lock.json"),
            "source_sha256": {
                str(Path(__file__).resolve().relative_to(R.ROOT)): R.digest(
                    Path(__file__)
                )
            },
        },
    )

    def build(key):
        return R.build(
            splits[key],
            "coupled",
            norm,
            q,
            verify=key in {"development", "confirmation"},
        )

    training, select = R.dataset(build("train")), R.dataset(build("select"))
    trained, frozen, learning = {}, {}, {}
    for key in ARMS:
        model, learning[key] = R.train(key, training, select, SEED, 6)
        trained[key] = [model]
        torch.save(model.state_dict(), out / f"{key}.pt")
        frozen_model = R.new_model(key)
        weights = torch.load(
            primary / f"{key}_{SEED}.pt", weights_only=True, map_location="cpu"
        )
        frozen_model.load_state_dict(weights)
        frozen[key] = [frozen_model.eval()]
        print("Coupled retraining", key, min(learning[key]), flush=True)
    del training, select

    def score(records):
        data, pre = R.score(records, frozen)
        _, post = R.score(records, trained)
        return data, {
            "adaptive": pre["adaptive"],
            **{f"frozen_{k}": pre[k] for k in ARMS},
            **{f"recalibrated_{k}": pre[k] for k in ARMS},
            **{f"trained_{k}": post[k] for k in ARMS},
        }

    data, p = score(build("calibration"))
    t = {k: R.F.calibrate(v, data)[0] for k, v in p.items()}
    # Reconstruct nominal thresholds for single fits so only calibration
    # conditions differ in each frozen versus recalibrated comparison.
    original_cal = R.build(source["seed_manifest"]["calibration"], "ordinary", norm, q)
    ref_data, ref_p = R.score(original_cal, frozen)
    for k in ARMS:
        t[f"frozen_{k}"] = R.F.calibrate(ref_p[k], ref_data)[0]

    def evaluate(split):
        payload, scores = score(build(split))
        results = {}
        for key, value in scores.items():
            results[key], payload[f"count_{key}"] = R.summarize(
                {
                    k: payload[k]
                    for k in ("available", "well", "switch", "leads", "labels")
                },
                value,
                t[key],
            )
            payload[f"score_{key}"] = value
        destination = out / f"{split}.npz"
        np.savez_compressed(destination, **payload)
        verify_scores(destination, results, t)
        print(
            "Coupled",
            split,
            {
                k: (v["hits"], v["events"], round(v["uncredited_per_100_periods"], 3))
                for k, v in results.items()
            },
            flush=True,
        )
        return results

    dev = evaluate("development")
    eligible = [k for k, v in dev.items() if v["uncredited_per_100_periods"] <= 5]
    choice = max(eligible, key=lambda k: (dev[k]["hits"], -dev[k]["uncredited"]))
    R.original.dump(
        out / "lock.json",
        {
            "protocol_sha256": R.digest(out / "protocol.json"),
            "development_sha256": R.digest(out / "development.npz"),
            "weights_sha256": {p.name: R.digest(p) for p in out.glob("*.pt")},
            "thresholds": {k: v if np.isfinite(v) else "inf" for k, v in t.items()},
            "choice": choice,
        },
    )
    result = {
        "learning": learning,
        "development": dev,
        "confirmation": evaluate("confirmation"),
        "choice": choice,
    }
    R.original.dump(out / "results.json", result)
    R.original.dump(
        out / "completed.json",
        {
            "result_sha256": R.digest(out / "results.json"),
            "confirmation_sha256": R.digest(out / "confirmation.npz"),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.primary, args.out)
