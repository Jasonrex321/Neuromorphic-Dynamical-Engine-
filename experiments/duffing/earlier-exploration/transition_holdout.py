"""Evaluate frozen transition-study models with independently refined test truth."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

import transition_study as protocol


ROOT = Path(__file__).resolve().parent
BASE = protocol.study.base
TOLERANCES = ((2e-12, 2e-14), (2e-13, 2e-15))


def integrate(initial, config, relative, absolute):
    damping, drive, frequency = config
    times = np.arange(BASE.TICKS) * protocol.dynamics.ANGLE_STEP / frequency
    states = np.empty((len(initial), len(times), 2))
    for start in range(0, len(initial), 8):
        rows = initial[start:start + 8]
        phase = rows[:, 2]

        def rhs(time, flat):
            x, v = flat.reshape(-1, 2).T
            return np.column_stack((v, x - x**3 - damping * v + drive * np.cos(phase + frequency * time))).ravel()

        solution = solve_ivp(rhs, (0., times[-1]), rows[:, :2].ravel(), t_eval=times,
                             method="DOP853", rtol=relative, atol=absolute)
        if not solution.success or not np.array_equal(times, solution.t) or not np.isfinite(solution.y).all():
            raise ValueError(f"DOP853 did not return a complete finite trajectory: {solution.message}")
        states[start:start + len(rows)] = solution.y.T.reshape(len(times), len(rows), 2).transpose(1, 0, 2)
    return states


def refine(row):
    initial, prior_truth, noise, config = protocol.raw_data(row)
    coarse, fine = (integrate(initial, config, *tolerances) for tolerances in TOLERANCES)
    fine_core = BASE.well_history(fine[..., 0])
    np.testing.assert_array_equal(BASE.well_history(coarse[..., 0]), fine_core)
    discrepancy = float(np.max(np.abs(coarse - fine)))
    if discrepancy > 1e-4:
        raise ValueError(f"High-accuracy runs failed convergence for {row['id']}: {discrepancy}")
    changed = BASE.well_history(prior_truth[..., 0]) != fine_core
    return (initial, fine, noise, config), {
        "max_dop853_state_difference": discrepancy,
        "max_original_rk4_state_difference": float(np.max(np.abs(prior_truth - fine))),
        "original_rk4_changed_core_ticks": int(changed.sum()),
        "original_rk4_paths_with_changed_core_ticks": int(changed.any(axis=1).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--locked", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory")

    protocol.torch.set_num_threads(2)
    protocol.torch.use_deterministic_algorithms(True)
    lock_path = args.locked / "lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    for name, digest in lock["source_sha256"].items():
        if BASE.file_hash(ROOT / name) != digest:
            raise ValueError(f"Locked study source has changed: {name}")
    models = {arm: protocol.checked_models(args.locked, checkpoints)
              for arm, checkpoints in lock["checkpoint_sha256"].items()}
    rows = lock["design"]["test"]
    args.out.mkdir(parents=True)
    protocol.study.timing.write_json(args.out / "truth_protocol.json", {
        "original_lock_sha256": BASE.file_hash(lock_path), "refinement_source_sha256": BASE.file_hash(Path(__file__)),
        "method": "DOP853", "comparison_tolerances": TOLERANCES, "accepted_truth_tolerance": TOLERANCES[-1],
        "reason": "Original RK4 24-to-48-substep truth check exceeded the state tolerance before test scoring",
        "models_and_thresholds": "Read from the original validated lock without fitting or calibration",
        "test_groups": rows,
    })
    raw, solver_checks = [], {}
    for row in rows:
        raw_record, check = refine(row)
        raw.append(raw_record)
        solver_checks[row["id"]] = check
        print(f"DOP853 truth verified for {row['id']}; max tolerance difference {check['max_dop853_state_difference']:.3g}.",
              flush=True)
    prior = np.array(lock["prior_mean"]), np.array(lock["prior_covariance"])
    record = protocol.make_records(rows, raw, lock["center"], lock["scale"], prior, reference=True)
    thresholds = {key: float(value) for key, value in lock["thresholds"].items()}
    summaries, counts, diagnostic = protocol.evaluation(record, models, thresholds, rows, args.out)
    checks = protocol.dynamics.verify()
    checks.update({"two_dop853_tolerances_exact_core_agreement": True, "dop853_by_configuration": solver_checks,
                   "test_truth_refinement": record["truth_refinement_max_error"]})
    protocol.study.timing.write_json(args.out / "results.json", {"models": summaries,
        "sampling_uncertainty": protocol.comparisons(counts, rows), "physics_diagnostic": diagnostic,
        "checks": checks, "feature_seconds": {"test": record["feature_seconds"]},
        "class_counts": {"test": np.bincount(record["labels"][record["available"]], minlength=3).tolist()}})
    print("Completed held-out configuration evaluation with refined truth.", flush=True)


if __name__ == "__main__":
    main()
