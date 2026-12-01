"""Predict the first opposing-well switch time from noisy Duffing readings."""

import argparse
import json
from pathlib import Path

import experiment as base
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

SEEDS = {"train": 621301, "calibrate": 621302, "test": 621304}
COUNTS = {"train": 192, "calibrate": 128, "test": 240}
NOISE = 0.10
CALIBRATION_BUDGET = 4.0
PENALTY = 0.01
LABELS = ("too_soon", "useful", "no_switch")


def timing_labels(window):
    """Return the first true switch into the opposite causal well."""
    target = -window["well"][:, :, None]
    events = window["switch"][:, base.MONITOR[:, None] + base.FORECAST_OFFSETS]
    matches = (events == target) & (target != 0)
    lead = np.where(matches.any(axis=2), matches.argmax(axis=2) + 1, 0)
    outcome = np.where(lead == 0, 2, np.where(lead < base.LEAD_MIN, 0, 1))
    return lead, outcome


def verify_timing_labels():
    switch = np.zeros((7, base.TICKS), dtype=int)
    well = -np.ones((7, len(base.MONITOR)), dtype=int)
    first = base.FIRST
    switch[0, first + 1] = 1
    switch[1, first + 3] = 1
    switch[1, first + 6] = -1
    switch[1, first + 9] = 1
    switch[2, first + 4] = 1
    switch[3, first + 16] = 1
    switch[4, first + 17] = 1
    switch[5, first + 8] = -1
    well[6, 0] = 0
    switch[6, first + 4] = 1
    lead, outcome = timing_labels({"switch": switch, "well": well})
    np.testing.assert_array_equal(lead[:, 0], [1, 3, 4, 16, 0, 0, 0])
    np.testing.assert_array_equal(outcome[:, 0], [0, 0, 1, 1, 2, 2, 2])


def fit_head(features, classes):
    """Fit a three-class softmax readout using training-only scaling."""
    center = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    design = np.column_stack((np.ones(len(features)), (features - center) / scale))
    indicators = np.eye(len(LABELS))[classes]

    def objective(vector):
        coefficients = vector.reshape(design.shape[1], len(LABELS))
        logits = design @ coefficients
        normalizer = logsumexp(logits, axis=1, keepdims=True)
        residual = np.exp(logits - normalizer) - indicators
        regularized = coefficients.copy()
        regularized[0] = 0
        loss = (normalizer[:, 0] - logits[np.arange(len(classes)), classes]).mean()
        loss += PENALTY * np.square(regularized).sum() / 2
        gradient = design.T @ residual / len(classes) + PENALTY * regularized
        return loss, gradient.ravel()

    solution = minimize(objective, np.zeros(design.shape[1] * len(LABELS)),
                        jac=True, method="L-BFGS-B", options={"maxiter": 360, "gtol": 1e-6})
    if not solution.success:
        raise RuntimeError(solution.message)
    coefficients = solution.x.reshape(design.shape[1], len(LABELS))
    return center, scale, coefficients


def classify(features, fitted):
    center, scale, coefficients = fitted
    logits = coefficients[0] + ((features - center) / scale) @ coefficients[1:]
    return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))


def direct_design(window):
    return base.logistic_design(window)[:, 1:]


def model_design(window, model, old_center, old_spread, center, spread, readouts):
    history = (window["history"] * spread + center - old_center) / old_spread
    state = base.readout_features(model, history, window["phase"])
    well = window["well"].ravel()[:, None]
    observed = np.column_stack((direct_design(window), state[:, 4:]))
    forecasts = {name: base.rollout(model, state, weights) * old_spread + old_center
                 for name, weights in readouts.items()}
    return {"reservoir": observed,
            "ordinary_forecast": np.column_stack((observed, -well * forecasts["B"])),
            "paired_forecast": np.column_stack((observed, -well * forecasts["C"]))}, forecasts["C"]


def choose_threshold(scores, window):
    finite = scores[np.isfinite(scores)]
    if not len(finite):
        return np.inf, base.rates(base.score_alerts(scores, window, np.inf)[0])
    grid = np.quantile(finite, np.linspace(0, 1, 101))
    upper_tail = np.sort(finite)[-max(1, int(np.ceil(len(finite) * .02))):]
    best = None
    for threshold in np.r_[np.unique(np.r_[grid, upper_tail]), np.inf]:
        statistics, _ = base.score_alerts(scores, window, threshold)
        summary = base.rates(statistics)
        if summary["uncredited_per_100_periods"] <= CALIBRATION_BUDGET:
            rank = (summary["recall"], -summary["uncredited_per_100_periods"], threshold)
            if best is None or rank > best[0]:
                best = (rank, float(threshold), summary)
    return best[1], best[2]


def metrics(scores, probability, window, truth, threshold):
    counts, leads = base.score_alerts(scores, window, threshold)
    summary = base.rates(counts)
    summary["median_lead"] = float(np.median(leads)) if leads else None
    if probability is not None:
        valid = window["available"]
        vector = probability[valid]
        labels = truth[valid]
        useful = labels == 1
        summary["useful_brier"] = float(np.mean((vector[:, 1] - useful)**2))
        summary["timing_confusion"] = np.bincount(
            3 * labels + vector.argmax(axis=1), minlength=9).reshape(3, 3).tolist()
    return summary, counts


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reservoirs", type=Path, default=Path(__file__).with_name("reservoirs.json"))
    parser.add_argument("--previous", type=Path, default=Path(__file__).with_name("confirmation"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory")
    verify_timing_labels()
    base.verify_alert_scoring()

    bundle, replay_error = base.load_models(args.reservoirs)
    prior_path = args.previous / "lock.json"
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    readout_path = args.previous / "readouts.npz"
    if prior["reservoir_export_sha256"] != base.file_hash(args.reservoirs):
        raise ValueError("Prior readouts use a different reservoir export")
    with np.load(readout_path) as data:
        previous = {name: data[name] for name in ("B", "C")}
    split = {name: (min(count, 16), SEEDS[name] + 100) if args.smoke else (count, SEEDS[name])
             for name, count in COUNTS.items()}
    if {seed for _, seed in split.values()} & {value[1] for value in prior["definitions"].values()}:
        raise ValueError("A timing split reuses an earlier split seed")

    training = base.dataset(*split["train"])
    positions = training["state"][:, :, 0]
    center, spread = positions.mean(), positions.std(ddof=1)
    train = base.make_windows(training, NOISE, center, spread)
    _, target = timing_labels(train)
    valid = train["available"].ravel()
    direct = fit_head(direct_design(train)[valid], target.ravel()[valid])
    neural = {name: [] for name in ("reservoir", "ordinary_forecast", "paired_forecast")}
    for index, model in enumerate(bundle["models"]):
        designs, _ = model_design(train, model, prior["center"], prior["spread"], center, spread,
                                  {name: weights[index] for name, weights in previous.items()})
        for name, design in designs.items():
            neural[name].append(fit_head(design[valid], target.ravel()[valid]))
        print(f"Trained timing heads for reservoir seed {model['seed']}", flush=True)

    def predict(window):
        shape = window["well"].shape
        probability = {"direct": classify(direct_design(window), direct).reshape(*shape, 3)}
        seeds = {name: [] for name in neural}
        penetration_rollouts = []
        for index, model in enumerate(bundle["models"]):
            designs, rollout = model_design(window, model, prior["center"], prior["spread"], center, spread,
                                            {name: weights[index] for name, weights in previous.items()})
            penetration_rollouts.append(rollout)
            for name, design in designs.items():
                seeds[name].append(classify(design, neural[name][index]))
        for name, estimates in seeds.items():
            probability[name] = np.mean(estimates, axis=0).reshape(*shape, 3)
        for vector in probability.values():
            np.testing.assert_allclose(vector.sum(axis=2), 1, atol=1e-12)
        scores = {name: vector[:, :, 1] for name, vector in probability.items()}
        forecast = np.mean(penetration_rollouts, axis=0).reshape(*shape, 16)
        scores["old_penetration"] = np.max(-window["well"][:, :, None] * forecast - base.CORE, axis=2)
        return {name: np.where(window["available"], value, -np.inf) for name, value in scores.items()}, probability

    calibration = base.make_windows(base.dataset(*split["calibrate"]), NOISE, center, spread)
    cal_scores, _ = predict(calibration)
    policies = {name: choose_threshold(scores, calibration) for name, scores in cal_scores.items()}
    lock = {"splits": split, "noise": NOISE, "labels": LABELS, "lead_ticks": [base.LEAD_MIN, base.LEAD_MAX],
            "calibration_budget": CALIBRATION_BUDGET, "test_budget": base.BUDGET,
            "thresholds": {name: [t if np.isfinite(t) else "+inf", scores] for name, (t, scores) in policies.items()},
            "class_counts_train": np.bincount(target.ravel()[valid], minlength=3).tolist(),
            "source_sha256": base.file_hash(Path(__file__)), "generator_sha256": base.file_hash(Path(base.__file__)),
            "prior_lock_sha256": base.file_hash(prior_path), "prior_readout_sha256": base.file_hash(readout_path),
            "export_sha256": base.file_hash(args.reservoirs), "penalty": PENALTY,
            "numpy": np.__version__, "scipy": base.scipy.__version__, "center": float(center), "spread": float(spread)}
    args.out.mkdir(parents=True)
    write_json(args.out / "lock.json", lock)
    heads = {"direct": direct} | {f"{name}_{i}": head for name, heads in neural.items() for i, head in enumerate(heads)}
    np.savez_compressed(args.out / "heads.npz", **{
        f"{name}_{part}": value for name, head in heads.items()
        for part, value in zip(("center", "scale", "coefficients"), head)})
    print("Thresholds frozen. Generating the test set.", flush=True)

    test = base.dataset(*split["test"])
    integration_error = base.verify_integration(test)
    window = base.make_windows(test, NOISE, center, spread)
    lead, truth = timing_labels(window)
    test_scores, probability = predict(window)
    results, counts = {}, {}
    for name, scores in test_scores.items():
        results[name], counts[name] = metrics(scores, probability.get(name), window, truth, policies[name][0])
    comparisons = {f"{left}_vs_{right}": base.interval(counts[left], counts[right])
                   for left, right in (("direct", "old_penetration"), ("reservoir", "direct"),
                                       ("paired_forecast", "ordinary_forecast"), ("paired_forecast", "direct"))}
    summary = {"arms": results, "comparisons": comparisons,
               "class_counts_test": np.bincount(truth[window["available"]], minlength=3).tolist(),
               "verification": {"timing_boundary_fixture": "passed", "alert_fixture": "passed",
                                "reference_max_state_error": integration_error, "julia_replay_error": replay_error}}
    np.savez_compressed(args.out / "test_log.npz", initial=test["initial"], true_switch=window["switch"],
                        causal_well=window["well"], available=window["available"], lead=lead, timing_class=truth,
                        **{f"score_{key}": val for key, val in test_scores.items()},
                        **{f"probability_{key}": val for key, val in probability.items()},
                        **{f"counts_{key}": val for key, val in counts.items()})
    write_json(args.out / "results.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

