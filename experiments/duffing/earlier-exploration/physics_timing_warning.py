"""Score a Duffing physics observer on first-entry timing and compare with the frozen neural alarm."""

import argparse
import json
import time
from pathlib import Path

import experiment as base
import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

import timing_warning as timing

TEST_SEED = 621401
ENSEMBLE_SEED = 621402
ENSEMBLE_POWER = 6
SUBSTEPS = 4
BATCH = 1024


def state_posterior(window, center, spread, noise, prior_mean, prior_cov):
    """Estimate the present state from the available position history with a windowed EKF."""
    valid = window["available"]
    obs = window["history"][valid] * spread + center
    phase = window["phase"][valid]
    mean = np.broadcast_to(prior_mean, (len(obs), 2)).copy()
    cov = np.broadcast_to(prior_cov, (len(obs), 2, 2)).copy()
    measurement_variance = (noise * spread)**2
    identity = np.eye(2)
    increments = 1e-5 * identity
    for tick, offset in enumerate(base.HISTORY_OFFSETS):
        gain = cov[:, :, 0] / (cov[:, 0, 0] + measurement_variance)[:, None]
        mean += (obs[:, tick] - mean[:, 0])[:, None] * gain
        # Joseph form preserves covariance symmetry and positivity up to roundoff.
        update = np.broadcast_to(identity, cov.shape).copy()
        update[:, :, 0] -= gain
        cov = update @ cov @ update.transpose(0, 2, 1)
        cov += measurement_variance * gain[:, :, None] * gain[:, None, :]
        if offset < 0:
            angle = phase + offset * base.OMEGA * base.DT
            propagated = base.advance(mean, angle, SUBSTEPS)
            jacobian = np.stack([
                (base.advance(mean + step, angle, SUBSTEPS)
                 - base.advance(mean - step, angle, SUBSTEPS)) / (2e-5)
                for step in increments
            ], axis=2)
            cov = jacobian @ cov @ jacobian.transpose(0, 2, 1)
            mean = propagated
    cov = (cov + cov.transpose(0, 2, 1)) * 0.5
    return mean, cov


def visit(position, last):
    """Retain the previous well in the gap between the observed core thresholds."""
    return np.where(position >= base.CORE, 1, np.where(position <= -base.CORE, -1, last))


def record_entry(position, last, first, target, tick):
    current = visit(position, last)
    first = np.where((first == 0) & (current != last) & (current == target), tick, first)
    return current, first


def acceleration(x, v, force):
    return x - x * x * x - 0.2 * v + force


def advance_particles(x, v, phase, substeps):
    """Use the same RK4 method as base.advance, sharing drive evaluations across particles."""
    step = base.DT / substeps
    for substep in range(substeps):
        angle = phase + base.OMEGA * step * substep
        f0 = 0.30 * np.cos(angle)
        fm = 0.30 * np.cos(angle + base.OMEGA * step * 0.5)
        f1 = 0.30 * np.cos(angle + base.OMEGA * step)
        a = acceleration(x, v, f0)
        vb = v + 0.5 * step * a
        b = acceleration(x + 0.5 * step * v, vb, fm)
        vc = v + 0.5 * step * b
        c = acceleration(x + 0.5 * step * vb, vc, fm)
        vd = v + step * c
        d = acceleration(x + step * vc, vd, f1)
        x = x + (step / 6) * (v + 2 * vb + 2 * vc + vd)
        v = v + (step / 6) * (a + 2 * b + 2 * c + d)
    return x, v


def normal_nodes(power):
    uniform = qmc.Sobol(d=2, scramble=True, seed=ENSEMBLE_SEED).random_base2(power)
    return ndtri(np.clip(uniform, 1e-12, 1 - 1e-12))


def entry_probabilities(mean, cov, phase, well, nodes, substeps=SUBSTEPS):
    """Return probabilities for late, useful and no first target-well switch."""
    chol = np.linalg.cholesky(cov + 1e-10 * np.eye(2))
    probabilities = np.empty((len(mean), 3))
    for start in range(0, len(mean), BATCH):
        group = slice(start, start + BATCH)
        samples = mean[group, None, :] + nodes @ chol[group].transpose(0, 2, 1)
        x, v = samples[..., 0], samples[..., 1]
        angle = phase[group, None]
        target = -well[group, None]
        last = visit(x, well[group, None])
        first = np.zeros(x.shape, dtype=np.int8)
        for tick in base.FORECAST_OFFSETS:
            x, v = advance_particles(x, v, angle + (tick - 1) * base.OMEGA * base.DT, substeps)
            last, first = record_entry(x, last, first, target, tick)
        probabilities[group, 0] = ((first > 0) & (first < base.LEAD_MIN)).mean(axis=1)
        probabilities[group, 1] = ((first >= base.LEAD_MIN) & (first <= base.LEAD_MAX)).mean(axis=1)
        probabilities[group, 2] = (first == 0).mean(axis=1)
    return probabilities


def predict_physics(window, center, spread, noise, prior_mean, prior_cov):
    mean, cov = state_posterior(window, center, spread, noise, prior_mean, prior_cov)
    valid = window["available"]
    phase, well = window["phase"][valid], window["well"][valid]
    nodes = normal_nodes(ENSEMBLE_POWER)
    available = entry_probabilities(mean, cov, phase, well, nodes)
    np.testing.assert_allclose(available.sum(axis=1), 1.0, atol=1e-12)
    quantity = np.full((*valid.shape, 3), np.nan)
    quantity[valid] = available
    return np.where(valid, quantity[:, :, 1], -np.inf), quantity, (mean, cov, phase, well)


def predict_neural(window, center, spread, forecasts_lock, models, weights, heads):
    accum = []
    for index, model in enumerate(models):
        history = (window["history"] * spread + center - forecasts_lock["center"]) / forecasts_lock["spread"]
        hidden = base.readout_features(model, history, window["phase"])
        prediction = base.rollout(model, hidden, weights[index]) * forecasts_lock["spread"] + forecasts_lock["center"]
        design = np.column_stack((timing.direct_design(window), hidden[:, 4:],
                                  -window["well"].ravel()[:, None] * prediction))
        accum.append(timing.classify(design, heads[index]))
    probability = np.mean(accum, axis=0).reshape(*window["well"].shape, 3)
    return np.where(window["available"], probability[:, :, 1], -np.inf), probability


def thresholds_and_files(directory, prior, reservoirs):
    lock_path = directory / "lock.json"
    heads_path = directory / "heads.npz"
    forecasts_path = prior / "readouts.npz"
    forecasts_lock_path = prior / "lock.json"
    neural = json.loads(lock_path.read_text(encoding="utf-8"))
    forecast = json.loads(forecasts_lock_path.read_text(encoding="utf-8"))
    files = {"neural_settings": lock_path, "neural_heads": heads_path, "forecast_settings": forecasts_lock_path,
             "forecast_readouts": forecasts_path, "reservoirs": reservoirs}
    fingerprint = {name: base.file_hash(file) for name, file in files.items()}
    for actual, saved in ((fingerprint["forecast_readouts"], neural["prior_readout_sha256"]),
                          (fingerprint["forecast_settings"], neural["prior_lock_sha256"]),
                          (fingerprint["reservoirs"], neural["export_sha256"])):
        if actual != saved:
            raise ValueError("The frozen neural inputs do not match the timing model's settings")
    bundle, replay_error = base.load_models(reservoirs)
    with np.load(heads_path) as data:
        heads = [tuple(data[f"ordinary_forecast_{index}_{part}"] for part in ("center", "scale", "coefficients"))
                 for index in range(len(bundle["models"]))]
    with np.load(forecasts_path) as data:
        weights = data["B"]
    return neural, forecast, bundle["models"], weights, heads, fingerprint, replay_error


def verify_layer():
    last = np.array([-1, -1, -1, 1])
    target = np.ones(4)
    first = np.zeros(4)
    schedule = {3: [0.5, -0.5, -0.5, 0.5], 4: [0.55, 0.55, -0.5, 0.6],
                8: [-0.5, 0.6, -0.5, -0.5], 9: [0.6, 0.6, -0.5, 0.6],
                16: [0.6, 0.6, 0.6, 0.6]}
    for tick, position in schedule.items():
        last, first = record_entry(np.array(position), last, first, target, tick)
    np.testing.assert_array_equal(first, [3, 4, 16, 9])

    rng = np.random.default_rng(621403)
    state = rng.uniform(-1.4, 1.4, size=(12, 16, 2))
    phase = rng.uniform(0, 2 * np.pi, (12, 1))
    updated = advance_particles(state[..., 0], state[..., 1], phase, SUBSTEPS)
    expected = base.advance(state.reshape(-1, 2), np.repeat(phase[:, 0], 16), SUBSTEPS)
    np.testing.assert_allclose(np.stack(updated, axis=2).reshape(-1, 2), expected, rtol=0, atol=2e-15)
    return float(np.max(np.abs(np.stack(updated, axis=2).reshape(-1, 2) - expected)))


def replay_neural(directory, lock, predictor):
    """Check a subset of the previous held-out score artifact without retraining."""
    train_count, train_seed = lock["splits"]["test"]
    data = base.dataset(train_count, train_seed)
    for name in ("state", "initial", "noise"):
        data[name] = data[name][:3]
    window = base.make_windows(data, lock["noise"], lock["center"], lock["spread"])
    scores, _ = predictor(window)
    with np.load(directory / "test_log.npz") as saved:
        np.testing.assert_array_equal(window["available"], saved["available"][:3])
        actual = saved["score_ordinary_forecast"][:3][window["available"]]
    maximum = float(np.max(np.abs(scores[window["available"]] - actual)))
    if maximum > 2e-10:
        raise ValueError(f"Frozen neural score replay failed: {maximum}")
    return maximum


def stability_check(posterior, probabilities, window):
    valid_probability = probabilities[window["available"], 1]
    indices = np.linspace(0, len(valid_probability) - 1, min(512, len(valid_probability)), dtype=int)
    sampled = [value[indices] for value in posterior]
    finer_step = entry_probabilities(*sampled, normal_nodes(ENSEMBLE_POWER), substeps=2 * SUBSTEPS)
    finer_ensemble = entry_probabilities(*sampled, normal_nodes(ENSEMBLE_POWER + 1))
    errors = [np.abs(result[:, 1] - valid_probability[indices]) for result in (finer_step, finer_ensemble)]
    keys = ("half_step_probability_change", "double_ensemble_probability_change")
    return {"windows": len(indices), **{
        key: {"mean": float(np.mean(error)), "max": float(np.max(error)), "p95": float(np.quantile(error, .95))}
        for key, error in zip(keys, errors)}}


def main():
    location = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing", type=Path, default=location / "timing_holdout")
    parser.add_argument("--previous", type=Path, default=location / "confirmation")
    parser.add_argument("--reservoirs", type=Path, default=location / "reservoirs.json")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory")
    verification = {"rk4_replay_error": verify_layer()}
    timing.verify_timing_labels()
    base.verify_alert_scoring()
    neural, forecast, models, weights, heads, fingerprints, verification["julia_replay_error"] = thresholds_and_files(
        args.timing, args.previous, args.reservoirs)
    center, spread, noise = neural["center"], neural["spread"], neural["noise"]

    def neural_predict(window):
        return predict_neural(window, center, spread, forecast, models, weights, heads)

    verification["frozen_neural_replay_error"] = replay_neural(args.timing, neural, neural_predict)
    test_seed = TEST_SEED + 100 if args.smoke else TEST_SEED
    if test_seed in {value[1] for value in neural["splits"].values()} | {
            value[1] for value in forecast["definitions"].values()}:
        raise ValueError("The test seed is already in use by an earlier run")

    training = base.dataset(*neural["splits"]["train"])
    starts = base.MONITOR + base.HISTORY_OFFSETS[0]
    prior = training["state"][:, starts].reshape(-1, 2)
    prior_mean, prior_cov = prior.mean(axis=0), np.cov(prior.T)
    cal_count, cal_seed = neural["splits"]["calibrate"]
    calibration = base.make_windows(base.dataset(16 if args.smoke else cal_count, cal_seed), noise, center, spread)
    print("Calibrating the physics alarm.", flush=True)
    scores, _, _ = predict_physics(calibration, center, spread, noise, prior_mean, prior_cov)
    physics_threshold, cal_summary = timing.choose_threshold(scores, calibration)
    neural_threshold = neural["thresholds"]["ordinary_forecast"][0]
    neural_threshold = float(neural_threshold)
    lock = {"ensemble": 2**ENSEMBLE_POWER, "ensemble_seed": ENSEMBLE_SEED, "rk4_substeps_per_tick": SUBSTEPS,
            "train_split": neural["splits"]["train"], "calibration_split": [len(calibration["well"]), cal_seed],
            "test_split": [16 if args.smoke else 240, test_seed], "noise": noise,
            "warning_ticks": [base.LEAD_MIN, base.LEAD_MAX], "test_budget": base.BUDGET,
            "calibration_budget": timing.CALIBRATION_BUDGET, "threshold": {
                "physics": physics_threshold if np.isfinite(physics_threshold) else "+inf",
                "neural": neural_threshold if np.isfinite(neural_threshold) else "+inf"},
            "physics_calibration": cal_summary, "neural_calibration": neural["thresholds"]["ordinary_forecast"][1],
            "prior_mean": prior_mean.tolist(), "prior_covariance": prior_cov.tolist(),
            "fingerprints": fingerprints | {"physics": base.file_hash(Path(__file__)),
                                             "experiment": base.file_hash(Path(base.__file__)),
                                             "timing": base.file_hash(Path(timing.__file__))},
            "numpy": np.__version__, "scipy": base.scipy.__version__}
    args.out.mkdir(parents=True)
    timing.write_json(args.out / "lock.json", lock)
    print("Thresholds locked. Generating the matched holdout.", flush=True)
    test = base.dataset(*lock["test_split"])
    verification["truth_solver_max_state_error"] = base.verify_integration(test)
    windows = base.make_windows(test, noise, center, spread)
    lead, truth = timing.timing_labels(windows)
    started = time.perf_counter()
    physics_scores, physics_probabilities, posterior = predict_physics(
        windows, center, spread, noise, prior_mean, prior_cov)
    physics_seconds = time.perf_counter() - started
    print("Physics forecasts complete. Scoring the frozen neural model.", flush=True)
    started = time.perf_counter()
    neural_scores, neural_probabilities = neural_predict(windows)
    neural_seconds = time.perf_counter() - started
    physics_stats, physics_counts = timing.metrics(physics_scores, physics_probabilities, windows, truth, physics_threshold)
    neural_stats, neural_counts = timing.metrics(neural_scores, neural_probabilities, windows, truth, neural_threshold)
    summary = {"physics": physics_stats, "neural": neural_stats,
               "physics_minus_neural": base.interval(physics_counts, neural_counts),
               "forecast_seconds": {"physics": physics_seconds, "neural": neural_seconds},
               "numerical_sensitivity": stability_check(posterior, physics_probabilities, windows),
               "verification": verification}
    np.savez_compressed(args.out / "test_log.npz", initial=test["initial"], true_switch=windows["switch"],
                        causal_well=windows["well"], available=windows["available"], lead=lead, timing_class=truth,
                        physics_scores=physics_scores, physics_probabilities=physics_probabilities, physics_counts=physics_counts,
                        neural_scores=neural_scores, neural_probabilities=neural_probabilities, neural_counts=neural_counts)
    timing.write_json(args.out / "results.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

