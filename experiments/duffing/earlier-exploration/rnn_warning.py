"""Train and evaluate timing-warning models on the same nominal Duffing records."""

import argparse
import json
import platform
from pathlib import Path

import experiment as base
import numpy as np
import physics_timing_warning as physics
import scipy
import timing_warning as timing
import torch
from torch import nn


ROOT = Path(__file__).resolve().parent
SPLITS = {"train": (192, 622101), "select": (128, 622102),
          "calibrate": (128, 622103), "test": (240, 622104)}
SMOKE_SPLITS = {"train": (24, 622111), "select": (16, 622112),
                "calibrate": (16, 622113), "test": (16, 622114)}
INITIALIZATIONS = (622121, 622122, 622123)
BOOTSTRAP_SEED = 622131
NOISE = 0.10
FEATURES = ("standardized_position", "cos_phase", "sin_phase", "reading_available", "observed_core")
HIDDEN = 32
BATCH = 256
LEARNING_RATE = 0.001
EPOCHS = 30
ANGLES = base.MONITOR[:, None] + base.HISTORY_OFFSETS


class TimingGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.recurrent = nn.GRU(len(FEATURES), HIDDEN, batch_first=True)
        self.head = nn.Linear(HIDDEN, len(timing.LABELS))

    def forward(self, history):
        states, _ = self.recurrent(history)
        return self.head(states[:, -1])


def causal_inputs(observed, initial_phase, center, spread):
    """Make inputs from the measured record, with forward fill through gaps."""
    present = np.isfinite(observed)
    ticks = np.arange(observed.shape[1])
    previous = np.maximum.accumulate(np.where(present, ticks, -1), axis=1)
    filled = np.take_along_axis(observed, np.maximum(previous, 0), axis=1)
    standardized = np.where(previous >= 0, (filled - center) / spread, 0.0)
    phase = initial_phase[:, None] + ticks * base.OMEGA * base.DT
    cores = base.well_history(observed)
    return np.stack((standardized[:, ANGLES], np.cos(phase[:, ANGLES]),
                     np.sin(phase[:, ANGLES]), present[:, ANGLES], cores[:, ANGLES]), axis=-1)


def records(data, center, spread):
    clean_position = data["state"][:, :, 0]
    observed = clean_position + NOISE * spread * data["noise"]
    window = base.make_windows(data, NOISE, center, spread)
    lead, labels = timing.timing_labels(window)
    features = causal_inputs(observed, data["initial"][:, 2], center, spread)
    np.testing.assert_array_equal(features[..., 0], window["history"])
    np.testing.assert_array_equal(features[:, :, -1, 4], window["well"])
    return window, features, lead, labels


def verify_inputs(data, center, spread):
    phase = data["initial"][:3, 2]
    observed = data["state"][:3, :, 0] + NOISE * spread * data["noise"][:3]
    observed[:, :3] = np.nan
    observed[:, 12:16] = np.nan
    original = causal_inputs(observed, phase, center, spread)
    origin = 24
    altered = observed.copy()
    altered[:, origin + 1:] = np.where(altered[:, origin + 1:] > 0, -2., 2.)
    changed = causal_inputs(altered, phase, center, spread)
    stop = origin - base.FIRST + 1
    np.testing.assert_array_equal(original[:, :stop], changed[:, :stop])
    np.testing.assert_array_equal(original[..., 3].astype(bool), np.isfinite(observed[:, ANGLES]))
    np.testing.assert_array_equal(original[:, 0, :2, 0], 0.)
    np.testing.assert_array_equal(original[:, 0, 11:15, 0], np.repeat(original[:, 0, 10:11, 0], 4, axis=1))
    np.testing.assert_array_equal(original[:, 0, 11:15, 4], np.repeat(original[:, 0, 10:11, 4], 4, axis=1))
    torch.manual_seed(INITIALIZATIONS[0])
    model = TimingGRU()
    inputs = torch.as_tensor(original[:, :stop].reshape(-1, base.HISTORY, len(FEATURES)), dtype=torch.float32)
    future_changed = torch.as_tensor(changed[:, :stop].reshape(inputs.shape), dtype=torch.float32)
    with torch.no_grad():
        torch.testing.assert_close(model(inputs), model(future_changed), rtol=0, atol=0)

    tiny = inputs[[0, stop, 2 * stop]]
    target = torch.tensor([0, 1, 2])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()
    initial = float(loss_fn(model(tiny), target).detach())
    for _ in range(70):
        optimizer.zero_grad()
        logits = model(tiny)
        loss = loss_fn(logits, target)
        loss.backward()
        if not all(torch.isfinite(parameter.grad).all() for parameter in model.parameters()):
            raise ValueError("Nonfinite GRU gradient")
        optimizer.step()
    logits = model(tiny).detach()
    final = float(loss_fn(logits, target))
    if logits.shape != (3, 3) or final >= initial / 5:
        raise ValueError(f"GRU did not fit the three-window fixture: {initial} -> {final}")
    torch.testing.assert_close(logits.softmax(dim=1).sum(dim=1), torch.ones(3))
    return {"future_mutation_invariant": True, "missing_values_carried_forward": True,
            "tiny_batch_initial_loss": initial, "tiny_batch_final_loss": final}


def fit_gru(train, selected, seed, epochs):
    train_window, train_features, _, train_labels = train
    select_window, select_features, _, select_labels = selected
    train_valid = train_window["available"]
    select_valid = select_window["available"]
    x = torch.as_tensor(train_features[train_valid], dtype=torch.float32)
    y = torch.as_tensor(train_labels[train_valid], dtype=torch.long)
    val_x = torch.as_tensor(select_features[select_valid], dtype=torch.float32)
    val_y = torch.as_tensor(select_labels[select_valid], dtype=torch.long)
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    model = TimingGRU()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    curve = []
    best_loss = float("inf")
    best_epoch, best_weights = None, None
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for indices in torch.randperm(len(x), generator=order).split(BATCH):
            optimizer.zero_grad()
            loss = loss_fn(model(x[indices]), y[indices])
            loss.backward()
            optimizer.step()
            train_loss += float(loss.detach()) * len(indices)
        model.eval()
        with torch.inference_mode():
            val_loss = sum(float(loss_fn(model(features), labels)) * len(labels)
                           for features, labels in zip(val_x.split(2048), val_y.split(2048))) / len(val_x)
        if not np.isfinite([train_loss, val_loss]).all():
            raise ValueError(f"Nonfinite training loss at seed {seed}, epoch {epoch}")
        curve.append({"epoch": epoch, "train_loss": train_loss / len(x), "selection_loss": val_loss})
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_weights = {name: value.detach().clone() for name, value in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"GRU {seed}, epoch {epoch}/{epochs}, selection loss {val_loss:.4f}", flush=True)
    model.load_state_dict(best_weights)
    model.eval()
    return model, {"seed": seed, "selected_epoch": best_epoch, "curve": curve}


def distribution(valid, predictions):
    if not np.isfinite(predictions).all() or np.any((predictions < 0) | (predictions > 1)):
        raise ValueError("Timing probabilities must be finite and within [0, 1]")
    np.testing.assert_allclose(predictions.sum(axis=1), 1., atol=2e-7, rtol=0)
    result = np.full((*valid.shape, len(timing.LABELS)), np.nan)
    result[valid] = predictions
    return result


def predict_all(record, logistic, gru_models, reservoir, prior, center, spread):
    window, features, _, _ = record
    valid = window["available"]
    x = features[valid]
    design = x.reshape(len(x), -1)
    logistic_probability = distribution(valid, timing.classify(design, logistic))
    feature_batches = torch.as_tensor(x, dtype=torch.float32).split(2048)
    with torch.inference_mode():
        gru_probability = np.mean([np.concatenate([model(batch).softmax(dim=1).numpy()
                                                  for batch in feature_batches])
                                   for model in gru_models], axis=0, dtype=np.float64)
    archived_lock, forecast, models, weights, heads = reservoir
    frozen_center, frozen_spread = archived_lock["center"], archived_lock["spread"]
    archived_window = window | {"history": (window["history"] * spread + center - frozen_center) / frozen_spread}
    _, neural_probability = physics.predict_neural(archived_window, frozen_center, frozen_spread,
                                                   forecast, models, weights, heads)
    _, observer_probability, _ = physics.predict_physics(window, center, spread, NOISE, *prior)
    return {"logistic": logistic_probability, "gru": distribution(valid, gru_probability),
            "reservoir": distribution(valid, neural_probability[valid]), "physics": observer_probability}


def alert_starts(score, threshold):
    active = np.isfinite(score) & (score >= threshold)
    return active & ~np.pad(active[:, :-1], ((0, 0), (1, 0)))


def reliability(scores, labels):
    indexes = np.minimum((scores * 10).astype(int), 9)
    return [{"lower": i / 10, "upper": (i + 1) / 10, "count": int(chosen.sum()),
             "mean_probability": float(scores[chosen].mean()) if chosen.any() else None,
             "observed_fraction": float((labels[chosen] == 1).mean()) if chosen.any() else None}
            for i in range(10) for chosen in (indexes == i,)]


def summarize(probability, window, labels, threshold):
    score = probability[..., 1]
    summary, counts = timing.metrics(score, probability, window, labels, threshold)
    rescored, leads = base.score_alerts(score, window, threshold)
    np.testing.assert_array_equal(rescored, counts)
    summary["lead_quartiles"] = np.quantile(leads, [0.25, 0.5, 0.75]).tolist() if leads else None
    summary["meets_test_cap"] = bool(summary["uncredited_per_100_periods"] <= base.BUDGET)
    starts = alert_starts(score, threshold)
    by_direction = {}
    for direction, name in ((-1, "left"), (1, "right")):
        directional_window = window | {"switch": np.where(window["switch"] == direction, direction, 0)}
        directional_score = (starts & (-window["well"] == direction)).astype(float)
        directional_counts, _ = base.score_alerts(directional_score, directional_window, 0.5)
        by_direction[name] = {"hits": int(directional_counts[:, 0].sum()),
                              "events": int(directional_counts[:, 1].sum())}
    for field in ("hits", "events"):
        if sum(result[field] for result in by_direction.values()) != summary[field]:
            raise ValueError("Directional scoring does not sum to the primary result")
    valid = window["available"]
    summary["by_direction"] = by_direction
    summary["reliability"] = reliability(score[valid], labels[valid])
    return summary, counts, starts


def bootstrap(counts):
    trajectories = len(counts["gru"])
    indices = np.random.default_rng(BOOTSTRAP_SEED).integers(0, trajectories, size=(4000, trajectories))
    recall, alerts, alert_intervals = {}, {}, {}
    for name, per_trajectory in counts.items():
        hits, events, uncredited, _, ticks, _ = per_trajectory[indices].sum(axis=1).T
        recall[name] = hits / np.maximum(events, 1)
        alerts[name] = 1600 * uncredited / ticks
        alert_intervals[name] = np.quantile(alerts[name], [0.025, 0.975]).tolist()
    comparisons = {}
    for name in (arm for arm in counts if arm != "gru"):
        comparisons[f"gru_minus_{name}"] = {
            "recall_difference": float(base.rates(counts["gru"])["recall"] - base.rates(counts[name])["recall"]),
            "recall_difference_ci": np.quantile(recall["gru"] - recall[name], [0.025, 0.975]).tolist(),
            "alert_rate_difference_ci": np.quantile(alerts["gru"] - alerts[name], [0.025, 0.975]).tolist(),
        }
    return {"alert_rate_ci": alert_intervals, "paired_comparisons": comparisons}


def check_split_seeds(splits):
    known = {612205, 621403, 621501}
    for path in ROOT.glob("*/lock.json"):
        archived = json.loads(path.read_text(encoding="utf-8"))
        for key in ("definitions", "splits"):
            known.update(seed for _, seed in archived.get(key, {}).values())
        for key in ("train_split", "calibration_split", "test_split"):
            if key in archived:
                known.add(archived[key][1])
    seeds = {seed for _, seed in splits.values()}
    if len(seeds) != len(splits) or seeds & known:
        raise ValueError("An experiment split reuses another split or an archived seed")


def class_counts(record):
    window, _, _, labels = record
    return np.bincount(labels[window["available"]], minlength=3).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory")

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    splits = SMOKE_SPLITS if args.smoke else SPLITS
    seeds = INITIALIZATIONS[:1] if args.smoke else INITIALIZATIONS
    epochs = 3 if args.smoke else EPOCHS
    check_split_seeds(splits)
    base.verify_alert_scoring()
    timing.verify_timing_labels()
    rk4_error = physics.verify_layer()
    archived_lock, forecast, models, weights, heads, fingerprints, replay_error = physics.thresholds_and_files(
        ROOT / "timing_holdout", ROOT / "confirmation", ROOT / "reservoirs.json")
    reservoir = (archived_lock, forecast, models, weights, heads)
    def frozen_predictor(window):
        return physics.predict_neural(window, archived_lock["center"], archived_lock["spread"],
                                      forecast, models, weights, heads)

    replay_score_error = physics.replay_neural(ROOT / "timing_holdout", archived_lock, frozen_predictor)
    development = {name: base.dataset(*splits[name]) for name in ("train", "select", "calibrate")}
    training = development["train"]
    train_position = training["state"][:, :, 0]
    center, spread = float(train_position.mean()), float(train_position.std(ddof=1))
    starts = training["state"][:, ANGLES[:, 0]].reshape(-1, 2)
    prior = (starts.mean(axis=0), np.cov(starts.T))
    checks = verify_inputs(training, center, spread)
    checks.update({"physics_rk4_replay_error": rk4_error, "reservoir_export_replay_error": replay_error,
                   "frozen_score_replay_error": replay_score_error})
    development_records = {name: records(data, center, spread) for name, data in development.items()}
    fingerprints.update({path.stem: base.file_hash(path) for path in
                         (Path(__file__), Path(base.__file__), Path(timing.__file__), Path(physics.__file__))})
    lock = {"smoke": args.smoke, "splits": splits, "noise_fraction": NOISE,
            "center": center, "spread": spread, "position_noise_std": NOISE * spread,
            "timing_classes": timing.LABELS, "features": FEATURES, "history_ticks": base.HISTORY,
            "monitored_ticks": [base.FIRST, base.STOP - 1], "warning_ticks": [base.LEAD_MIN, base.LEAD_MAX],
            "core_threshold": base.CORE, "calibration_budget": timing.CALIBRATION_BUDGET,
            "test_budget": base.BUDGET, "scorer": "archived rising episodes and one-to-one direction matching",
            "nominal_equation": {"damping": 0.20, "drive_amplitude": 0.30, "drive_frequency": base.OMEGA},
            "physics": {"prior_mean": prior[0].tolist(), "prior_covariance": prior[1].tolist(),
                        "ensemble_seed": physics.ENSEMBLE_SEED, "particles": 2**physics.ENSEMBLE_POWER,
                        "rk4_substeps_per_tick": physics.SUBSTEPS},
            "logistic_penalty": timing.PENALTY,
            "gru": {"seeds": seeds, "hidden_units": HIDDEN, "epochs": epochs, "batch_size": BATCH,
                    "learning_rate": LEARNING_RATE, "checkpoint_selection": "lowest selection cross-entropy",
                    "aggregation": "mean of selected model probabilities"},
            "bootstrap": {"seed": BOOTSTRAP_SEED, "replicates": 4000, "unit": "trajectory"},
            "frozen_reservoir_previous_training": {"timing": archived_lock["splits"]["train"],
                                                   "rollout": forecast["definitions"]["train"],
                                                   "normalization": [archived_lock["center"], archived_lock["spread"]]},
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "scipy": scipy.__version__, "torch": str(torch.__version__)},
            "source_and_model_hashes": fingerprints,
            "development_class_counts": {name: class_counts(record) for name, record in development_records.items()}}
    args.out.mkdir(parents=True)
    timing.write_json(args.out / "protocol.json", lock)

    train_window, train_features, _, train_labels = development_records["train"]
    valid = train_window["available"]
    logistic = timing.fit_head(train_features[valid].reshape(valid.sum(), -1), train_labels[valid])
    np.savez_compressed(args.out / "logistic.npz", center=logistic[0], scale=logistic[1], coefficients=logistic[2])
    gru_models, curves = [], []
    for seed in seeds:
        model, curve = fit_gru(development_records["train"], development_records["select"], seed, epochs)
        gru_models.append(model)
        curves.append(curve)
        torch.save(model.state_dict(), args.out / f"gru_{seed}.pt")
    timing.write_json(args.out / "training.json", {"runs": curves})

    print("Calibrating all four alert thresholds on shared records.", flush=True)
    calibration = development_records["calibrate"]
    cal_probability = predict_all(calibration, logistic, gru_models, reservoir, prior, center, spread)
    thresholds, calibration_metrics = {}, {}
    for name, probability in cal_probability.items():
        thresholds[name], calibration_metrics[name] = timing.choose_threshold(probability[..., 1], calibration[0])
    weights_paths = ["logistic.npz", *(f"gru_{seed}.pt" for seed in seeds)]
    timing.write_json(args.out / "lock.json", lock | {
        "thresholds": {name: threshold if np.isfinite(threshold) else "+inf" for name, threshold in thresholds.items()},
        "calibration": calibration_metrics,
        "checkpoints_sha256": {filename: base.file_hash(args.out / filename) for filename in weights_paths},
        "gru_selected_epochs": {str(run["seed"]): run["selected_epoch"] for run in curves},
    })

    print("Thresholds locked. Generating and evaluating the fresh holdout.", flush=True)
    test_data = base.dataset(*splits["test"])
    checks["dop853_eight_trajectory_max_state_error"] = base.verify_integration(test_data)
    test = records(test_data, center, spread)
    window, _, lead, labels = test
    probabilities = predict_all(test, logistic, gru_models, reservoir, prior, center, spread)
    tick = np.broadcast_to(base.MONITOR, window["well"].shape)
    ids = np.broadcast_to(np.arange(len(tick))[:, None], tick.shape)
    log = {"trajectory_id": ids.ravel(), "tick": tick.ravel(), "observed_core": window["well"].ravel(),
           "target_direction": -window["well"].ravel(), "available": window["available"].ravel(),
           "first_target_tick": np.where(lead > 0, tick + lead, -1).ravel(),
           "timing_class": np.where(window["well"] != 0, labels, -1).ravel(),
           "true_switch_by_trajectory_tick": window["switch"]}
    summaries, counts = {}, {}
    for name, probability in probabilities.items():
        summaries[name], counts[name], alert = summarize(probability, window, labels, thresholds[name])
        log[f"probabilities_{name}"] = probability.reshape(-1, 3)
        log[f"alert_start_{name}"] = alert.ravel()
        log[f"counts_{name}"] = counts[name]
    np.savez_compressed(args.out / "test_log.npz", **log)
    timing.write_json(args.out / "results.json", {"class_counts": class_counts(test), "checks": checks,
                      "models": summaries, "uncertainty": bootstrap(counts)})
    print(f"Completed {len(tick)} matched trajectories with {summaries['gru']['events']} eligible switches.", flush=True)


if __name__ == "__main__":
    main()
