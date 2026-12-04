"""Matched Duffing warning experiment on held-out oscillator configurations."""

import argparse
import json
import platform
from itertools import product
from pathlib import Path

import numpy as np
import rnn_warning as study
import scipy
import torch
import transition_features as dynamics
from torch import nn


ARMS = ("parameter_gru", "central_gru", "stm_gru", "stt_gru", "cheb_stt_gru")
NOMINAL = np.array([0.20, 0.30, 1.20])
SPREAD = np.array([0.03, 0.05, 0.12])
DESIGN = {
    "train": list(product((-1., 1.), repeat=3)) + [(0., 0., 0.), (-.5, .5, -.5), (.5, -.5, .5)],
    "select": [(-.65, -.35, .35), (.65, .35, -.35), (0., .75, -.65)],
    "calibrate": [(-.7, .25, .5), (.7, -.25, -.5), (-.3, -.7, -.25), (.3, .7, .25)],
    "test": [(-.75, -.5, -.5), (.75, .5, .5), (-.5, .75, -.75), (.5, -.75, .75),
             (.25, .25, -.25), (1.25, 0., 0.), (0., -1.25, 0.), (0., 0., 1.25)],
}
COUNTS = {"train": 24, "select": 40, "calibrate": 48, "test": 56}
SEED_BASE = 623000
INITIALIZATIONS = (623101, 623102)
BOOTSTRAP = 623120
EPOCHS = 20
NOISE = 0.10
EXTRA_DIM = 19


class ConditionedGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.recurrent = nn.GRU(len(study.FEATURES) + 3, study.HIDDEN, batch_first=True)
        self.head = nn.Linear(study.HIDDEN + EXTRA_DIM, 3)

    def forward(self, history, extra):
        hidden, _ = self.recurrent(history)
        return self.head(torch.cat((hidden[:, -1], extra), dim=1))


def observations(position, initial_phase, center, scale):
    history = study.causal_inputs(position, initial_phase, center, scale)
    well = history[:, :, -1, 4].astype(int)
    available = (well != 0) & history[:, :, :, 3].all(axis=2)
    phase = initial_phase[:, None] + study.base.MONITOR * dynamics.ANGLE_STEP
    return history, well, available, phase


def physics_features(position, phase, well, config, scale, prior, reference):
    mean, covariance = dynamics.posterior(position, phase, config, NOISE * scale, prior)
    central, probabilities, elapsed = dynamics.forecast(mean, covariance, phase, well, config, reference=reference)
    return central * (-well[:, None]) / scale, probabilities, elapsed


def verify_causality(raw, center, scale, prior):
    initial, state, normal_noise, config = raw
    position = state[:2, :, 0] + NOISE * scale * normal_noise[:2]
    altered = position.copy()
    origin = 30
    altered[:, origin + 1:] = np.where(altered[:, origin + 1:] > 0, -2., 2.)
    index = origin - study.base.FIRST
    features = []
    for values in (position, altered):
        history, well, _, phase = observations(values, initial[:2, 2], center, scale)
        physical = physics_features(values[:, study.ANGLES[index]], phase[:, index], well[:, index],
                                    config, scale, prior, True)
        features.append((history[:, index], physical[0], physical[1]))
    np.testing.assert_array_equal(features[0][0], features[1][0])
    np.testing.assert_array_equal(features[0][1], features[1][1])
    for name in features[0][2]:
        np.testing.assert_array_equal(features[0][2][name], features[1][2][name])
    return True


def make_design(smoke):
    design = {}
    for index, (split, coordinates) in enumerate(DESIGN.items()):
        chosen = coordinates[:2] if smoke else coordinates
        design[split] = [{"id": f"{split}_{i}", "normalized": values,
                          "config": (NOMINAL + SPREAD * values).tolist(),
                          "count": 5 if smoke else COUNTS[split],
                          "seed": SEED_BASE + 1000 * smoke + 20 * index + i}
                         for i, values in enumerate(chosen)]
    points = [tuple(row["config"]) for rows in design.values() for row in rows]
    if len(points) != len(set(points)):
        raise ValueError("Configurations must be disjoint across splits")
    return design


def raw_data(row):
    rng = np.random.default_rng(row["seed"])
    initial = rng.uniform([-1.5, -1, 0], [1.5, 1, 2 * np.pi], size=(row["count"], 3))
    state = dynamics.integrate(initial, row["config"])
    return initial, state, rng.standard_normal(state.shape[:2]), row["config"]


def make_records(rows, raw, center, scale, prior, reference=False):
    windows, histories, center_features, labels, leads = [], [], [], [], []
    forecasts = {name: [] for name in ("stm", "stt", "cheb_stt")}
    if reference:
        forecasts["direct"] = []
    timing = np.zeros(2)
    refinement = {}
    for row, (initial, state, noise, config) in zip(rows, raw, strict=True):
        clean = state[..., 0]
        if reference:
            refined = dynamics.integrate(initial[:4], config, substeps=48)
            np.testing.assert_array_equal(study.base.well_history(refined[..., 0]), study.base.well_history(clean[:4]))
            error = float(np.max(np.abs(refined - state[:4])))
            if error > 0.01:
                raise ValueError(f"Truth integration failed refinement for {row['id']}: {error}")
            refinement[row["id"]] = error
        observed = clean + NOISE * scale * noise
        history, well, valid, phase = observations(observed, initial[:, 2], center, scale)
        context = np.broadcast_to(row["normalized"], (*history.shape[:-1], 3))
        histories.append(np.concatenate((history, context), axis=-1)[valid].astype(np.float32))
        core = study.base.well_history(clean)
        switches = np.where((core[:, 1:] != core[:, :-1]) & (core[:, :-1] != 0), core[:, 1:], 0)
        switch = np.pad(switches, ((0, 0), (1, 0)))
        window = {"well": well, "available": valid, "switch": switch}
        lead, label = study.timing.timing_labels(window)
        windows.append(window)
        labels.append(label)
        leads.append(lead)
        position = observed[:, study.ANGLES][valid]
        print(f"Computing features for {row['id']} ({len(position)} origins).", flush=True)
        center_parts, probability_parts = [], {name: [] for name in forecasts}
        for index in range(0, len(position), 1024):
            section = slice(index, index + 1024)
            central, probabilities, elapsed = physics_features(position[section], phase[valid][section],
                                                                well[valid][section], config, scale, prior, reference)
            center_parts.append(central)
            for name in forecasts:
                probability_parts[name].append(probabilities[name])
            timing += elapsed
        center_features.append(np.concatenate(center_parts).astype(np.float32))
        for name in forecasts:
            forecasts[name].append(np.concatenate(probability_parts[name]).astype(np.float32))
    record = {name: np.concatenate([window[name] for window in windows]) for name in windows[0]}
    record.update({"history": np.concatenate(histories), "central": np.concatenate(center_features),
                   "labels": np.concatenate(labels), "leads": np.concatenate(leads),
                   "forecasts": {name: np.concatenate(parts) for name, parts in forecasts.items()},
                   "feature_seconds": {"shared_variational": timing[0], "chebyshev_increment": timing[1]},
                   "truth_refinement_max_error": refinement})
    return record


def model_inputs(record, name):
    features = np.zeros((len(record["history"]), EXTRA_DIM), dtype=np.float32)
    if name != "parameter_gru":
        features[:, :16] = record["central"]
    if name not in ("parameter_gru", "central_gru"):
        features[:, 16:] = record["forecasts"][name.removesuffix("_gru")]
    return torch.from_numpy(record["history"]), torch.from_numpy(features)


def train_model(training, selection, arm, seed, epochs):
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    model = ConditionedGRU()
    x, extra = model_inputs(training, arm)
    vx, vextra = model_inputs(selection, arm)
    y, vy = (torch.from_numpy(record["labels"][record["available"]]) for record in (training, selection))
    optimizer = torch.optim.Adam(model.parameters(), lr=study.LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    best_loss = np.inf
    curve = []
    for epoch in range(1, epochs + 1):
        model.train()
        training_loss = 0.
        for ids in torch.randperm(len(x), generator=order).split(study.BATCH):
            optimizer.zero_grad()
            loss = criterion(model(x[ids], extra[ids]), y[ids])
            loss.backward()
            optimizer.step()
            training_loss += float(loss.detach()) * len(ids)
        model.eval()
        with torch.inference_mode():
            validation_loss = sum(float(criterion(model(u, f), t)) * len(t) for u, f, t in
                                  zip(vx.split(2048), vextra.split(2048), vy.split(2048), strict=True)) / len(vy)
        if not np.isfinite([training_loss, validation_loss]).all():
            raise ValueError(f"Nonfinite training loss for {arm}, epoch {epoch}")
        curve.append([training_loss / len(x), validation_loss])
        if validation_loss < best_loss:
            best_loss = validation_loss
            selected = epoch
            checkpoint = {name: value.detach().clone() for name, value in model.state_dict().items()}
        if epoch % 5 == 0 or epoch == epochs:
            print(f"{arm}, seed {seed}, epoch {epoch}/{epochs}, selection loss {validation_loss:.4f}", flush=True)
    return checkpoint, {"seed": seed, "selected_epoch": selected, "losses": curve}


def predict(record, models, arm):
    x, extra = model_inputs(record, arm)
    batches = list(zip(x.split(2048), extra.split(2048), strict=True))
    with torch.inference_mode():
        probability = np.mean([np.concatenate([model(u, f).softmax(dim=1).numpy() for u, f in batches])
                               for model in models], axis=0, dtype=np.float64)
    return study.distribution(record["available"], probability)


def checked_models(out, checkpoints):
    models = []
    for filename, digest in checkpoints.items():
        path = out / filename
        if study.base.file_hash(path) != digest:
            raise ValueError(f"Checkpoint hash changed: {filename}")
        model = ConditionedGRU()
        model.load_state_dict(torch.load(path, weights_only=True))
        models.append(model.eval())
    return models


def summarize(probability, record, threshold):
    score = probability[..., 1]
    counts, leads = study.base.score_alerts(score, record, threshold)
    result = study.base.rates(counts)
    result["lead_quartiles"] = np.quantile(leads, [.25, .5, .75]).tolist() if leads else None
    result["meets_cap"] = bool(result["uncredited_per_100_periods"] <= study.base.BUDGET)
    valid = record["available"]
    result["brier"] = float(np.mean((score[valid] - (record["labels"][valid] == 1))**2))
    return result, counts


def evaluation(record, models, thresholds, rows, output):
    config_labels = np.repeat([row["id"] for row in rows], [row["count"] for row in rows])
    tick = np.broadcast_to(study.base.MONITOR, record["well"].shape)
    log = {"configuration_id": config_labels, "tick": study.base.MONITOR, "well": record["well"],
           "available": record["available"], "labels": record["labels"], "switch": record["switch"],
           "first_target_tick": np.where(record["leads"] > 0, tick + record["leads"], -1)}
    summaries, counts = {}, {}
    for arm in models:
        probability = predict(record, models[arm], arm)
        threshold = thresholds[arm]
        result, counts[arm] = summarize(probability, record, threshold)
        log[f"probability_{arm}"] = probability
        log[f"counts_{arm}"] = counts[arm]
        result["configurations"] = {}
        for row in rows:
            mask = config_labels == row["id"]
            detail = {name: record[name][mask] for name in ("well", "available", "labels", "switch")}
            result["configurations"][row["id"]], _ = summarize(probability[mask], detail, threshold)
        summaries[arm] = result

    direct = record["forecasts"]["direct"]
    diagnostics = {}
    for name, values in record["forecasts"].items():
        diagnostics[name] = {"useful_probability_mae_vs_direct": float(np.mean(np.abs(values[:, 1] - direct[:, 1]))),
                             "timing_distribution_mae_vs_direct": float(np.mean(np.abs(values - direct))),
                             "useful_brier": float(np.mean((values[:, 1] - (record["labels"][record["available"]] == 1))**2))}
        log[f"physics_feature_{name}"] = study.distribution(record["available"], values)
    np.savez_compressed(output / "test_log.npz", **log)
    return summaries, counts, diagnostics


def comparisons(counts, rows):
    rng = np.random.default_rng(BOOTSTRAP)
    boundaries = np.cumsum([0] + [row["count"] for row in rows])
    indices = np.concatenate([rng.integers(start, stop, (4000, stop - start))
                              for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True)], axis=1)
    resampled = {name: per_trajectory[indices].sum(axis=1) for name, per_trajectory in counts.items()}
    recall = {name: totals[:, 0] / np.maximum(totals[:, 1], 1) for name, totals in resampled.items()}
    uncredited = {name: 1600 * totals[:, 2] / totals[:, 4] for name, totals in resampled.items()}
    pairs = [(name, "parameter_gru") for name in ARMS[1:]] + [("stm_gru", "central_gru"),
             ("stt_gru", "stm_gru"), ("cheb_stt_gru", "stt_gru")]
    return {"alert_rate_ci": {name: np.quantile(rate, [.025, .975]).tolist() for name, rate in uncredited.items()},
            "paired": {f"{left}_vs_{right}": {
                "recall_difference": study.base.rates(counts[left])["recall"] - study.base.rates(counts[right])["recall"],
                "recall_difference_ci": np.quantile(recall[left] - recall[right], [.025, .975]).tolist(),
                "alert_rate_difference_ci": np.quantile(uncredited[left] - uncredited[right], [.025, .975]).tolist(),
            } for left, right in pairs}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    study.base.verify_alert_scoring()
    study.timing.verify_timing_labels()
    checks = dynamics.verify()
    design = make_design(args.smoke)
    epochs = 2 if args.smoke else EPOCHS
    seeds = INITIALIZATIONS[:1] if args.smoke else INITIALIZATIONS
    raw = {split: [raw_data(row) for row in design[split]] for split in ("train", "select", "calibrate")}
    training_states = np.concatenate([row[1] for row in raw["train"]])
    center, scale = float(training_states[..., 0].mean()), float(training_states[..., 0].std(ddof=1))
    starts = training_states[:, study.ANGLES[:, 0]].reshape(-1, 2)
    prior = starts.mean(axis=0), np.cov(starts.T)
    checks["future_mutation_invariance"] = verify_causality(raw["train"][0], center, scale, prior)
    sources = (Path(__file__), Path(dynamics.__file__), Path(study.__file__), Path(study.base.__file__),
               Path(study.physics.__file__), Path(study.timing.__file__))
    specification = {"design": design, "smoke": args.smoke, "arms": ARMS, "noise": NOISE,
                     "features": study.FEATURES, "configuration_inputs": ["damping", "drive_amplitude", "frequency"],
                     "center": center, "scale": scale, "prior_mean": prior[0].tolist(), "prior_covariance": prior[1].tolist(),
                     "initial_state_bounds": [[-1.5, 1.5], [-1, 1], [0, 2 * np.pi]],
                     "samples_per_period": 16, "ticks": study.base.TICKS, "truth_rk4_substeps": 24,
                     "forecast_rk4_substeps": 4, "window_ticks": study.base.HISTORY,
                     "warning_ticks": [study.base.LEAD_MIN, study.base.LEAD_MAX], "epochs": epochs,
                     "hidden_units": study.HIDDEN, "batch_size": study.BATCH, "learning_rate": study.LEARNING_RATE,
                     "initializations": seeds, "calibration_budget": study.timing.CALIBRATION_BUDGET,
                     "test_cap": study.base.BUDGET, "chebyshev_radius": dynamics.COLLOCATION_RADIUS,
                     "chebyshev_order_per_axis": 3, "ensemble_nodes": dynamics.PARTICLES.tolist(),
                     "bootstrap": {"seed": BOOTSTRAP, "samples": 4000, "strata": "test configurations"},
                     "source_sha256": {path.name: study.base.file_hash(path) for path in sources},
                     "versions": {"python": platform.python_version(), "numpy": np.__version__,
                                  "scipy": scipy.__version__, "torch": str(torch.__version__)}}
    args.out.mkdir(parents=True)
    study.timing.write_json(args.out / "protocol.json", specification)
    records = {split: make_records(design[split], raw[split], center, scale, prior) for split in raw}
    training_curves, thresholds, checkpoints, calibration = {}, {}, {}, {}
    for arm in ARMS:
        training_curves[arm], checkpoints[arm] = [], {}
        for seed in seeds:
            best, curve = train_model(records["train"], records["select"], arm, seed, epochs)
            filename = f"{arm}_{seed}.pt"
            torch.save(best, args.out / filename)
            checkpoints[arm][filename] = study.base.file_hash(args.out / filename)
            training_curves[arm].append(curve)
        models = checked_models(args.out, checkpoints[arm])
        probability = predict(records["calibrate"], models, arm)
        thresholds[arm], calibration[arm] = study.timing.choose_threshold(probability[..., 1], records["calibrate"])
    study.timing.write_json(args.out / "training.json", training_curves)
    study.timing.write_json(args.out / "lock.json", specification | {"checkpoint_sha256": checkpoints,
        "thresholds": {name: value if np.isfinite(value) else "+inf" for name, value in thresholds.items()},
        "calibration": calibration})

    print("All checkpoints and thresholds locked. Generating held-out configurations.", flush=True)
    test = make_records(design["test"], [raw_data(row) for row in design["test"]], center, scale, prior, reference=True)
    models = {arm: checked_models(args.out, checkpoints[arm]) for arm in ARMS}
    summaries, counts, diagnostic = evaluation(test, models, thresholds, design["test"], args.out)
    study.timing.write_json(args.out / "results.json", {"models": summaries,
        "sampling_uncertainty": comparisons(counts, design["test"]), "physics_diagnostic": diagnostic,
        "checks": checks | {"test_truth_refinement": test["truth_refinement_max_error"]},
        "feature_seconds": {name: record["feature_seconds"] for name, record in (records | {"test": test}).items()},
        "class_counts": {name: np.bincount(record["labels"][record["available"]], minlength=3).tolist()
                         for name, record in (records | {"test": test}).items()}})
    print("Completed held-out configuration evaluation.", flush=True)


if __name__ == "__main__":
    main()
