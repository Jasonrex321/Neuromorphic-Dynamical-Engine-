"""Paired state-refinement pilot. Supply the Duffing exploration source directory on PYTHONPATH."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

import experiment as base
import transition_features as dynamics
import transition_holdout as reference
import transition_study as study
from upgrade_study import features as scoring

IDENTITY = np.eye(2)
PARAMETER_COUNT = 2


def backward_window(mean, phase, config):
    """Return past positions and their derivatives with respect to the terminal state."""
    gamma, drive, omega = config
    flipped = np.diag([1., -1.])
    packed = np.concatenate(
        ((mean @ flipped)[:, :, None], np.broadcast_to(flipped, (len(mean), 2, 2))), axis=2
    )
    positions = [packed[:, 0].copy()]
    for tick in range(15):
        packed = dynamics.advance(
            packed, -phase + tick * dynamics.ANGLE_STEP, (-gamma, drive, omega), 4,
            derivatives=True,
        )
        positions.append(packed[:, 0].copy())
    return np.stack(positions[::-1], axis=1), packed


def correction(mean, phase, config, readings, noise_std, prior):
    """Compute one ridge-damped Gauss–Newton direction for the trailing data and start prior."""
    positions, start = backward_window(mean, phase, config)
    prior_mean, prior_covariance = prior
    whiten = np.linalg.solve(np.linalg.cholesky(prior_covariance), np.eye(2)) * noise_std
    whiten = whiten @ np.diag([1., -1.])
    residual = np.column_stack((positions[:, :, 0] - readings,
                               (start[:, :, 0] - prior_mean * [1., -1.]) @ whiten.T))
    jacobian = np.concatenate((positions[:, :, 1:], whiten @ start[:, :, 1:]), axis=1)
    jt = jacobian.transpose(0, 2, 1)
    delta = np.linalg.solve(jt @ jacobian + 0.25 * IDENTITY, -(jt @ residual[..., None]))[..., 0]
    return delta * np.minimum(1., 0.25 / np.maximum(np.linalg.norm(delta, axis=1), 1e-12))[:, None]


def rollout(mean, phase, config, tangent=None):
    derivative_mode = tangent is not None
    state = np.stack((mean, tangent), axis=2) if derivative_mode else mean
    path = []
    for tick in range(16):
        state = dynamics.advance(state, phase + tick * dynamics.ANGLE_STEP, config, 4,
                                 derivatives=derivative_mode)
        path.append(state[:, 0].copy())
    return np.stack(path, axis=1)


class RefinedForecast(torch.autograd.Function):
    """Run the project RK4 and backpropagate its exact discrete tangent to the correction gain."""

    @staticmethod
    def forward(ctx, gain, mean, delta, phase, config, factor):
        state = mean + gain.detach().numpy() * delta
        path = rollout(state, phase, config, delta)
        ctx.save_for_backward(torch.from_numpy((path[:, :, 1] * factor).astype(np.float32)))
        return torch.from_numpy((path[:, :, 0] * factor).astype(np.float32))

    @staticmethod
    def backward(ctx, upstream):
        tangent, = ctx.saved_tensors
        return (upstream * tangent).sum(dim=1, keepdim=True), None, None, None, None, None


def checks():
    config = (0.21, 0.3, 1.2)
    mean = np.array([[1., 0.1], [-0.7, 0.2]])
    delta = np.array([[0.04, -0.02], [0.03, 0.05]])
    phase = np.array([0.2, 1.7])
    eps = 1e-6
    past, _ = backward_window(mean, phase, config)
    for j in range(PARAMETER_COUNT):
        plus = backward_window(mean + eps * IDENTITY[j], phase, config)[0][:, :, 0]
        minus = backward_window(mean - eps * IDENTITY[j], phase, config)[0][:, :, 0]
        np.testing.assert_allclose(past[:, :, j + 1], (plus-minus)/(2*eps), atol=1e-7)
    gain = torch.tensor([[0.4], [0.6]], requires_grad=True)
    factor = np.array([[1.1], [-1.1]])
    prediction = RefinedForecast.apply(gain, mean, delta, phase, config, factor)
    prediction.sum().backward()
    state = mean + gain.detach().numpy() * delta
    numeric = ((rollout(state + eps*delta, phase, config) -
                rollout(state - eps*delta, phase, config)) * factor).sum(axis=1) / (2*eps)
    np.testing.assert_allclose(gain.grad.numpy().ravel(), numeric, atol=2e-6)
    zeros = correction(mean, phase, config, past[:, :, 0], 0., (mean[0], IDENTITY))
    np.testing.assert_allclose(zeros, 0., atol=1e-13)


def design(source):
    rows = study.make_design(False)
    fresh = json.loads((source / "runs/spf_chebyshev_fresh_v1/protocol.json").read_text())["test_settings"]
    rows["test"] = fresh
    sizes = {"train": 16, "select": 20, "calibrate": 32, "test": 40}
    for split, batch in rows.items():
        for index, row in enumerate(batch):
            row["count"] = sizes[split]
            row["seed"] = 651000 + list(sizes).index(split) * 100 + index
    assert len({tuple(r["config"]) for batch in rows.values() for r in batch}) == sum(map(len, rows.values()))
    return rows


def truth_data(row):
    initial, noise = scoring.initials(dict(row, n=row["count"]))
    state = reference.integrate(initial, row["config"], *reference.TOLERANCES[-1])
    return initial, state, noise


def prepare(row, raw, center, scale, prior, hidden=False):
    initial, state, noise = raw
    config = np.array(row["config"])
    if hidden:
        config[0] = study.NOMINAL[0]
    observed = state[:, :, 0] + study.NOISE * scale * noise
    history, well, valid, phase = study.observations(observed, initial[:, 2], center, scale)
    normalized = (config - study.NOMINAL) / study.SPREAD
    history = np.concatenate((history, np.broadcast_to(normalized, (*history.shape[:-1], 3))), axis=-1)[valid]
    clean_well = base.well_history(state[:, :, 0])
    changes = (clean_well[:, 1:] != clean_well[:, :-1]) & (clean_well[:, :-1] != 0)
    switch = np.pad(np.where(changes, clean_well[:, 1:], 0), ((0, 0), (1, 0)))
    record = {"well": well, "available": valid, "switch": switch}
    record["leads"], record["labels"] = study.study.timing.timing_labels(record)
    readings, angle, side = observed[:, study.study.ANGLES][valid], phase[valid], well[valid]
    sd = study.NOISE * scale
    started = perf_counter()
    mean, covariance = dynamics.posterior(readings, angle, config, sd, prior)
    observer_time = perf_counter() - started
    started = perf_counter()
    delta = correction(mean, angle, config, readings, sd, prior)
    correction_time = perf_counter() - started
    assert np.isfinite(delta).all()
    factor = -side[:, None] / scale
    features = {}
    for name, updated in (("base", mean), ("fixed", mean+delta)):
        central = rollout(updated, angle, config)
        cheb = scoring.collapse(scoring.first_entries(
            updated, covariance, angle, side, config, dynamics.PARTICLES, central))
        features[name] = (central, cheb.astype(np.float32))
    true_state = state[:, base.MONITOR][valid]
    return dict(record=record, history=history.astype(np.float32), features=features, mean=mean,
                delta=delta, angle=angle, config=config, factor=factor, state=true_state,
                side=side, observer_time=observer_time, correction_time=correction_time)


def record_for(groups):
    return {key: np.concatenate([g["record"][key] for g in groups]) for key in groups[0]["record"]}


def readout_records(groups):
    return dict(record_for(groups), history=np.concatenate([g["history"] for g in groups]),
                central=np.concatenate([(g["features"]["base"][0]*g["factor"]).astype(np.float32)
                                        for g in groups]),
                forecasts={"cheb_stt": np.concatenate([g["features"]["base"][1] for g in groups])})


def cache_hidden(groups, model):
    with torch.inference_mode():
        for g in groups:
            parts = torch.from_numpy(g["history"]).split(1024)
            g["hidden"] = torch.cat([model.recurrent(p)[0][:, -1] for p in parts]).numpy()


def forecast_with_gate(g, ix, gate, differentiable):
    hidden = torch.from_numpy(g["hidden"][ix])
    gain = gate(hidden).sigmoid()
    arrays = g["mean"][ix], g["delta"][ix], g["angle"][ix], g["config"], g["factor"][ix]
    if differentiable:
        central = RefinedForecast.apply(gain, *arrays)
    else:
        mean, delta, angle, config, factor = arrays
        central = torch.from_numpy((rollout(mean + gain.numpy()*delta, angle, config)*factor).astype(np.float32))
    return hidden, central, gain


def gate_logits(hidden, central, model):
    return model.head(torch.cat((hidden, central, torch.zeros_like(central[:, :3])), dim=1))


def train_gate(groups, select, model):
    gate = nn.Linear(study.study.HIDDEN, 1)
    with torch.no_grad():
        gate.weight.zero_()
        gate.bias.zero_()
    optimizer = torch.optim.Adam(gate.parameters(), lr=0.01)
    rng = np.random.default_rng(651901)
    best = np.inf
    history = []
    for _ in range(5):
        for idx in rng.permutation(len(groups)):
            g = groups[idx]
            y = g["record"]["labels"][g["record"]["available"]]
            for ix in np.array_split(rng.permutation(len(y)), int(np.ceil(len(y)/512))):
                optimizer.zero_grad()
                hidden, central, _ = forecast_with_gate(g, ix, gate, True)
                loss = nn.functional.cross_entropy(gate_logits(hidden, central, model),
                                                   torch.from_numpy(y[ix]))
                loss.backward()
                optimizer.step()
        with torch.inference_mode():
            total_loss, n = 0., 0
            for g in select:
                hidden, central, _ = forecast_with_gate(g, slice(None), gate, False)
                y = g["record"]["labels"][g["record"]["available"]]
                total_loss += float(nn.functional.cross_entropy(
                    gate_logits(hidden, central, model), torch.from_numpy(y), reduction="sum"))
                n += len(y)
        history.append(total_loss/n)
        print("gate selection loss", history[-1], flush=True)
        if history[-1] < best:
            best = history[-1]
            checkpoint = {k: v.detach().clone() for k, v in gate.state_dict().items()}
    gate.load_state_dict(checkpoint)
    return gate.eval(), history


def timing_metrics(g, path, mean):
    starts = g["side"]
    last = scoring.PHYSICS.visit(mean[:, 0], starts)
    predicted = np.zeros(len(last), dtype=np.int8)
    for tick in range(16):
        last, predicted = scoring.PHYSICS.record_entry(path[:, tick], last, predicted,
                                                       -starts, tick+1)
    lead = g["record"]["leads"][g["record"]["available"]]
    paired = (lead > 0) & (predicted > 0)
    return np.abs(predicted[paired] - lead[paired]).astype(float)


def predictions(groups, model, variant, gate):
    all_scores, timing_errors, state_errors, gains = [], [], [], []
    with torch.inference_mode():
        for g in groups:
            if variant == "trained":
                hidden, central, gain = forecast_with_gate(g, slice(None), gate, False)
                logits = gate_logits(hidden, central, model)
                path = central.numpy()/g["factor"]
                gain = gain.numpy()
            else:
                path, cheb = g["features"][variant]
                central = (path*g["factor"]).astype(np.float32)
                extra = np.column_stack((central, cheb if model.uses_cheb else np.zeros_like(cheb)))
                logits = model(torch.from_numpy(g["history"]), torch.from_numpy(extra))
                gain = int(variant == "fixed")
            scores = np.full(g["record"]["available"].shape, np.nan)
            scores[g["record"]["available"]] = logits.softmax(1)[:, 1].numpy()
            all_scores.append(scores)
            updated = g["mean"] + gain*g["delta"]
            timing_errors.append(timing_metrics(g, path, updated))
            state_errors.append(updated - g["state"])
            gains.append(np.broadcast_to(gain, (len(path), 1)))
    error = np.concatenate(state_errors)
    timing = np.concatenate(timing_errors)
    return np.concatenate(all_scores), dict(state_rmse=np.sqrt(np.mean(error**2, axis=0)).tolist(),
        timing_mae_ticks=float(timing.mean()), timing_pairs=len(timing),
        mean_gain=float(np.mean(np.concatenate(gains))))


def interval(changes, grouped_counts):
    rng = np.random.default_rng(651999)
    numerator, denominator = np.zeros(4000), np.zeros(4000)
    for delta, counts in zip(changes, grouped_counts, strict=True):
        sample = rng.integers(0, len(counts), size=(4000, len(counts)))
        numerator += delta[sample].sum(axis=1)
        denominator += counts[sample].sum(axis=1)
    return np.quantile(100.*numerator[denominator > 0]/denominator[denominator > 0],
                       [0.025, 0.975]).tolist()


def evaluate(calibrate, test, models, gate):
    calibration_record, test_record = map(record_for, (calibrate, test))
    results = {}
    cuts = np.cumsum([len(g["record"]["well"]) for g in test])[:-1]
    for arm, model in models.items():
        for variant in (("base", "fixed", "trained") if arm == "SPF" else ("base", "fixed")):
            cal_score, _ = predictions(calibrate, model, variant, gate)
            threshold, cal_info = scoring.calibrate(cal_score, calibration_record)
            scores, info = predictions(test, model, variant, gate)
            counts, leads = scoring.score_alerts(scores, test_record, threshold)
            metrics = scoring.metrics(counts, leads)
            if variant == "base":
                baseline = counts
            else:
                metrics["recall_delta_95ci_pp"] = interval(
                    np.split(counts[:, 0]-baseline[:, 0], cuts), np.split(counts[:, 1], cuts))
                metrics["uncredited_delta_95ci_per_100"] = interval(
                    np.split(counts[:, 2]-baseline[:, 2], cuts), np.split(counts[:, 4]/16, cuts))
            mask = test_record["available"]
            metrics["brier"] = float(np.mean((scores[mask] - (test_record["labels"][mask] == 1))**2))
            results[f"{arm}:{variant}"] = metrics | info | {
                "threshold": threshold if np.isfinite(threshold) else None, "calibration": cal_info,
            }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    checks()
    dynamics.verify()
    scoring.verify()
    rows = design(args.source)
    raw = {split: [truth_data(row) for row in group] for split, group in rows.items()}
    training_states = np.concatenate([r[1] for r in raw["train"]])
    center, scale = training_states[..., 0].mean(), training_states[..., 0].std(ddof=1)
    start = training_states[:, base.MONITOR + base.HISTORY_OFFSETS[0]].reshape(-1, 2)
    prior = start.mean(axis=0), np.cov(start.T)
    initial, state, noise = raw["train"][0]
    study.verify_causality((initial, state, noise, rows["train"][0]["config"]), center, scale, prior)
    known = {}
    for split, group in rows.items():
        known[split] = [prepare(row, data, center, scale, prior)
                        for row, data in zip(group, raw[split], strict=True)]
        print("prepared", split, flush=True)

    training, selection = map(readout_records, (known["train"], known["select"]))
    models, training_log = {}, {}
    for arm, uses_cheb in (("SPF", False), ("Chebyshev", True)):
        state, training_log[arm] = study.train_model(
            training, selection, "cheb_stt_gru" if uses_cheb else "central_gru", 651900, 12)
        model = study.ConditionedGRU()
        model.load_state_dict(state)
        models[arm] = model.eval().requires_grad_(False)
        model.uses_cheb = uses_cheb
    for group in known.values():
        cache_hidden(group, models["SPF"])
    gate, gate_log = train_gate(known["train"], known["select"], models["SPF"])
    known_results = evaluate(known["calibrate"], known["test"], models, gate)
    hidden = {}
    for split in ("calibrate", "test"):
        hidden[split] = [prepare(row, data, center, scale, prior, hidden=True)
                         for row, data in zip(rows[split], raw[split], strict=True)]
        cache_hidden(hidden[split], models["SPF"])
    hidden_results = evaluate(hidden["calibrate"], hidden["test"], models, gate)
    test = known["test"]
    origins = sum(len(g["mean"]) for g in test)
    timings = {k: 1e6*sum(g[k] for g in test)/origins for k in ("observer_time", "correction_time")}
    result = dict(protocol=rows, training_log=training_log, gate_log=gate_log,
                  known_damping=known_results, hidden_constant_damping=hidden_results,
                  test_origins=origins, batch_microseconds_per_origin=timings,
                  known_torch_version=torch.__version__)
    args.results.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("wrote", args.results, flush=True)


if __name__ == "__main__":
    main()
