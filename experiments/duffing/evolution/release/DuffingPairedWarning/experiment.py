"""Run an isolated, paired Duffing warning experiment with the frozen tanh reservoirs."""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.optimize import minimize, root
from scipy.special import expit


OMEGA = 1.2
DT = 2 * np.pi / OMEGA / 16
TICKS = 161
HISTORY = 16
FIRST, STOP = 16, 144
LEAD_MIN, LEAD_MAX = 4, 16
CORE, BUDGET = 0.4, 5.0
EPSILON = 0.001
MONITOR = np.arange(FIRST, STOP)
RIDGES = (1e-6, 1e-4, 1e-2)
PAIR_WEIGHTS = (0.01, 0.1, 1.0)
SPLITS = {"train": (160, 612201), "select": (112, 612202),
          "calibrate": (112, 612203), "test": (240, 612204)}
HISTORY_OFFSETS = np.arange(1 - HISTORY, 1)
FORECAST_OFFSETS = np.arange(1, 17)


def field(state, phase):
    x, v = state.T
    return np.column_stack((v, x - x**3 - 0.2 * v + 0.30 * np.cos(phase)))


def advance(state, phase, substeps=24):
    step = DT / substeps
    phase_step = OMEGA * step
    for i in range(substeps):
        angle = phase + i * phase_step
        a = field(state, angle)
        b = field(state + 0.5 * step * a, angle + 0.5 * phase_step)
        c = field(state + 0.5 * step * b, angle + 0.5 * phase_step)
        d = field(state + step * c, angle + phase_step)
        state = state + step / 6 * (a + 2 * b + 2 * c + d)
    return state


def integrate(initial, phase, ticks, substeps=24):
    states = np.empty((len(initial), ticks, 2))
    states[:, 0] = initial
    for tick in range(1, ticks):
        states[:, tick] = advance(states[:, tick - 1], phase + (tick - 1) * OMEGA * DT, substeps)
    return states


def dataset(count, seed):
    rng = np.random.default_rng(seed)
    initial = rng.uniform([-1.5, -1, 0], [1.5, 1, 2 * np.pi], size=(count, 3))
    return {"initial": initial, "state": integrate(initial[:, :2], initial[:, 2], TICKS),
            "noise": rng.standard_normal((count, TICKS)), "seed": seed}


def well_history(position):
    core = np.where(position >= CORE, 1, np.where(position <= -CORE, -1, 0))
    for t in range(1, core.shape[1]):
        core[:, t] = np.where(core[:, t] == 0, core[:, t - 1], core[:, t])
    return core


def make_windows(data, condition, center, spread):
    clean = data["state"][:, :, 0]
    noise = 0.10 if condition == "outage" else float(condition)
    observed = clean + noise * spread * data["noise"]
    if condition == "outage":
        start = np.random.default_rng(data["seed"] + 100).integers(48, 112, len(clean))
        observed[np.arange(len(clean))[:, None], start[:, None] + np.arange(4)] = np.nan
    history = observed[:, MONITOR[:, None] + HISTORY_OFFSETS]
    phase = data["initial"][:, 2, None] + MONITOR * OMEGA * DT
    well = well_history(observed)[:, MONITOR]
    future = clean[:, MONITOR[:, None] + FORECAST_OFFSETS]
    clean_well = well_history(clean)
    switch = np.where((clean_well[:, 1:] != clean_well[:, :-1]) & (clean_well[:, :-1] != 0),
                      clean_well[:, 1:], 0)
    switch = np.pad(switch, ((0, 0), (1, 0)))
    direction = -well
    label = ((switch[:, MONITOR[:, None] + FORECAST_OFFSETS] == direction[:, :, None])
             & (direction[:, :, None] != 0)).any(axis=2)
    return {"history": np.nan_to_num((history - center) / spread), "phase": phase, "well": well,
            "future": future, "switch": switch, "label": label,
            "available": np.isfinite(history).all(axis=2) & (well != 0)}


def make_twins(data, center, spread, eps=EPSILON):
    starts = np.tile([0, 16, 32, 48, 64, 80, 96, 112], len(data["initial"]))
    parent = np.repeat(np.arange(len(data["initial"])), 8)
    initial = data["state"][parent, starts]
    phase = data["initial"][parent, 2] + starts * OMEGA * DT
    direction = np.eye(2)[(parent + starts // 16) % 2]
    plus = integrate(initial + eps * direction, phase, 32)[:, :, 0]
    minus = integrate(initial - eps * direction, phase, 32)[:, :, 0]
    return (plus - center) / spread, (minus - center) / spread, phase + 15 * OMEGA * DT


def readout_features(model, history, phase):
    positions = history.reshape(-1, HISTORY)
    end_phase = phase.ravel()
    state = np.zeros((len(positions), model["W"].shape[0]))
    leak = model["leak"]
    for tick in range(HISTORY):
        angle = end_phase + HISTORY_OFFSETS[tick] * OMEGA * DT
        u = np.column_stack((np.ones(len(positions)), positions[:, tick], np.cos(angle), np.sin(angle)))
        state = (1 - leak) * state + leak * np.tanh(state @ model["W"].T + u @ model["U"].T)
    return np.column_stack((u, state))


def rollout(model, initial, w):
    u, state = initial[:, :4].copy(), initial[:, 4:].copy()
    phase = np.arctan2(u[:, 3], u[:, 2])
    leak = model["leak"]
    forecasts = np.empty((len(initial), 16))
    for k in range(16):
        position = u @ w[:4] + state @ w[4:]
        forecasts[:, k] = position
        if k < 15:
            angle = phase + (k + 1) * OMEGA * DT
            u[:, 1] = position
            u[:, 2], u[:, 3] = np.cos(angle), np.sin(angle)
            state = (1 - leak) * state + leak * np.tanh(state @ model["W"].T + u @ model["U"].T)
    return forecasts


def load_models(path):
    bundle = json.loads(path.read_text(encoding="utf-8"))
    fixture = bundle["fixture"]
    history = (np.array([row["history"] for row in fixture]) - bundle["center"]) / bundle["spread"]
    phase = np.array([row["phase"] for row in fixture])
    maximum_error = 0.0
    for model in bundle["models"]:
        for name in ("W", "U", "readout"):
            model[name] = np.array(model[name])
        forecast = rollout(model, readout_features(model, history, phase), model["readout"])
        error = np.max(np.abs(forecast * bundle["spread"] + bundle["center"] - model["fixture_forecasts"]))
        maximum_error = max(maximum_error, error)
    if maximum_error > 1e-9:
        raise ValueError(f"Julia rollout replay failed: {maximum_error}")
    return bundle, maximum_error


def fit_grid(models, train, select, twins, center, spread):
    plus, minus, phi = twins
    y = (train["future"][:, :, 0].ravel() - center) / spread
    selected_y = (select["future"][:, :, 0].ravel() - center) / spread
    pair_y = (plus[:, 16] - minus[:, 16]) / (2 * EPSILON)
    keys = [("A", 0.0), ("B", 0.0)] + [("C", weight) for weight in PAIR_WEIGHTS]
    predictions = {key: [] for key in keys}
    weights = {key: [] for key in keys}
    fixture_error = 0.0
    for model in models:
        train_features = readout_features(model, train["history"], train["phase"])
        selection_features = readout_features(model, select["history"], select["phase"])
        plus_features = readout_features(model, plus[:, :16], phi)
        minus_features = readout_features(model, minus[:, :16], phi)
        paired = (plus_features - minus_features) / (2 * EPSILON)
        pair_gram = paired.T @ paired / len(paired)
        pair_target = paired.T @ pair_y / len(paired)
        augmented = np.vstack((train_features, plus_features, minus_features))
        targets = np.r_[y, plus[:, 16], minus[:, 16]]
        nominal_gram = train_features.T @ train_features / len(y)
        nominal_target = train_features.T @ y / len(y)
        added_gram = augmented.T @ augmented / len(targets)
        added_target = augmented.T @ targets / len(targets)
        identity = np.eye(nominal_gram.shape[0])
        for key in keys:
            arm, strength = key
            gram, target = (nominal_gram, nominal_target) if arm == "A" else (added_gram, added_target)
            choices = []
            ridge_values = (weights["B", 0.0][-1][0],) if arm == "C" else RIDGES
            for rho in ridge_values:
                w = np.linalg.solve(gram + strength * pair_gram + rho * identity, target + strength * pair_target)
                loss = np.mean((selection_features @ w - selected_y)**2)
                choices.append((loss, rho, w))
            _, rho, w = min(choices, key=lambda choice: choice[0])
            weights[key].append((rho, w))
            predictions[key].append(rollout(model, selection_features, w))
            if arm == "B":
                ordinary = np.linalg.solve(augmented.T @ augmented + len(targets) * rho * identity,
                                           augmented.T @ targets)
                fixture_error = max(fixture_error, np.max(np.abs(w - ordinary)))
        print(f"fit seed {model['seed']}", flush=True)
    if fixture_error > 1e-8:
        raise ValueError(f"Zero pair-weight check failed: {fixture_error}")
    return weights, predictions, fixture_error


def positions_score(predictions, windows, center, spread):
    forecast = np.mean(predictions, axis=0).reshape(*windows["phase"].shape, 16) * spread + center
    score = np.max(-windows["well"][:, :, None] * forecast - CORE, axis=2)
    return np.where(windows["available"], score, -np.inf), forecast


def score_alerts(scores, window, threshold):
    active = np.isfinite(scores) & (scores >= threshold)
    starts = active & ~np.pad(active[:, :-1], ((0, 0), (1, 0)))
    event_times = np.arange(TICKS)
    full = (event_times - LEAD_MAX >= FIRST) & (event_times - LEAD_MIN < STOP)
    statistics = np.zeros((len(scores), 6), dtype=int)
    leads = []
    for k, selected in enumerate(starts):
        events = np.flatnonzero(window["switch"][k])
        used = set()
        statistics[k, 1] = full[events].sum()
        for time in MONITOR[selected]:
            direction = -window["well"][k, time - FIRST]
            matches = [event for event in events if LEAD_MIN <= event - time <= LEAD_MAX
                       and event not in used and window["switch"][k, event] == direction]
            if matches:
                event = matches[0]
                used.add(event)
                if full[event]:
                    statistics[k, 0] += 1
                    leads.append(event - time)
            else:
                statistics[k, 2] += 1
            statistics[k, 3] += 1
        statistics[k, 4] = scores.shape[1]
        statistics[k, 5] = window["available"][k].sum()
    return statistics, leads


def rates(statistics):
    hits, total, uncredited, alerts, ticks, available = statistics.sum(axis=0)
    return {"hits": int(hits), "events": int(total), "alerts": int(alerts), "uncredited": int(uncredited),
            "exposure_periods": ticks / 16, "recall": hits / max(1, total),
            "uncredited_per_100_periods": 1600 * uncredited / ticks, "availability": available / ticks}


def choose_threshold(scores, window):
    finite = scores[np.isfinite(scores)]
    quantiles = np.quantile(finite, np.linspace(0, 1, 91))
    tail_size = max(1, int(np.ceil(len(finite) * 0.02)))
    upper_tail = np.sort(finite)[-tail_size:]
    thresholds = np.r_[np.unique(np.r_[quantiles, upper_tail]), np.inf]
    best = None
    for threshold in thresholds:
        statistics, _ = score_alerts(scores, window, threshold)
        summary = rates(statistics)
        if summary["uncredited_per_100_periods"] <= BUDGET:
            key = (summary["recall"], -summary["uncredited_per_100_periods"], threshold)
            if best is None or key > best[0]:
                best = (key, float(threshold), summary)
    return best[1], best[2]


def logistic_design(window):
    history = window["history"].reshape(-1, HISTORY)
    phase, well = window["phase"].ravel(), window["well"].ravel()
    return np.column_stack((np.ones(len(history)), history * well[:, None], np.cos(phase),
                            np.sin(phase), well, well * np.cos(phase), well * np.sin(phase)))


def fit_logistic(features, labels, penalty, bounds=None):
    def objective(w):
        logits = features @ w
        weights = w.copy()
        weights[0] = 0
        loss = np.mean(np.logaddexp(0, logits) - labels * logits) + penalty * (weights @ weights) / 2
        grad = features.T @ (expit(logits) - labels) / len(labels) + penalty * weights
        return loss, grad

    fit = minimize(objective, np.zeros(features.shape[1]), jac=True, method="L-BFGS-B", bounds=bounds)
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def logistic_scores(window, weights):
    risk = (logistic_design(window) @ weights).reshape(window["well"].shape)
    return np.where(window["available"], risk, -np.inf)


def physics_scores(window, center, spread, noise, prior_mean, prior_cov):
    """Windowed extended Kalman filter and weighted Gaussian initial-state ensemble."""
    valid = window["available"].ravel()
    obs = window["history"].reshape(-1, HISTORY)[valid] * spread + center
    end_phase = window["phase"].ravel()[valid]
    well = window["well"].ravel()[valid]
    mean = np.broadcast_to(prior_mean, (len(obs), 2)).copy()
    cov = np.broadcast_to(prior_cov, (len(obs), 2, 2)).copy()
    variance = max((noise * spread)**2, 1e-8)
    h = 1e-5
    for tick in range(HISTORY):
        gain = cov[:, :, 0] / (cov[:, 0, 0, None] + variance)
        mean += (obs[:, tick, None] - mean[:, :1]) * gain
        kh = np.broadcast_to(np.eye(2), cov.shape).copy()
        kh[:, :, 0] -= gain
        cov = kh @ cov @ kh.transpose(0, 2, 1) + variance * gain[:, :, None] * gain[:, None, :]
        if tick < HISTORY - 1:
            phase = end_phase + HISTORY_OFFSETS[tick] * OMEGA * DT
            propagated = advance(mean, phase, 4)
            jx = (advance(mean + [h, 0], phase, 4) - advance(mean - [h, 0], phase, 4)) / (2 * h)
            jv = (advance(mean + [0, h], phase, 4) - advance(mean - [0, h], phase, 4)) / (2 * h)
            jac = np.stack((jx, jv), axis=2)
            cov = jac @ cov @ jac.transpose(0, 2, 1)
            mean = propagated
    nodes = np.array([[x, v] for x in [-np.sqrt(3), 0, np.sqrt(3)] for v in [-np.sqrt(3), 0, np.sqrt(3)]])
    node_weights = np.outer([1/6, 2/3, 1/6], [1/6, 2/3, 1/6]).ravel()
    chol = np.linalg.cholesky(cov + 1e-10 * np.eye(2))
    ensemble = (mean[:, None, :] + nodes @ chol.transpose(0, 2, 1)).reshape(-1, 2)
    phase = np.repeat(end_phase, len(nodes))
    direction = -np.repeat(well, len(nodes))
    penetration = np.full(len(ensemble), -np.inf)
    for tick in range(16):
        ensemble = advance(ensemble, phase + tick * OMEGA * DT, 4)
        penetration = np.maximum(penetration, direction * ensemble[:, 0] - CORE)
    # The smooth core-entry score gives an ordering within a nine-node quadrature bin.
    score = expit(penetration.reshape(-1, len(nodes)) / 0.05) @ node_weights
    result = np.full(valid.shape, -np.inf)
    result[valid] = score
    return result.reshape(window["well"].shape)


def calibration(scores, window):
    valid = np.isfinite(scores)
    linear = np.column_stack((np.ones(valid.sum()), scores[valid]))
    return fit_logistic(linear, window["label"][valid], 1e-5, [(None, None), (0, None)])


def evaluate(scores, window, threshold, calibrator):
    statistics, leads = score_alerts(scores, window, threshold)
    summary = rates(statistics)
    valid = np.isfinite(scores)
    probability = expit(calibrator[0] + calibrator[1] * scores[valid])
    summary["brier_available"] = float(np.mean((probability - window["label"][valid])**2))
    summary["lead_quartiles"] = np.quantile(leads, [0.25, 0.5, 0.75]).tolist() if leads else None
    return summary, statistics


def interval(candidate, control):
    rng = np.random.default_rng(612205)
    ids = rng.integers(0, len(control), size=(4000, len(control)))
    a, b = candidate[ids].sum(axis=1), control[ids].sum(axis=1)
    difference = a[:, 0] / np.maximum(a[:, 1], 1) - b[:, 0] / np.maximum(b[:, 1], 1)
    fa = 1600 * a[:, 2] / a[:, 4]
    return {"recall_difference": float(rates(candidate)["recall"] - rates(control)["recall"]),
            "recall_difference_ci": np.quantile(difference, [0.025, 0.975]).tolist(),
            "candidate_alert_rate_ci": np.quantile(fa, [0.025, 0.975]).tolist()}


def paired_fidelity(models, weights, twins):
    plus, minus, phi = twins
    result = {}
    for name, readouts in weights.items():
        predicted = []
        for model, (_, w) in zip(models, readouts):
            a = rollout(model, readout_features(model, plus[:, :16], phi), w)
            b = rollout(model, readout_features(model, minus[:, :16], phi), w)
            predicted.append((a - b) / (2 * EPSILON))
        target = (plus[:, 16:] - minus[:, 16:]) / (2 * EPSILON)
        error = np.mean(predicted, axis=0) - target
        result[name] = np.sqrt(np.mean(error[:, [0, 3, 15]]**2, axis=0)).tolist()
    return result


def chetaev_diagnostic(test):
    period = 16 * DT

    def orbit(state, duration, dense=False):
        return solve_ivp(lambda t, z: field(z[None], np.array([OMEGA * t]))[0],
                         [0, duration], state, method="DOP853", rtol=2e-12, atol=2e-14, dense_output=dense)

    fitted = root(lambda q: orbit(q, period / 2).y[:, -1] + q, [0., 0.])
    solved = orbit(fitted.x, period, True)
    if not fitted.success or np.max(np.abs(solved.y[:, -1] - fitted.x)) > 1e-9:
        raise RuntimeError("Barrier orbit did not close")
    x = test["state"][:, :, 0]
    well = well_history(x)
    time = ((test["initial"][:, 2, None] + np.arange(TICKS) * OMEGA * DT) % (2 * np.pi)) / OMEGA
    delta = test["state"] - solved.sol(time.ravel()).T.reshape(test["state"].shape)
    xi, eta = delta[:, :, 0], delta[:, :, 1]
    value = xi * eta + 0.1 * xi**2
    local = (np.abs(xi[:, MONITOR]) <= 0.1) & (np.abs(xi[:, MONITOR + 1]) <= 0.1)
    local &= (value[:, MONITOR] > 0) & (well[:, MONITOR] != 0)
    future = x[:, MONITOR[:, None] + FORECAST_OFFSETS]
    switches = (future * well[:, MONITOR, None] <= -CORE).any(axis=2)
    change = value[:, MONITOR + 1] - value[:, MONITOR]
    outcomes = {}
    for label, matching in [("switch_within_period", switches), ("no_switch_within_period", ~switches)]:
        values = change[local & matching]
        outcomes[label] = {"windows": len(values), "positive_change": int((values > 0).sum()),
                           "median_change": float(np.median(values)) if len(values) else None}
    return {"orbit_max_abs_x": float(np.max(np.abs(solved.sol(np.linspace(0, period, 4097))[0]))),
            "initial": fitted.x.tolist(), "outcomes": outcomes, "filter": "sampled step endpoints only"}


def verify_integration(data):
    errors = []
    time = np.arange(TICKS) * DT
    for row, trajectory in zip(data["initial"][:8], data["state"][:8]):
        def rhs(t, z):
            return field(z[None], np.array([row[2] + OMEGA * t]))[0]
        check = solve_ivp(rhs, [0, time[-1]], row[:2], t_eval=time, method="DOP853", rtol=2e-12, atol=2e-14)
        errors.append(float(np.max(np.abs(check.y.T - trajectory))))
        if not np.array_equal(well_history(check.y[:1]), well_history(trajectory[:, 0][None])):
            raise ValueError("Independent integration changed a core label")
    if max(errors) > 0.01:
        raise ValueError(f"Independent integration error {max(errors)}")
    return max(errors)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_alert_scoring():
    window = {"switch": np.zeros((1, TICKS), dtype=int), "well": -np.ones((1, len(MONITOR)), dtype=int),
              "available": np.ones((1, len(MONITOR)), dtype=bool)}
    window["switch"][0, [40, 64]] = 1
    scores = np.zeros((1, len(MONITOR)))
    scores[0, np.array([24, 25, 35, 61]) - FIRST] = 1
    counts, leads = score_alerts(scores, window, 0.5)
    if counts[0, :4].tolist() != [1, 2, 2, 3] or leads != [16]:
        raise ValueError("Alert fixture failed: boundary, duplicate, late or re-arm handling")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reservoirs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--test-seed", type=int, default=612206)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory")
    verify_alert_scoring()
    bundle, replay_error = load_models(args.reservoirs)
    definitions = dict(SPLITS)
    definitions["test"] = (SPLITS["test"][0], args.test_seed)
    if args.smoke:
        definitions = {name: (min(count, 18), seed) for name, (count, seed) in definitions.items()}
    if len({seed for _, seed in definitions.values()}) != len(definitions):
        parser.error("The test seed must differ from the training and validation seeds")
    data = {name: dataset(*setting) for name, setting in definitions.items() if name != "test"}
    prior = data["train"]["state"][:, :113].reshape(-1, 2)
    prior_mean, prior_cov = prior.mean(axis=0), np.cov(prior.T)
    center = data["train"]["state"][:, :, 0].mean()
    spread = data["train"]["state"][:, :, 0].std(ddof=1)
    train, select, cal = [make_windows(data[name], 0.10, center, spread)
                          for name in ("train", "select", "calibrate")]
    models = bundle["models"]
    twins = make_twins(data["train"], center, spread)
    sample = {"initial": data["train"]["initial"][:16], "state": data["train"]["state"][:16]}
    half = make_twins(sample, center, spread, EPSILON / 2)
    delta = (twins[0][:128, [16, 19, 31]] - twins[1][:128, [16, 19, 31]]) / (2 * EPSILON)
    half_delta = (half[0][:, [16, 19, 31]] - half[1][:, [16, 19, 31]]) / EPSILON
    convergence = np.linalg.norm(delta - half_delta, axis=1) / np.maximum(1, np.linalg.norm(half_delta, axis=1))
    weights, candidates, zero_error = fit_grid(models, train, select, twins, center, spread)
    selection = {}
    for key, forecasts in candidates.items():
        scores, _ = positions_score(forecasts, select, center, spread)
        _, selection[key] = choose_threshold(scores, select)
    best = max((key for key in selection if key[0] == "C"), key=lambda key: (
        selection[key]["recall"], -selection[key]["uncredited_per_100_periods"], -key[1]))
    chosen = {"A": weights["A", 0.0], "B": weights["B", 0.0], "C": weights[best]}
    valid = train["available"].ravel()
    direct = fit_logistic(logistic_design(train)[valid], train["label"].ravel()[valid], 0.01)

    def all_scores(windows, noise):
        by_arm = {name: [] for name in chosen}
        for index, model in enumerate(models):
            features = readout_features(model, windows["history"], windows["phase"])
            for name in chosen:
                by_arm[name].append(rollout(model, features, chosen[name][index][1]))
        neural = {name: positions_score(output, windows, center, spread) for name, output in by_arm.items()}
        scores = {name: value[0] for name, value in neural.items()}
        scores["Logistic"] = logistic_scores(windows, direct)
        scores["Physics"] = physics_scores(windows, center, spread, noise, prior_mean, prior_cov)
        return scores, {name: value[1] for name, value in neural.items()}

    print("calibrating fixed fits", flush=True)
    scores, _ = all_scores(cal, 0.10)
    threshold = {name: choose_threshold(risk, cal) for name, risk in scores.items()}
    calibrators = {name: calibration(risk, cal) for name, risk in scores.items()}
    args.out.mkdir(parents=True)
    lock = {"definitions": definitions, "numpy": np.__version__, "scipy": scipy.__version__,
            "primary_noise": 0.10, "center": float(center), "spread": float(spread),
            "model_sha256": bundle["model_sha256"], "benchmark_lock_sha256": bundle["lock_sha256"],
            "code_sha256": file_hash(Path(__file__)), "reservoir_export_sha256": file_hash(args.reservoirs),
            "warning_window": [4, 16], "alert_budget": BUDGET, "pair_magnitude": EPSILON,
            "threshold_grid": "91 quantiles plus every distinct score in the upper 2 percent and no alert",
            "selected_pair_weight": best[1], "rho": {name: [w[0] for w in rows] for name, rows in chosen.items()},
            "thresholds": {name: [v[0] if np.isfinite(v[0]) else "+inf", v[1]] for name, v in threshold.items()},
            "calibrators": {name: v.tolist() for name, v in calibrators.items()},
            "selection": {f"{name}:{value}": record for (name, value), record in selection.items()}}
    (args.out / "lock.json").write_text(json.dumps(lock, indent=2, allow_nan=False), encoding="utf-8")
    np.savez_compressed(args.out / "readouts.npz", direct=direct,
                        **{name: np.stack([w for _, w in rows]) for name, rows in chosen.items()})

    print("generating held-out trajectories", flush=True)
    test = dataset(*definitions["test"])
    integration_error = verify_integration(test)
    primary_log = {}
    results = {}
    conditions = [0.10] if args.smoke else [0.10, 0.0, 0.05, 0.20, "outage"]
    for condition in conditions:
        print(f"scoring test {condition}", flush=True)
        windows = make_windows(test, condition, center, spread)
        risks, forecasts = all_scores(windows, 0.10 if condition == "outage" else condition)
        summaries, statistics = {}, {}
        for name, risk in risks.items():
            summaries[name], statistics[name] = evaluate(risk, windows, threshold[name][0], calibrators[name])
            if name in forecasts:
                valid = windows["available"]
                summaries[name]["rmse_available"] = float(np.sqrt(np.mean(
                    (forecasts[name][valid] - windows["future"][valid])**2)))
        results[str(condition)] = {"arms": summaries, "C_vs_B": interval(statistics["C"], statistics["B"])}
        if condition == 0.10:
            primary_log = {"initial": test["initial"], "true_position": test["state"][:, :, 0],
                           "true_switch": windows["switch"], "available": windows["available"],
                           "causal_well": windows["well"], "monitor_ticks": MONITOR,
                           **{f"score_{name}": risk for name, risk in risks.items()},
                           **{f"counts_{name}": values for name, values in statistics.items()}}
    final = {"smoke": args.smoke, "primary_condition": "0.1", "conditions": results,
             "checks": {"julia_max_replay_error": replay_error, "zero_weight_max_coefficient_error": zero_error,
                        "reference_max_state_error": integration_error,
                        "twin_scaled_convergence_median": float(np.median(convergence)),
                        "twin_scaled_convergence_max": float(np.max(convergence)),
                        "alert_scorer_fixture": "passed"},
             "paired_test_rmse_ticks_1_4_16": paired_fidelity(models, chosen, make_twins(test, center, spread)),
             "chetaev": chetaev_diagnostic(test)}
    np.savez_compressed(args.out / "primary_log.npz", **primary_log)
    (args.out / "results.json").write_text(json.dumps(final, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(final["conditions"]["0.1"], indent=2), flush=True)


if __name__ == "__main__":
    main()
