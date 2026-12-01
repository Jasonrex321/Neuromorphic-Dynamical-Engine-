"""Compare matched feature dictionaries using fresh Mathematica trajectories."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parent
HORIZON = 16
STRIDE = 16
THRESHOLD = 0.4
ACTIVATIONS = ("Sigmoid", "ReLU", "Softplus-QT", "QT-ReLU")
METHODS = ("One-step Koopman", "Rollout-fit Koopman", "Direct")
FREE = np.r_[1, 17:33]
FIXED = np.setdiff1d(np.arange(35), FREE)
LAMBDAS = (1e-6, 1e-4, 1e-2)
ANCHOR_PENALTY = 1e-4


def transmission(energy):
    """Rectangular barrier transmission for dimensionless barrier width 1."""
    output = np.zeros_like(energy)
    below = (energy > 0) & (energy < 1)
    root = np.sqrt(1 - energy[below])
    ratio = np.sinh(root) / root
    output[below] = 4 * energy[below] / (4 * energy[below] + ratio**2)
    above = energy >= 1
    ratio = np.sinc(np.sqrt(energy[above] - 1) / np.pi)
    output[above] = 4 * energy[above] / (4 * energy[above] + ratio**2)
    return output


def activate(kind, values):
    if kind in ("Sigmoid", "QT-Sigmoid"):
        sigmoid = 1 / (1 + np.exp(-np.clip(values, -40, 40)))
        return transmission(sigmoid) if kind == "QT-Sigmoid" else sigmoid
    if kind == "ReLU":
        return np.maximum(values, 0)
    if kind == "Softplus-QT":
        energy = np.logaddexp(0, np.clip(values, -40, 40)) / np.log(2)
        return transmission(energy)
    if kind == "QT-ReLU":
        return transmission(np.maximum(values, 0))
    raise ValueError(kind)


def records(rows, split):
    """Use all train origins and nonoverlapping core-origin validation/test windows."""
    groups, q, next_q, target, initial = [], [], [], [], []
    training = split == "train"
    for family, row in enumerate(rows):
        position = np.array(row["position"], dtype=float)
        phase = 2 * np.pi * np.arange(position.size) / 256 + row["initial"][2]
        origins = np.arange(256, position.size - 256, 16 if training else 256)
        if not training:
            origins = origins[np.abs(position[origins]) >= THRESHOLD]
        assert origins.size, row["id"]
        lags = STRIDE * np.arange(16)

        def snapshots(indices):
            return np.column_stack((position[indices[:, None] - lags],
                                    np.cos(phase[indices]), np.sin(phase[indices])))

        q.append(snapshots(origins))
        next_q.append(snapshots(origins + STRIDE))
        target.append(position[origins[:, None] + STRIDE * np.arange(1, HORIZON + 1)])
        initial.extend(np.sign(position[origins]))
        groups.extend([family] * len(origins))
    return dict(q=np.concatenate(q), next_q=np.concatenate(next_q),
                target=np.concatenate(target), initial=np.array(initial),
                groups=np.array(groups), ids=[row["id"] for row in rows])


def features(kind, draw, data, mean, std):
    """Build the original 35 coordinates and fit hidden scaling on train origins."""
    weights, biases = np.array(draw["weights"]), np.array(draw["biases"])

    def raw(snapshot):
        normalized = snapshot.copy()
        normalized[:, :16] = (normalized[:, :16] - mean) / std
        return normalized, activate(kind, normalized @ weights.T + biases)

    _, hidden_train = raw(data["train"]["q"])
    hidden_mean = hidden_train.mean(axis=0)
    hidden_std = np.maximum(hidden_train.std(axis=0, ddof=1), 1e-8)

    def lift(snapshot):
        normalized, hidden = raw(snapshot)
        return np.column_stack((np.ones(len(snapshot)), normalized[:, :16],
                                (hidden - hidden_mean) / hidden_std, normalized[:, -2:]))

    lifted = {split: lift(rec["q"]) for split, rec in data.items()}
    return lifted, lift(data["train"]["next_q"]), int(np.sum(hidden_train.std(axis=0) < 1e-8))


def fixed_dynamics():
    matrix = np.zeros((35, 35))
    matrix[0, 0] = 1
    for col in range(2, 17):
        matrix[col - 1, col] = 1
    angle = 2 * np.pi * STRIDE / 256
    c, s = np.cos(angle), np.sin(angle)
    matrix[-2:, -2:] = [[c, s], [-s, c]]
    return matrix


def ridge(x, y, penalty):
    gram = x.T @ x / len(x)
    return np.linalg.solve(gram + penalty * np.eye(x.shape[1]), x.T @ y / len(x))


def rollout(x, matrix):
    predicted = np.empty((len(x), HORIZON))
    for step in range(HORIZON):
        x = x @ matrix
        predicted[:, step] = x[:, 1]
    return predicted


def rollout_objective(vector, x, target, fixed, initial):
    """Differentiate the position loss through every use of the same matrix."""
    matrix = fixed.copy()
    matrix[:, FREE] = vector.reshape(35, len(FREE))
    states = [x]
    for _ in range(HORIZON):
        states.append(states[-1] @ matrix)
    error = np.column_stack([state[:, 1] for state in states[1:]]) - target
    displacement = vector - initial
    loss = np.mean(error**2) + ANCHOR_PENALTY * (displacement @ displacement)
    adjoint = np.zeros_like(x)
    gradient = np.zeros((35, len(FREE)))
    residual = 2 * error / error.size
    for step in range(HORIZON - 1, -1, -1):
        adjoint[:, 1] += residual[:, step]
        gradient += states[step].T @ adjoint[:, FREE]
        if step:
            adjoint = adjoint @ matrix.T
    return float(loss), gradient.ravel() + 2 * ANCHOR_PENALTY * displacement


def fit_rollout(objective, initial, iterations):
    """Deterministic limited-memory BFGS with an Armijo decrease check."""
    vector = initial.copy()
    loss, gradient = objective(vector)
    history = []
    yield 0, vector, loss
    for iteration in range(1, iterations + 1):
        if np.linalg.norm(gradient, ord=np.inf) < 1e-8:
            return
        direction = gradient.copy()
        alphas = []
        for step, change, inverse in reversed(history):
            alpha = inverse * (step @ direction)
            alphas.append(alpha)
            direction -= alpha * change
        if history:
            step, change, _ = history[-1]
            direction *= (step @ change) / (change @ change)
        for (step, change, inverse), alpha in zip(history, reversed(alphas)):
            direction += step * (alpha - inverse * (change @ direction))
        direction = -direction
        slope = gradient @ direction
        if slope >= 0:
            direction = -gradient
            slope = -(gradient @ gradient)
            history.clear()
        scale = min(1.0, 1.0 / np.linalg.norm(gradient)) if iteration == 1 else 1.0
        for _ in range(36):
            proposal = vector + scale * direction
            with np.errstate(over="ignore", invalid="ignore"):
                next_loss, next_gradient = objective(proposal)
            if (np.isfinite(next_loss) and np.all(np.isfinite(next_gradient))
                    and next_loss <= loss + 1e-4 * scale * slope):
                break
            scale *= 0.5
        else:
            raise RuntimeError("Rollout optimizer failed its line search")
        step, change = proposal - vector, next_gradient - gradient
        curvature = step @ change
        if curvature > 1e-12 * np.linalg.norm(step) * np.linalg.norm(change):
            history = (history + [(step, change, 1 / curvature)])[-12:]
        vector, loss, gradient = proposal, next_loss, next_gradient
        yield iteration, vector, loss


def event(values, initial):
    return np.any(values * initial[:, None] <= -THRESHOLD, axis=1)


def scores(predicted, rec):
    assert predicted.shape == rec["target"].shape and np.isfinite(predicted).all()
    truth_event = event(rec["target"], rec["initial"])
    predicted_event = event(predicted, rec["initial"])
    group = rec["groups"]
    n = len(rec["ids"])
    counts = np.bincount(group, minlength=n)
    positives = np.bincount(group[truth_event], minlength=n)
    negatives = counts - positives
    mse = np.bincount(group, np.mean((predicted - rec["target"])**2, axis=1)) / counts
    misses = np.bincount(group[truth_event & ~predicted_event], minlength=n)
    alarms = np.bincount(group[~truth_event & predicted_event], minlength=n)
    miss = np.divide(misses, positives, out=np.full(n, np.nan), where=positives > 0)
    alarm = np.divide(alarms, negatives, out=np.full(n, np.nan), where=negatives > 0)
    assert np.any(positives) and np.any(negatives)
    return dict(error=float((np.nanmean(miss) + np.nanmean(alarm)) / 2),
                rmse=float(np.sqrt(mse.mean())), miss=float(np.nanmean(miss)),
                false_alarm=float(np.nanmean(alarm))), np.stack((miss, alarm))


def coverage(rec):
    truth = event(rec["target"], rec["initial"])
    return dict(families=len(rec["ids"]), origins=len(truth), switch_windows=int(truth.sum()),
                stay_windows=int((~truth).sum()),
                switch_families=len(np.unique(rec["groups"][truth])),
                stay_families=len(np.unique(rec["groups"][~truth])),
                left_to_right=int(np.sum(truth & (rec["initial"] == -1))),
                right_to_left=int(np.sum(truth & (rec["initial"] == 1))))


def check_gradient(x, target, fixed, initial):
    rng = np.random.default_rng(823)
    direction = rng.normal(size=initial.size)
    direction /= np.linalg.norm(direction)
    center = initial + 1e-3 * direction
    args = (x[:25], target[:25], fixed, initial)
    _, gradient = rollout_objective(center, *args)
    step = 1e-6
    numeric = (rollout_objective(center + step * direction, *args)[0]
               - rollout_objective(center - step * direction, *args)[0]) / (2 * step)
    return abs(numeric - gradient @ direction) / max(1, abs(numeric))


def paired_interval(first, second, samples):
    """Average paired differences across seeds, bootstrap whole trajectories."""
    difference = (first - second).mean(axis=0)
    draws = np.nanmean(difference[:, samples], axis=-1).mean(axis=0)
    return dict(delta_pp=float(100 * np.nanmean(difference, axis=1).mean()),
                interval95_pp=(100 * np.quantile(draws, [0.025, 0.975])).tolist())


def compare(payload, iterations, started, activations=ACTIVATIONS):
    rows = payload["trajectories"]
    assert len({tuple(row["initial"]) for row in rows}) == len(rows)
    assert len({row["id"] for row in rows}) == len(rows)
    partitions = {split: [row for row in rows if row["split"] == split]
                  for split in ("train", "validation", "test")}
    assert [len(rows) for rows in partitions.values()] == [64, 24, 64]
    checks = [row["referenceCheck"] for row in partitions["test"]]
    assert all(check["wellLabelsAgree"] for check in checks)
    assert max(check["maxPositionDifference"] for check in checks) < 1e-5
    data = {split: records(subset, split) for split, subset in partitions.items()}
    split_coverage = {split: coverage(rec) for split, rec in data.items()}
    assert split_coverage["test"]["switch_families"] >= 20, split_coverage
    assert split_coverage["test"]["stay_families"] >= 20, split_coverage
    print("Coverage", json.dumps(split_coverage), flush=True)

    train_positions = np.array([row["position"] for row in partitions["train"]])
    mean, std = train_positions.mean(), train_positions.std(ddof=1)
    target = (data["train"]["target"] - mean) / std
    fixed = fixed_dynamics()
    results, test_rates, saved = [], {}, {}
    validated = []

    def evaluate(prediction, split):
        return scores(prediction, data[split])[0]

    def rank(metrics):
        return metrics["error"], metrics["rmse"]

    for draw in payload["featureDraws"]:
        for kind in activations:
            start = perf_counter()
            seed = draw["seed"]
            x, next_x, inactive = features(kind, draw, data, mean, std)
            assert x["train"].shape[1] == 35
            assert np.allclose(x["train"] @ fixed[:, FIXED], next_x[:, FIXED], atol=1e-12)
            step_options, direct_options = [], []
            for penalty in LAMBDAS:
                one_step = fixed.copy()
                one_step[:, FREE] = ridge(x["train"], next_x[:, FREE], penalty)
                direct = ridge(x["train"], data["train"]["target"], penalty)
                step_options.append((evaluate(rollout(x["validation"], one_step) * std + mean,
                                              "validation"), penalty, one_step))
                direct_options.append((evaluate(x["validation"] @ direct, "validation"),
                                       penalty, direct))
            step_val, step_penalty, one_step = min(step_options, key=lambda row: rank(row[0]))
            direct_val, direct_penalty, direct = min(direct_options, key=lambda row: rank(row[0]))
            initial = one_step[:, FREE].ravel()
            gradient_error = check_gradient(x["train"], target, fixed, initial)
            assert gradient_error < 1e-6, gradient_error
            objective = lambda w: rollout_objective(w, x["train"], target, fixed, initial)
            rollout_options, loss_curve = [], []
            for iteration, vector, loss in fit_rollout(objective, initial, iterations):
                loss_curve.append(loss)
                if iteration in {10, 25, 50, iterations}:
                    matrix = fixed.copy()
                    matrix[:, FREE] = vector.reshape(35, len(FREE))
                    val = evaluate(rollout(x["validation"], matrix) * std + mean, "validation")
                    rollout_options.append((val, iteration, matrix, loss))
            assert rollout_options
            roll_val, checkpoint, multistep, selected_loss = min(
                rollout_options, key=lambda row: rank(row[0]))
            assert np.array_equal(multistep[:, FIXED], one_step[:, FIXED])
            assert np.linalg.norm(multistep - one_step) > 1e-6
            assert selected_loss < loss_curve[0] and np.all(np.diff(loss_curve) <= 1e-14)
            validated.append((kind, seed, x["test"], one_step, multistep, direct,
                              step_val, roll_val, direct_val, step_penalty, direct_penalty,
                              checkpoint, loss_curve, gradient_error, inactive))
            print(f"Fit {kind:11s} seed {seed}: step/rollout validation error "
                  f"{step_val['error']:.4f}/{roll_val['error']:.4f}, "
                  f"rollout train loss {loss_curve[0]:.4f}->{selected_loss:.4f}, "
                  f"selected iter {checkpoint}, {perf_counter()-start:.1f}s", flush=True)

    # All choices above use validation only. Evaluate the frozen fits together.
    for (kind, seed, test_x, one_step, multistep, direct, step_val, roll_val, direct_val,
         step_penalty, direct_penalty, checkpoint, loss_curve, grad_error, inactive) in validated:
        fits = ((one_step, step_val, step_penalty), (multistep, roll_val, ANCHOR_PENALTY),
                (direct, direct_val, direct_penalty))
        for method, (matrix, val, penalty) in zip(METHODS, fits):
            prediction = (test_x @ matrix if method == "Direct"
                          else rollout(test_x, matrix) * std + mean)
            test, rates = scores(prediction, data["test"])
            results.append(dict(activation=kind, method=method, seed=seed,
                                regularization=penalty, validation=val, test=test,
                                zero_variance_hidden_features=inactive,
                                gradient_check_error=grad_error if method == METHODS[1] else None,
                                rollout_checkpoint=checkpoint if method == METHODS[1] else None,
                                rollout_objective_by_iteration=loss_curve if method == METHODS[1] else None))
            test_rates.setdefault((kind, method), []).append(rates)
            key = f"{kind}_{method}_{seed}"
            saved[key + "_matrix"] = matrix
            saved[key + "_prediction"] = prediction

    samples = np.random.default_rng(5531).integers(0, 64, size=(5000, 64))
    paired = {}
    for kind in activations:
        base, roll, direct = [np.stack(test_rates[kind, method]) for method in METHODS]
        paired[kind] = dict(rollout_minus_one_step=paired_interval(roll, base, samples),
                            rollout_minus_direct=paired_interval(roll, direct, samples))
    control = "Sigmoid" if "QT-Sigmoid" in activations else "ReLU"
    qt = f"QT-{control}"
    qt_contrast = {method: paired_interval(np.stack(test_rates[qt, method]),
                                            np.stack(test_rates[control, method]), samples)
                   for method in METHODS}
    averages = {kind: {method: {metric: float(np.mean([
        row["test"][metric] for row in results if row["activation"] == kind
        and row["method"] == method])) for metric in ("error", "rmse", "miss", "false_alarm")}
        for method in METHODS} for kind in activations}
    saved.update(test_target=data["test"]["target"], test_group=data["test"]["groups"],
                 test_initial_well=data["test"]["initial"])
    output = dict(coverage=split_coverage, test_reference_checks=len(checks),
                  all_reference_well_labels_agree=True,
                  max_reference_position_error=max(c["maxPositionDifference"] for c in checks),
                  feature_seeds=[draw["seed"] for draw in payload["featureDraws"]],
                  horizon=HORIZON, iterations=iterations, ridge_grid=LAMBDAS,
                  anchor_penalty=ANCHOR_PENALTY, feature_count=35,
                  test_averages=averages, paired_differences=paired,
                  runs=results, elapsed_seconds=perf_counter() - started)
    output[f"qt_{control.lower()}_minus_{control.lower()}"] = qt_contrast
    return output, saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--qt-sigmoid", action="store_true",
                        help="Compare sigmoid with tunnelling applied to sigmoid energy.")
    args = parser.parse_args()
    assert args.iterations >= 10
    started = perf_counter()
    payload_bytes = (ROOT / "fresh_trajectories.json").read_bytes()
    assert np.allclose(transmission(np.array([0., 1.])), [0., .8])
    assert np.array_equal(activate("QT-ReLU", np.array([-2., 0.])), [0., 0.])
    activations = ("Sigmoid", "QT-Sigmoid") if args.qt_sigmoid else ACTIVATIONS
    output, saved = compare(json.loads(payload_bytes), args.iterations, started, activations)
    output["dataset_sha256"] = hashlib.sha256(payload_bytes).hexdigest()
    output["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    assert len(output["runs"]) == len(activations) * len(METHODS) * len(output["feature_seeds"])
    prefix = "qt_sigmoid_" if args.qt_sigmoid else ""
    np.savez_compressed(ROOT / f"{prefix}frozen_fits_and_predictions.npz", **saved)
    (ROOT / f"{prefix}results.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    contrast_key = "qt_sigmoid_minus_sigmoid" if args.qt_sigmoid else "qt_relu_minus_relu"
    print(json.dumps({k: output[k] for k in ("test_averages", "paired_differences",
                                            contrast_key, "elapsed_seconds")},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
