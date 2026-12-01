"""Test well-transition warnings with hidden damping and matched neural readouts."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter, perf_counter_ns

import numpy as np
import scipy
import torch
from torch import nn

import model as M

F = M.previous
ROOT = Path(__file__).resolve().parents[1]
SEEDS = (641501, 641502)
EPOCHS = 10
BOOTSTRAP_SEED = 641901
MIN_RECALL_GAIN = 2.0


def dump(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Readout(nn.Module):
    def __init__(self, recurrent):
        super().__init__()
        self.recurrent = recurrent
        if recurrent:
            self.history = nn.GRU(7, 32, batch_first=True)
            self.head = nn.Linear(32 + 35, 17)
        else:
            self.history = nn.Flatten()
            self.head = nn.Sequential(
                nn.Linear(16 * 7 + 35, 30), nn.Tanh(), nn.Linear(30, 17)
            )

    def forward(self, history, physics):
        if self.recurrent:
            curve, _ = self.history(history)
            history = curve[:, -1]
        else:
            history = self.history(history)
        return self.head(torch.cat((history, physics), dim=1))


def e0(raw, row, norm):
    time = 43
    j = np.flatnonzero(M.MONITOR == time)[0]
    record, _, _ = M.observations(row, raw, *norm[:2])
    altered = list(raw)
    altered[1] = raw[1].copy()
    altered[1][:, time + 1 :] += 100
    alternate, _, _ = M.observations(row, altered, *norm[:2])
    histories = []
    for data in (record, alternate):
        indices = np.flatnonzero(np.where(data["available"])[1] == j)
        histories.append(
            tuple(data[key][indices] for key in ("history", "windows", "phase"))
        )
    for a, b in zip(*histories, strict=True):
        np.testing.assert_array_equal(a, b)
    state = np.array([[0.37, -0.48, np.log(0.2)]])
    initial = np.concatenate((state[:, :, None], np.eye(3)[None]), axis=2)
    phase = np.array([0.5])
    args = phase, row["drive"], row["frequency"]
    step = M.advance(initial, *args, True)
    for k in range(3):
        offset = np.eye(3)[k] * 1e-6
        finite = (
            M.advance(state + offset, *args) - M.advance(state - offset, *args)
        ) / 2e-6
        np.testing.assert_allclose(step[:, :, k + 1], finite, rtol=1e-6, atol=1e-9)
    old = M.DYNAMICS.advance(
        state[:, :2], phase, [0.2, row["drive"], row["frequency"]], 4
    )
    np.testing.assert_allclose(old, step[:, :2, 0], atol=2e-15, rtol=0)
    F.verify()
    return {
        "future_perturbation_check": True,
        "analytic_jacobian_check": True,
        "forecast_kernel_parity": True,
        "archived_first_entry_fixtures": True,
    }


def tune(rows, truth, norm):
    sd = 0.10 * norm[1]
    stats = {}
    for q in M.Q_CANDIDATES:
        by_kind = {key: [] for key in M.FAMILIES}
        for row, raw in zip(rows, truth, strict=True):
            rec, gamma, _ = M.observations(row, raw, *norm[:2])
            r, j = np.where(rec["available"])
            ix = np.flatnonzero(j % 4 == 0)
            m, _ = M.posterior(
                rec["windows"][ix],
                rec["phase"][ix],
                row["drive"],
                row["frequency"],
                sd,
                norm[2],
                q,
            )
            by_kind[row["family"]].append(
                (np.exp(m[:, 2]) - gamma[M.MONITOR[j[ix]]]) ** 2
            )
        rmse = {k: float(np.sqrt(np.concatenate(v).mean())) for k, v in by_kind.items()}
        stats[q] = rmse
    q = min(stats, key=lambda option: sum(v * v for v in stats[option].values()))
    print(
        "Selected log-damping process standard deviation",
        q,
        "on selection only",
        flush=True,
    )
    return q, stats


def build(row, raw, norm, q, also_fixed, parity=False):
    record, gamma, clean = M.observations(row, raw, *norm[:2])
    d, w, sd = row["drive"], row["frequency"], 0.1 * norm[1]
    valid = record["available"]
    rows, cols = np.where(valid)
    truth_gamma = gamma[M.MONITOR[cols]]
    target = record["well"][valid]
    parts, p_fixed, gamma_parts, state_adaptive, state_fixed = [], [], [], [], []
    profile = np.zeros(4)
    for start in range(0, len(target), 512):
        section = slice(start, start + 512)
        win, phase, well = (
            record["windows"][section],
            record["phase"][section],
            target[section],
        )
        t = perf_counter()
        m, c = M.posterior(win, phase, d, w, sd, norm[2], q)
        profile[0] += perf_counter() - t
        t = perf_counter()
        bins, center = M.forecast(m, c, phase, well, d, w, True)
        profile[1] += perf_counter() - t
        if parity and start == 0:
            args = m[:12], c[:12], phase[:12], well[:12], d, w, True
            before, baseline = M.forecast(*args, fused=False)
            np.testing.assert_array_equal(before, bins[:12])
            np.testing.assert_array_equal(baseline, center[:12])
        sigma = np.sqrt(c[:, 2, 2])
        parts.append(
            np.column_stack(
                (
                    bins,
                    center * (-well[:, None]) / norm[1],
                    m[:, 2] - np.log(0.2),
                    sigma,
                )
            )
        )
        gamma_parts.append(
            np.column_stack(
                (
                    np.exp(m[:, 2]),
                    np.exp(m[:, 2] - 1.645 * sigma),
                    np.exp(m[:, 2] + 1.645 * sigma),
                )
            )
        )
        state_adaptive.append(m[:, :2])
        if also_fixed:
            t = perf_counter()
            fixed, c_fixed = M.DYNAMICS.posterior(win, phase, [0.2, d, w], sd, norm[2])
            state_fixed.append(fixed)
            profile[2] += perf_counter() - t
            t = perf_counter()
            reference, _ = M.forecast(
                fixed, c_fixed, phase, well, d, w, False, central=False
            )
            p_fixed.append(reference.astype("f4"))
            profile[3] += perf_counter() - t
    record["physics"] = np.concatenate(parts).astype("f4")
    np.testing.assert_allclose(record["physics"][:, :17].sum(1), 1.0, rtol=0, atol=1e-7)
    if also_fixed:
        record["fixed"] = np.concatenate(p_fixed)
    estimate = np.concatenate(gamma_parts)
    gamma_grid = np.full(valid.shape, np.nan)
    gamma_grid[valid] = estimate[:, 0]
    recovery = []
    if row["family"] == "jump":
        j = np.searchsorted(M.MONITOR, row["jump_tick"])
        for path in gamma_grid:
            within = np.abs(path[j:] - row["gamma_end"]) <= 0.01
            first = np.flatnonzero(
                np.convolve(within.astype(int), np.ones(3, dtype=int), mode="valid")
                == 3
            )
            if len(first):
                recovery.append(int(first[0]))
    return record, {
        "estimated_gamma": estimate,
        "true_gamma": truth_gamma,
        "state_error": np.concatenate(state_adaptive) - clean[rows, M.MONITOR[cols]],
        "fixed_state_error": np.concatenate(state_fixed) - clean[rows, M.MONITOR[cols]]
        if also_fixed
        else None,
        "recoveries": recovery,
        "profile_seconds": profile,
    }


def combine(records, key):
    return np.concatenate([each[key] for each in records])


def tensors(records):
    labels = combine(records, "leads")[combine(records, "available")]
    return (
        torch.from_numpy(combine(records, "history")),
        torch.from_numpy(combine(records, "physics")),
        torch.from_numpy(np.where(labels > 0, labels - 1, 16).astype(np.int64)),
    )


def fit(train, select, recurrent, seed, epochs):
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    net = Readout(recurrent)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    objective = nn.CrossEntropyLoss()
    x, p, y = train
    vx, vp, vy = select
    best = np.inf
    losses = []
    for epoch in range(1, epochs + 1):
        net.train()
        for ids in torch.randperm(len(y), generator=order).split(256):
            optimizer.zero_grad()
            loss = objective(net(x[ids], p[ids]), y[ids])
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.inference_mode():
            val = sum(
                float(objective(net(a, b), c)) * len(c)
                for a, b, c in zip(
                    vx.split(2048), vp.split(2048), vy.split(2048), strict=True
                )
            ) / len(vy)
        if not np.isfinite(val):
            raise ValueError("Nonfinite selection loss")
        losses.append(val)
        if val < best:
            best = val
            weights = {
                key: value.detach().clone() for key, value in net.state_dict().items()
            }
            chosen = epoch
        if epoch % 5 == 0 or epoch == epochs:
            print(
                "recurrent" if recurrent else "feedforward",
                seed,
                epoch,
                round(val, 5),
                flush=True,
            )
    net.load_state_dict(weights)
    return net.eval(), {"selection_loss": losses, "selected_epoch": chosen}


def scores(records, models):
    valid = combine(records, "available")
    result = {}
    fx = combine(records, "fixed")
    physics = combine(records, "physics")
    values = {"fixed": fx[:, 3:16].sum(1), "adaptive": physics[:, 3:16].sum(1)}
    for arm, nets in models.items():
        x, p, _ = tensors(records)
        with torch.inference_mode():
            probabilities = [
                np.concatenate(
                    [
                        net(a, b).softmax(1)[:, 3:16].sum(1).numpy()
                        for a, b in zip(x.split(2048), p.split(2048), strict=True)
                    ]
                )
                for net in nets
            ]
        values[arm] = np.mean(probabilities, axis=0, dtype=np.float64)
    for arm, value in values.items():
        grid = np.full(valid.shape, np.nan)
        if not np.isfinite(value).all() or np.any((value < -1e-6) | (value > 1 + 1e-6)):
            raise ValueError("Invalid score")
        grid[valid] = np.clip(value, 0, 1)
        result[arm] = grid
    return result


def window(records):
    return {
        key: combine(records, key)
        for key in ("well", "available", "switch", "leads", "labels")
    }


def evaluation(raw, score, thresholds):
    totals, counts = {}, {}
    for arm, value in score.items():
        stats, lead = F.score_alerts(value, raw, thresholds[arm])
        totals[arm] = F.metrics(stats, lead)
        valid = raw["available"]
        totals[arm]["brier"] = float(
            np.mean((value[valid] - (raw["labels"][valid] == 1)) ** 2)
        )
        counts[arm] = stats
    return totals, counts


def paired(counts, strata):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    resample = np.concatenate([rng.choice(a, (2500, len(a))) for a in strata], axis=1)
    totals = {key: val[resample].sum(1) for key, val in counts.items()}
    result = {}
    for left, right in (
        ("adaptive", "fixed"),
        ("feedforward", "adaptive"),
        ("recurrent", "feedforward"),
        ("recurrent", "adaptive"),
    ):
        lcount, rcount = totals[left], totals[right]
        ok = lcount[:, 1] > 0
        delta = 100 * (lcount[ok, 0] - rcount[ok, 0]) / lcount[ok, 1]
        alert = 1600 * (lcount[:, 2] - rcount[:, 2]) / lcount[:, 4]
        result[f"{left}_minus_{right}"] = {
            "recall_pp_95": np.quantile(delta, [0.025, 0.975]).tolist()
            if len(delta)
            else None,
            "alerts_per100_95": np.quantile(alert, [0.025, 0.975]).tolist(),
        }
    return result


def estimator_summary(diagnostics, size):
    estimate = np.concatenate([a["estimated_gamma"] for a in diagnostics])
    truth = np.concatenate([a["true_gamma"] for a in diagnostics])
    recovery = [r for a in diagnostics for r in a["recoveries"]]
    return {
        "damping_rmse_fixed": float(np.sqrt(np.mean((truth - 0.20) ** 2))),
        "damping_rmse_adaptive": float(np.sqrt(np.mean((truth - estimate[:, 0]) ** 2))),
        "nominal_90pct_interval_coverage": float(
            np.mean((truth >= estimate[:, 1]) & (truth <= estimate[:, 2]))
        ),
        "state_rmse_adaptive": np.sqrt(
            np.mean(
                np.concatenate([a["state_error"] for a in diagnostics]) ** 2, axis=0
            )
        ).tolist(),
        "state_rmse_fixed": np.sqrt(
            np.mean(
                np.concatenate([a["fixed_state_error"] for a in diagnostics]) ** 2,
                axis=0,
            )
        ).tolist(),
        "jump_recovered": len(recovery),
        "trajectories": size,
        "median_recovery_readings_from_jump": float(np.median(recovery))
        if recovery
        else None,
    }


def profile(examples, rows, norm, q, models):
    rng = np.random.default_rng(641989)
    elapsed = {}
    for datum, row in zip(examples, rows, strict=True):
        d, w, sd = row["drive"], row["frequency"], 0.10 * norm[1]
        for k in rng.choice(len(datum["windows"]), 4, replace=False):
            section = slice(k, k + 1)
            win, phase, side = (
                datum["windows"][section],
                datum["phase"][section],
                datum["well"][datum["available"]][section],
            )

            def measure(key, fn):
                t = perf_counter_ns()
                v = fn()
                elapsed.setdefault(key, []).append((perf_counter_ns() - t) / 1e6)
                return v

            fixed, fc = measure(
                "fixed_state_estimation",
                lambda: M.DYNAMICS.posterior(win, phase, [0.2, d, w], sd, norm[2]),
            )
            measure(
                "fixed_64_path_forecast",
                lambda: M.forecast(fixed, fc, phase, side, d, w, False, central=False),
            )
            m, c = measure(
                "joint_state_estimation",
                lambda: M.posterior(win, phase, d, w, sd, norm[2], q),
            )
            funcs = {"adaptive_64_fused": True, "adaptive_64_separate": False}
            for name in rng.permutation(list(funcs)):
                measure(
                    name,
                    lambda: M.forecast(
                        m, c, phase, side, d, w, True, fused=funcs[name]
                    ),
                )
            h = torch.from_numpy(datum["history"][section])
            p = torch.from_numpy(datum["physics"][section])
            with torch.inference_mode():
                for key, nets in models.items():
                    measure(
                        key + "_readout", lambda: [net(h, p).softmax(1) for net in nets]
                    )
    return {
        k: {
            "n": len(v),
            "p50_ms": float(np.quantile(v, 0.5)),
            "p95_ms": float(np.quantile(v, 0.95)),
        }
        for k, v in elapsed.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    rows = M.design(args.smoke)
    archives = ROOT / "runs/upgrade_first_entry_v1"
    seeds = SEEDS[:1] if args.smoke else SEEDS
    epochs = 2 if args.smoke else EPOCHS
    protocol = {
        "main_experiment": "Prediction of state transitions in a dynamical damped driven oscillator, as a test case for future more complicated problems.",
        "study_question": "Can online damping estimation or a matched learned readout improve actionable well-transition warnings?",
        "rows": rows,
        "calibration_cap": 4.0,
        "test_cap": 5.0,
        "practical_gain_pp": MIN_RECALL_GAIN,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "torch": str(torch.__version__),
        },
        "readout_seeds": seeds,
        "epochs": epochs,
        "history": 16,
        "forecast_paths": 64,
        "lead_range": [4, 16],
        "nominal_damping": 0.2,
        "damping_bounds": np.exp(M.BOUNDS).tolist(),
        "initial_log_damping_sd": M.START_LOG_SD,
        "forecast_damping": "Hold each posterior damping draw fixed for its forward path.",
        "estimator_selection": "Mean squared damping error averaged equally over selection condition families.",
        "measurement_noise_as_clean_training_sd": 0.10,
        "log_damping_q_options": M.Q_CANDIDATES,
        "source_sha256": {
            str(p.relative_to(ROOT)): sha(p)
            for p in (
                Path(__file__).resolve(),
                Path(M.__file__).resolve(),
                Path(F.__file__).resolve(),
                Path(M.DYNAMICS.__file__).resolve(),
                Path(M.BASE.__file__).resolve(),
            )
        },
        "verified_reference_lock_sha256": sha(archives / "lock.json"),
        "sample_seed": M.NODE_SEED,
    }
    dump(out / "protocol.json", protocol)
    train_raw = [M.generate(row) for row in rows["train"]]
    select_raw = [M.generate(row) for row in rows["select"]]
    clean = np.concatenate([sample[2] for sample in train_raw])
    history_start = clean[:, M.HISTORY[:, 0]].reshape(-1, 2)
    norm = (
        float(clean[..., 0].mean()),
        float(clean[..., 0].std(ddof=1)),
        (history_start.mean(0), np.cov(history_start.T)),
    )
    checks = e0(train_raw[0], rows["train"][0], norm)
    q, tuning = tune(rows["select"], select_raw, norm)

    def stage(split, raw, verify):
        result, diagnostic = [], []
        for index, (row, datum) in enumerate(zip(rows[split], raw, strict=True)):
            print(split, row["family"], row["group"], flush=True)
            record, stats = build(
                row, datum, norm, q, verify, parity=verify and index % 3 == 0
            )
            result.append(record)
            diagnostic.append(stats)
        return result, diagnostic

    train, _ = stage("train", train_raw, False)
    select, _ = stage("select", select_raw, False)
    training, validation = tensors(train), tensors(select)
    models, checkpoints, learning = {}, {}, {}
    for name in ("feedforward", "recurrent"):
        models[name], checkpoints[name], learning[name] = [], {}, {}
        for seed in seeds:
            fit_net, record = fit(
                training, validation, name == "recurrent", seed, epochs
            )
            models[name].append(fit_net)
            path = out / f"{name}_{seed}.pt"
            torch.save(fit_net.state_dict(), path)
            checkpoints[name][path.name] = sha(path)
            learning[name][str(seed)] = record
    dump(out / "learning.json", learning)
    calibration, _ = stage(
        "calibration", [M.generate(row) for row in rows["calibration"]], True
    )
    val_score = scores(calibration, models)
    thresholds, cal_results = {}, {}
    for arm in M.ARM_KEYS:
        thresholds[arm], cal_results[arm] = F.calibrate(
            val_score[arm], window(calibration)
        )
    dump(
        out / "lock.json",
        {
            "protocol_sha256": sha(out / "protocol.json"),
            "selected_q": q,
            "selection_rmse": tuning,
            "calibration": cal_results,
            "thresholds": {
                k: v if np.isfinite(v) else "inf" for k, v in thresholds.items()
            },
            "weights": checkpoints,
            "normalization": {
                "mean": norm[0],
                "scale": norm[1],
                "prior_state": norm[2][0].tolist(),
                "prior_cov": norm[2][1].tolist(),
            },
        },
    )
    print("Thresholds and models locked. Beginning holdout.", flush=True)
    test, diag = stage(
        "test", [M.generate(row, verify=True) for row in rows["test"]], True
    )
    score = scores(test, models)
    pooled, counts = evaluation(window(test), score, thresholds)
    offsets = np.cumsum([0] + [row["count"] for row in rows["test"]])
    all_strata = [
        np.arange(a, b) for a, b in zip(offsets[:-1], offsets[1:], strict=True)
    ]
    by_family, by_setting = {}, {}
    for family in M.FAMILIES:
        included = [i for i, row in enumerate(rows["test"]) if row["family"] == family]
        strata = [all_strata[i] for i in included]
        indices = np.concatenate(strata)
        totals, fc = evaluation(
            window([test[i] for i in included]),
            {k: v[indices] for k, v in score.items()},
            thresholds,
        )
        diag_result = estimator_summary([diag[i] for i in included], len(indices))
        by_family[family] = {
            "arms": totals,
            "estimation": diag_result,
            "paired": paired(counts, strata),
        }
    for i, (row, rec) in enumerate(zip(rows["test"], test, strict=True)):
        by_setting[f"{row['family']}_{row['group']}"] = evaluation(
            window([rec]), {k: v[all_strata[i]] for k, v in score.items()}, thresholds
        )[0]
    np.savez_compressed(
        out / "holdout.npz",
        **window(test),
        **{f"counts_{k}": v for k, v in counts.items()},
        **{f"score_{k}": v for k, v in score.items()},
    )
    result = {
        "arms": pooled,
        "paired": paired(counts, all_strata),
        "families": by_family,
        "settings": by_setting,
        "settings_within_cap": {
            arm: sum(
                int(x[arm]["uncredited_per_100_periods"] <= 5) for x in by_setting.values()
            )
            for arm in M.ARM_KEYS
        },
        "checks": checks,
        "truth_checks": [x["check"] for x in test],
        "parameters": {
            k: sum(p.numel() for p in v[0].parameters()) for k, v in models.items()
        },
        "profile": profile(test, rows["test"], norm, q, models),
    }
    dump(out / "results.json", result)
    print(
        {
            k: (v["hits"], v["events"], v["uncredited_per_100_periods"])
            for k, v in pooled.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
