"""Run and lock a staged exploration of the Duffing warning experiments."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import numba
import numpy as np
import scipy
import torch
from torch import nn

from adaptation_study import run_study as original
from exploration_study import fast
from exploration_study import scenarios as S

F = S.F
ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "runs/hidden_damping_v2"
ARMS = ("physics_features", "feedforward16", "gru_obs16", "gru16", "gru32", "gru64")
PRIMARY = (
    "adaptive",
    "physics_features",
    "feedforward16",
    "gru_obs16",
    "gru16",
    "gru32",
    "gru64",
)


def as_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def input_arrays(records):
    return tuple(
        torch.from_numpy(np.concatenate([row[k] for row in records]))
        for k in ("history", "physics")
    )


def window(records):
    return original.window(records)


class PhysicsMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(35, 94), nn.Tanh(), nn.Linear(94, 17))

    def forward(self, history, physics):
        return self.head(physics)


def new_model(arm):
    if arm == "physics_features":
        return PhysicsMLP()
    return original.Readout(arm != "feedforward16")


def predict_model(model, arm, x, features):
    if arm == "gru_obs16":
        features = torch.zeros_like(features)
    lens = {"gru32": 32, "gru64": 64}
    return model(x[:, -lens.get(arm, 16) :], features)


def train(arm, data, select, seed, epochs):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    net = new_model(arm)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    history, physics, y = data
    test_x, test_f, test_y = select
    best = np.inf
    history_loss = []
    for _ in range(epochs):
        net.train()
        for ix in torch.randperm(len(y), generator=rng).split(512):
            optimizer.zero_grad()
            loss = loss_fn(predict_model(net, arm, history[ix], physics[ix]), y[ix])
            loss.backward()
            optimizer.step()
        net.eval()
        with torch.inference_mode():
            valid = sum(
                float(loss_fn(predict_model(net, arm, x, f), a)) * len(a)
                for x, f, a in zip(
                    test_x.split(2048),
                    test_f.split(2048),
                    test_y.split(2048),
                    strict=True,
                )
            ) / len(test_y)
        history_loss.append(valid)
        if valid < best:
            best = valid
            chosen = {name: t.detach().clone() for name, t in net.state_dict().items()}
    net.load_state_dict(chosen)
    return net.eval(), history_loss


def dataset(records):
    x, p = input_arrays(records)
    data = window(records)
    lead = data["leads"][data["available"]]
    return x, p, torch.from_numpy(np.where(lead > 0, lead - 1, 16).astype(np.int64))


def build(rows, scenario, norm, q, controls=False, verify=False, profile=False):
    records = []
    for i, row in enumerate(rows):
        case = S.raw(row, scenario, verify)
        records.append(S.features(row, case, norm, q, scenario, controls, profile))
        if i % 4 == 3 or i == len(rows) - 1:
            print("prepared", scenario, i + 1, "of", len(rows), flush=True)
    return records


def score(records, models):
    data = window(records)
    available = data["available"]
    vals = {
        key: np.concatenate([a["forecasts"][key] for a in records])
        for key in records[0]["forecasts"]
    }
    if models:
        x, p = input_arrays(records)
        with torch.inference_mode():
            for arm, nets in models.items():
                probabilities = [
                    np.concatenate(
                        [
                            predict_model(net, arm, h, f)
                            .softmax(1)[:, 3:16]
                            .sum(1)
                            .numpy()
                            for h, f in zip(x.split(2048), p.split(2048), strict=True)
                        ]
                    )
                    for net in nets
                ]
                vals[arm] = np.mean(probabilities, axis=0, dtype=np.float64)
    out = {}
    for key, prob in vals.items():
        assert np.isfinite(prob).all() and np.all((prob >= 0) & (prob <= 1 + 1e-6))
        a = np.full(available.shape, np.nan)
        a[available] = np.clip(prob, 0, 1)
        out[key] = a
    return data, out


def summarize(data, val, threshold):
    stats, leads = F.score_alerts(val, data, threshold)
    result = F.metrics(stats, leads)
    avail = data["available"]
    result["brier"] = float(np.mean((val[avail] - (data["labels"][avail] == 1)) ** 2))
    return result, stats


def evaluate(rows, records, models, thresholds, out, name):
    data, vals = score(records, models)
    metrics, counts = {}, {}
    starts = np.cumsum([0] + [r["count"] for r in rows])
    manifest = []
    for i, row in enumerate(rows):
        span = slice(starts[i], starts[i + 1])
        info = {
            k: summarize(
                {key: value[span] for key, value in data.items()},
                v[span],
                thresholds[k],
            )[0]
            for k, v in vals.items()
        }
        manifest.append({"row": row, "arms": info})
    for key, v in vals.items():
        metrics[key], counts[key] = summarize(data, v, thresholds[key])
    np.savez_compressed(
        out / f"{name}.npz",
        **data,
        **{f"count_{k}": v for k, v in counts.items()},
        **{f"score_{k}": v for k, v in vals.items()},
    )
    d = {
        k: np.concatenate([row["diagnostic"][k] for row in records])
        for k in records[0]["diagnostic"]
    }
    rmse = {
        k: float(np.sqrt(np.mean((v - d["gamma_actual"]) ** 2)))
        for k, v in d.items()
        if k != "gamma_actual"
    }
    families = {}
    for family in S.M.FAMILIES:
        groups = [i for i, row in enumerate(rows) if row["family"] == family]
        if groups:
            ids = np.concatenate([np.arange(starts[i], starts[i + 1]) for i in groups])
            families[family] = {
                key: summarize(
                    {k: x[ids] for k, x in data.items()}, v[ids], thresholds[key]
                )[0]
                for key, v in vals.items()
            }
    gen = np.random.default_rng(649500)
    sample = np.concatenate(
        [
            gen.integers(left, right, size=(2000, right - left))
            for left, right in zip(starts[:-1], starts[1:], strict=True)
        ],
        axis=1,
    )
    totals = {key: v[sample].sum(1) for key, v in counts.items()}
    comparisons = {}
    for left, right in (
        ("bank", "adaptive"),
        ("current_damping_oracle", "adaptive"),
        ("gru16", "feedforward16"),
        ("gru16", "physics_features"),
        ("gru16", "gru_obs16"),
        ("gru32", "gru16"),
        ("gru64", "gru16"),
    ):
        if left not in totals or right not in totals:
            continue
        a, b = totals[left], totals[right]
        eligible = a[:, 1] > 0
        comparisons[left + "_minus_" + right] = {
            "recall_pp_95": np.quantile(
                100 * (a[eligible, 0] - b[eligible, 0]) / a[eligible, 1], [0.025, 0.975]
            ).tolist()
            if eligible.any()
            else None,
            "uncredited_95": np.quantile(
                1600 * (a[:, 2] - b[:, 2]) / a[:, 4], [0.025, 0.975]
            ).tolist(),
        }
    print(
        "Completed",
        name,
        {
            k: (v["hits"], v["events"], round(v["uncredited_per_100_periods"], 3))
            for k, v in metrics.items()
        },
        flush=True,
    )
    return {
        "arms": metrics,
        "settings": manifest,
        "by_family": families,
        "paired": comparisons,
        "damping_rmse": rmse,
        "max_state_disagreement_between_integrators": max(
            r["numerical_peak"] for r in records
        ),
    }


def clock(fn, reps=21):
    fn()
    values = []
    for _ in range(reps):
        t = perf_counter_ns()
        fn()
        values.append((perf_counter_ns() - t) / 1e6)
    return {
        "n": len(values),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.quantile(values, 0.95)),
    }


def benchmark(record, norm, q):
    p = record["profile"]
    m, c, states, phase, drive, w, well, window, sd, mask = [
        p[k]
        for k in (
            "mean",
            "cov",
            "states",
            "phase",
            "drive",
            "frequency",
            "well",
            "window",
            "sd",
            "mask",
        )
    ]
    primary = fast.propagate(states, phase, drive, w, well, 4, True)
    np.testing.assert_array_equal(
        primary, fast.propagate(states, phase, drive, w, well, 4, False)
    )
    archived, _ = S.M.forecast(m, c, phase, well, drive, w[0], True)
    np.testing.assert_array_equal(fast.bins(primary), archived)
    baseline = S.M.posterior(window, phase, drive, w[0], sd, norm[2], q)
    np.testing.assert_allclose(baseline[0], m, rtol=0, atol=1e-8)
    np.testing.assert_allclose(baseline[1], c, rtol=0, atol=1e-8)
    reference = fast.propagate(fast.draw(m, c, S.NODES), phase, drive, w, well, 8, True)
    ref = (reference >= 4).mean(1)
    size_sweep = []
    for count in (16, 32, 64, 128):
        draws = fast.draw(m, c, S.NODES[:count])
        for steps in (2, 4, 8):
            visit = fast.propagate(draws, phase, drive, w, well, steps, True)
            error = np.abs((visit >= 4).mean(1) - ref)
            size_sweep.append(
                {
                    "states": count,
                    "substeps": steps,
                    "probability_mae": float(error.mean()),
                    "max_difference": float(error.max()),
                    "latency": clock(
                        lambda: fast.propagate(
                            draws, phase, drive, w, well, steps, True
                        )
                    ),
                }
            )
    timings = {}
    for n in (1, len(m)):

        def compiled(early):
            samples = fast.draw(m[:n], c[:n], S.NODES[:64])
            return fast.bins(
                fast.propagate(samples, phase[:n], drive, w[:n], well[:n], 4, early)
            ), fast.central(m[:n], phase[:n], drive, w[:n])

        timings[str(n)] = {
            "numpy_with_central": clock(
                lambda: S.M.forecast(
                    m[:n], c[:n], phase[:n], well[:n], drive, w[0], True
                )
            ),
            "compiled_with_central": clock(lambda: compiled(False)),
            "compiled_with_central_early_entry": clock(lambda: compiled(True)),
            "numpy_estimator": clock(
                lambda: S.M.posterior(
                    window[:n], phase[:n], drive, w[0], sd, norm[2], q
                )
            ),
            "compiled_estimator": clock(
                lambda: S.posterior(window[:n], phase[:n], drive, w[:n], sd, norm, q)
            ),
        }
    # Reuse the first 16 outcomes. Additional paths are propagated only if
    # the smaller ensemble disagrees, or the central path nears a core edge.
    center = fast.central(m, phase, drive, w)
    prefix = primary[:, :16]
    risk = (prefix >= 4).mean(1)
    refine = ((risk > 0) & (risk < 1)) | (np.abs(np.abs(center) - 0.4).min(1) < 0.025)
    nested = risk.copy()
    nested[refine] = (primary[refine] >= 4).mean(1)

    def incremental(n):
        first = fast.propagate(
            states[:n, :16], phase[:n], drive, w[:n], well[:n], 4, True
        )
        p = (first >= 4).mean(1)
        central = fast.central(m[:n], phase[:n], drive, w[:n])
        mask = ((p > 0) & (p < 1)) | (np.abs(np.abs(central) - 0.4).min(1) < 0.025)
        if mask.any():
            remaining = fast.propagate(
                states[:n][mask, 16:],
                phase[:n][mask],
                drive,
                w[:n][mask],
                well[:n][mask],
                4,
                True,
            )
            p[mask] = (
                np.count_nonzero(first[mask] >= 4, axis=1)
                + np.count_nonzero(remaining >= 4, axis=1)
            ) / 64
        return p

    np.testing.assert_array_equal(incremental(len(m)), nested)
    for n in (1, len(m)):
        timings[str(n)]["nested_forecast_prepared_states"] = clock(
            lambda: incremental(n)
        )
        timings[str(n)]["fixed64_forecast_prepared_states"] = clock(
            lambda: (
                fast.propagate(states[:n], phase[:n], drive, w[:n], well[:n], 4, True)
                >= 4
            ).mean(1)
        )
    quantized = fast.propagate(states.astype("f4"), phase, drive, w, well, 4, True)
    return {
        "verified": {
            "early_exit_label_parity": True,
            "archived_bins_equal": True,
            "observer_max_error": float(np.max(np.abs(baseline[0] - m))),
        },
        "timings": timings,
        "integration_sweep": size_sweep,
        "reference_paths": 128,
        "reference_substeps": 8,
        "float32_storage_changed_event_labels": int(
            np.count_nonzero(quantized != primary)
        ),
        "nested_fraction_escalated": float(refine.mean()),
        "nested_mean_error_vs_fixed64": float(
            np.mean(np.abs(nested - (primary >= 4).mean(1)))
        ),
        "scope": "64 prepared contexts from one ordinary development configuration; warm calls; no I/O",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-coupled", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    out = args.out
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    archived = as_json(BASELINE / "protocol.json")
    old_lock = as_json(BASELINE / "lock.json")
    if old_lock["protocol_sha256"] != digest(BASELINE / "protocol.json"):
        raise ValueError("Previous protocol hash mismatch")
    for name, checksum in archived["source_sha256"].items():
        if checksum != digest(ROOT / name):
            raise ValueError(f"Previous source hash mismatch: {name}")
    scalar = old_lock["normalization"]
    norm = (
        scalar["mean"],
        scalar["scale"],
        (np.array(scalar["prior_state"]), np.array(scalar["prior_cov"])),
    )
    q = old_lock["selected_q"]
    design = S.layout()
    if args.smoke:
        design = {
            k: [row | {"seed": row["seed"] + 10000, "count": 4} for row in rows[:3]]
            for k, rows in design.items()
        }
    seeds = (647901,) if args.smoke else (647901, 647902)
    epochs = 1 if args.smoke else 6
    source = [
        Path(__file__).resolve(),
        Path(S.__file__).resolve(),
        Path(fast.__file__).resolve(),
    ]
    protocol = {
        "main": "Predict well transitions in a driven damped oscillator, and test what carries to a more complex system.",
        "seed_manifest": design,
        "calibration_alert_cap": 4.0,
        "holdout_alert_cap": 5.0,
        "historical_lock_sha256": digest(BASELINE / "lock.json"),
        "train_seeds": seeds,
        "epochs": epochs,
        "logger": "First eligible target entry, same as previous study.",
        "information": "16–64 causal sensor readings, known drive amplitude and observed phase/frequency. Future forecasts hold current frequency and damping draw fixed.",
        "measurement_stress": {
            "noise20": "twice nominal sensor noise",
            "gap": "12% independent missing readings; shared availability",
            "irregular": "as-of sample received up to 0.42 tick early, treated as on-grid by current observer",
        },
        "oracle": "true current damping applied throughout each estimation window and forecast. No future damping.",
        "selection": "Choose highest development hits with pooled uncredited alerts <=5, tie goes to fewer alerts. Exclude oracle and fixed from deployment selection.",
        "source_sha256": {str(p.relative_to(ROOT)): digest(p) for p in source},
        "versions": {
            "scipy": scipy.__version__,
            "numpy": np.__version__,
            "numba": numba.__version__,
            "torch": str(torch.__version__),
            "cuda_available": torch.cuda.is_available(),
        },
    }
    original.dump(out / "protocol.json", protocol)
    a = dataset(build(design["train"], "ordinary", norm, q))
    b = dataset(build(design["select"], "ordinary", norm, q))
    models, checksums, learning = {}, {}, {}
    for arm in ARMS:
        models[arm], checksums[arm], learning[arm] = [], {}, []
        for seed in seeds:
            model, curve = train(arm, a, b, seed, epochs)
            models[arm].append(model)
            path = out / f"{arm}_{seed}.pt"
            torch.save(model.state_dict(), path)
            checksums[arm][path.name] = digest(path)
            learning[arm].append(curve)
            print("trained", arm, seed, round(min(curve), 5), flush=True)
    del a, b
    original.dump(out / "learning.json", learning)
    calibration = build(design["calibration"], "ordinary", norm, q, controls=True)
    data, values = score(calibration, models)
    for arm in ("gru16", "feedforward16"):
        _, extra = score(calibration, {arm: models[arm][:1]})
        values[arm + "_single"] = extra[arm]
    thresholds, cal = {}, {}
    for key, prob in values.items():
        thresholds[key], cal[key] = F.calibrate(prob, data)
    original.dump(
        out / "calibration_lock.json",
        {
            "protocol_sha256": digest(out / "protocol.json"),
            "thresholds": {
                k: v if np.isfinite(v) else "inf" for k, v in thresholds.items()
            },
            "calibration": cal,
            "weights": checksums,
        },
    )
    del calibration, data, values
    dev = build(
        design["development"],
        "ordinary",
        norm,
        q,
        controls=True,
        verify=True,
        profile=True,
    )
    result = {
        "development": evaluate(
            design["development"], dev, models, thresholds, out, "development"
        )
    }
    variants = result["development"]["arms"]
    eligible = [
        k
        for k in ("adaptive", "bank", *ARMS)
        if variants[k]["uncredited_per_100_periods"] <= 5.0
    ]
    champion = (
        max(eligible, key=lambda k: (variants[k]["hits"], -variants[k]["uncredited"]))
        if eligible
        else "adaptive"
    )
    result["choice"] = champion
    fast_profile = benchmark(dev[0], norm, q)
    context = dev[0]
    x, p = input_arrays([context])
    with torch.inference_mode():
        fast_profile["readouts"] = {
            key: clock(
                lambda n=n, k=k, models_here=nets: [
                    predict_model(net, k, x[:1], p[:1]) for net in models_here[:n]
                ]
            )
            for k, nets in models.items()
            for n in (1, len(nets))
            for key in (f"{k}_{n}_fit",)
        }
    result["speed"] = fast_profile
    original.dump(
        out / "deployment_lock.json",
        {
            "calibration_lock_sha256": digest(out / "calibration_lock.json"),
            "development_counts_sha256": digest(out / "development.npz"),
            "arm": champion,
            "recurrent_length_choice": max(
                ("gru16", "gru32", "gru64"),
                key=lambda k: (
                    -1
                    if variants[k]["uncredited_per_100_periods"] > 5
                    else variants[k]["hits"]
                ),
            ),
            "compiled_forecast_verified": True,
        },
    )
    original.dump(out / "results.json", result)
    del dev
    for scenario in S.SHIFTS:
        if scenario == "coupled" and args.skip_coupled:
            continue
        rows = design.get(scenario, design["confirmation"])
        controls = (
            scenario == "ordinary" or champion == "bank" or scenario.startswith("flip")
        )
        records = build(rows, scenario, norm, q, controls=controls, verify=True)
        result[scenario] = evaluate(rows, records, models, thresholds, out, scenario)
        if scenario == "ordinary":
            for arm in ("gru16", "feedforward16"):
                _, single = score(records, {arm: models[arm][:1]})
                info, cnt = summarize(
                    window(records), single[arm], thresholds[arm + "_single"]
                )
                result[scenario]["arms"][arm + "_single"] = info
                with np.load(out / "ordinary.npz", allow_pickle=False) as arrays:
                    old_arrays = dict(arrays)
                np.savez_compressed(
                    out / "ordinary.npz",
                    **old_arrays,
                    **{f"count_{arm}_single": cnt, f"score_{arm}_single": single[arm]},
                )
        original.dump(out / "results.json", result)
    original.dump(
        out / "completed.json",
        {"result_sha256": digest(out / "results.json"), "chosen": champion},
    )
    print("Exploration run complete", champion, flush=True)


if __name__ == "__main__":
    main()
