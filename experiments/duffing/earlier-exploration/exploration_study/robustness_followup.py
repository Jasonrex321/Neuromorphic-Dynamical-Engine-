"""Test short-gap alert continuity and measurement-aware training."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from exploration_study import run_exploration as R
from exploration_study.verify_exploration import labels_from_entries

SCENARIOS = ("ordinary", "noise20", "gap", "irregular")
LIMITS = (0, 1, 2, 3)
ARM = "physics_features"
FIT = 647901


def previous_observation(valid, limit):
    col = np.arange(valid.shape[1])
    indices = np.maximum.accumulate(np.where(valid, col, -1), axis=1)
    previous = np.pad(indices[:, :-1], ((0, 0), (1, 0)), constant_values=-1)
    return previous, (previous >= 0) & (col - previous <= limit + 1)


def episodes(data, score, threshold, limit, previous=None):
    valid = data["available"]
    active = valid & (score >= threshold)
    idx, bridge = previous_observation(valid, limit) if previous is None else previous
    continued = np.take_along_axis(active, np.maximum(idx, 0), axis=1) & bridge
    starts = active & ~continued
    entries, leads = data["switch"], data["leads"]
    counts = np.zeros((len(active), 6), dtype=int)
    counts[:, 1] = np.count_nonzero(entries[:, 32:148], axis=1)
    counts[:, 3] = starts.sum(1)
    counts[:, 4] = 128
    counts[:, 5] = valid.sum(1)
    credited = []
    for i in np.flatnonzero(starts.any(1)):
        used = set()
        for j in np.flatnonzero(starts[i]):
            lead = int(leads[i, j])
            tick = j + 16 + lead
            if 4 <= lead <= 16 and tick not in used:
                used.add(tick)
                if 32 <= tick < 148:
                    counts[i, 0] += 1
                    credited.append(lead)
            else:
                counts[i, 2] += 1
    return R.F.metrics(counts, credited), counts


def select_threshold(data, score, limit):
    values = score[data["available"]]
    tail = np.sort(values)[-max(1, int(len(values) * 0.02)) :]
    trials = np.r_[
        np.unique(np.r_[np.quantile(values, np.linspace(0, 1, 101)), tail]), np.inf
    ]
    previous = previous_observation(data["available"], limit)
    best = (-1, 0, np.inf)
    for threshold in trials:
        metric, _ = episodes(data, score, threshold, limit, previous)
        candidate = (metric["hits"], -metric["uncredited"], float(threshold))
        if metric["uncredited_per_100_periods"] <= 4 and candidate > best:
            best = candidate
    return best[-1]


def archive_scores(out, name, data, scores, options, baseline_threshold):
    arrays = dict(data)
    metrics = {}
    leads = labels_from_entries(data["well"], data["switch"])
    np.testing.assert_array_equal(data["leads"], leads)
    for key, (source, threshold, policy) in options.items():
        prob = scores[source]
        metrics[key], counts = episodes(data, prob, threshold, policy)
        if policy == 0:
            old, old_counts = R.summarize(data, prob, threshold)
            assert metrics[key]["hits"] == old["hits"]
            np.testing.assert_array_equal(counts, old_counts)
        arrays[f"count_{key}"] = counts
    for key, prob in scores.items():
        arrays[f"score_{key}"] = prob
    risk = scores["frozen"]
    for limit in LIMITS:
        key = f"frozen_hold{limit}"
        metrics[key], arrays[f"count_{key}"] = episodes(
            data, risk, baseline_threshold, limit
        )
    np.savez_compressed(out / f"{name}.npz", **arrays)
    return metrics


def load_models(primary):
    loaded = []
    for seed in R.as_json(primary / "protocol.json")["train_seeds"]:
        model = R.new_model(ARM)
        model.load_state_dict(
            torch.load(
                primary / f"{ARM}_{seed}.pt", map_location="cpu", weights_only=True
            )
        )
        loaded.append(model.eval())
    return loaded


def fit_rows(rows, select, norm, q):
    features, targets = [], []
    for k, scenario in enumerate(SCENARIOS[:3]):
        part = R.build(rows[k::3], scenario, norm, q)
        data = R.window(part)
        leads = data["leads"][data["available"]]
        features.append(np.concatenate([r["physics"] for r in part]))
        targets.append(np.where(leads > 0, leads - 1, 16))
    x = torch.from_numpy(np.concatenate(features))
    y = torch.from_numpy(np.concatenate(targets).astype(np.int64))
    sx = torch.from_numpy(np.concatenate([r["physics"] for r in select]))
    data = R.window(select)
    lead = data["leads"][data["available"]]
    sy = torch.from_numpy(np.where(lead > 0, lead - 1, 16).astype(np.int64))
    torch.manual_seed(FIT)
    shuffle = torch.Generator().manual_seed(FIT)
    model = R.PhysicsMLP()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    loss = nn.CrossEntropyLoss()
    losses, best = [], np.inf
    for _ in range(6):
        model.train()
        for indices in torch.randperm(len(y), generator=shuffle).split(512):
            opt.zero_grad()
            loss(model(None, x[indices]), y[indices]).backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            losses.append(float(loss(model(None, sx), sy)))
        if losses[-1] < best:
            best = losses[-1]
            weights = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(weights)
    return model, losses, len(y)


def predictions(records, models, mixed):
    data, base = R.score(records, {ARM: models})
    _, first = R.score(records, {ARM: models[:1]})
    _, add = R.score(records, {ARM: [mixed]})
    return data, {
        "frozen": base[ARM],
        "one_fit": first[ARM],
        "mixed": add[ARM],
        "adaptive": base["adaptive"],
    }


def limits_for(options):
    return {
        key: dict(
            model=source, threshold=t if np.isfinite(t) else "inf", missing_limit=n
        )
        for key, (source, t, n) in options.items()
    }


def main(primary, out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    historical = R.as_json(R.BASELINE / "lock.json")
    norm_doc = historical["normalization"]
    norm = (
        norm_doc["mean"],
        norm_doc["scale"],
        (np.array(norm_doc["prior_state"]), np.array(norm_doc["prior_cov"])),
    )
    q = historical["selected_q"]
    original = R.as_json(primary / "protocol.json")["seed_manifest"]
    # Training/settings exposure remains the same. Calibration and final
    # evaluation use new initial states, measurement and missingness draws.
    cal_rows = [r | {"seed": 650000 + i} for i, r in enumerate(original["calibration"])]
    dev_rows = [r | {"seed": 651000 + i} for i, r in enumerate(original["development"])]
    new_pairs = ((0.255, 1.15), (0.285, 1.275), (0.319, 1.099), (0.346, 1.23))
    final_rows = [
        r
        | {
            "seed": 652000 + i,
            "drive": new_pairs[i // 3][0],
            "frequency": new_pairs[i // 3][1],
        }
        for i, r in enumerate(original["confirmation"])
    ]
    source = Path(__file__).resolve()
    R.original.dump(
        out / "protocol.json",
        {
            "source_sha256": {str(source.relative_to(R.ROOT)): R.digest(source)},
            "primary_deployment_sha256": R.digest(primary / "deployment_lock.json"),
            "train": original["train"],
            "select": original["select"],
            "calibrate": cal_rows,
            "development": dev_rows,
            "confirmation": final_rows,
            "scenarios": SCENARIOS,
            "limits": LIMITS,
            "selection": "Among frozen-threshold gap policies with <=5 uncredited on development, select highest hits, then fewer uncredited, then shorter hold. If none passes, select fewest uncredited.",
            "calibration": "Noise-specific and gap-specific thresholds assume a known sensor mode. Each uses independent calibration trajectories to target <=4 uncredited.",
        },
    )
    models = load_models(primary)
    frozen = float(R.as_json(primary / "calibration_lock.json")["thresholds"][ARM])
    selection = [
        row
        for i, scenario in enumerate(SCENARIOS[:3])
        for row in R.build(original["select"][i::3], scenario, norm, q)
    ]
    model, learning, size = fit_rows(original["train"], selection, norm, q)
    torch.save(model.state_dict(), out / "mixed.pt")
    del selection
    print("Mixed training complete", len(learning), size, flush=True)

    dev_data, dev_scores = predictions(
        R.build(dev_rows, "gap", norm, q, verify=True), models, model
    )
    gap_dev = archive_scores(out, "development_gap", dev_data, dev_scores, {}, frozen)
    good = [
        n
        for n in LIMITS
        if gap_dev[f"frozen_hold{n}"]["uncredited_per_100_periods"] <= 5
    ]

    def rank(n):
        m = gap_dev[f"frozen_hold{n}"]
        return (m["hits"] if good else 0, -m["uncredited"], -n)

    limit = max(good or LIMITS, key=rank)
    print("Selected missing-reading hold", limit, flush=True)
    policies = {}
    for scenario in SCENARIOS:
        data, scores = predictions(R.build(cal_rows, scenario, norm, q), models, model)
        hold = limit if scenario == "gap" else 0
        policies[scenario] = {
            "fixed_policy": ("frozen", frozen, hold),
            "frozen_recalibrated": (
                "frozen",
                select_threshold(data, scores["frozen"], hold),
                hold,
            ),
            "single_recalibrated": (
                "one_fit",
                select_threshold(data, scores["one_fit"], hold),
                hold,
            ),
            "mixed_recalibrated": (
                "mixed",
                select_threshold(data, scores["mixed"], hold),
                hold,
            ),
            "physics_recalibrated": (
                "adaptive",
                select_threshold(data, scores["adaptive"], hold),
                hold,
            ),
        }
    R.original.dump(
        out / "lock.json",
        {
            "protocol_sha256": R.digest(out / "protocol.json"),
            "weights_sha256": R.digest(out / "mixed.pt"),
            "development_sha256": R.digest(out / "development_gap.npz"),
            "selected_gap_hold": limit,
            "thresholds": {
                scenario: limits_for(value) for scenario, value in policies.items()
            },
        },
    )
    results = {"fit_windows": size, "learning": learning, "development_gap": gap_dev}
    for scenario in SCENARIOS:
        records = R.build(final_rows, scenario, norm, q, verify=True)
        data, scores = predictions(records, models, model)
        results[scenario] = archive_scores(
            out, scenario, data, scores, policies[scenario], frozen
        )
        R.original.dump(out / "results.json", results)
        print(
            "Follow-up",
            scenario,
            {
                k: (p["hits"], p["events"], round(p["uncredited_per_100_periods"], 3))
                for k, p in results[scenario].items()
            },
            flush=True,
        )
    R.original.dump(
        out / "completed.json",
        {
            "result_sha256": R.digest(out / "results.json"),
            "archive_sha256": {p.name: R.digest(p) for p in out.glob("*.npz")},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.primary, args.out)
