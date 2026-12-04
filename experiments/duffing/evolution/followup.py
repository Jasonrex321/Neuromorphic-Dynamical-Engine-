"""Repeat the saved alert rule and sensor noise tests."""

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import torch

from build_data import F, OUT, PRIOR, SCALE, native
from noise_policy import combine
from observer_study import observer
from search_gru import archived_models, metric, policy_prediction, probability, score, unpack


def sensor_noise(record):
    """Estimate sensor noise from current and earlier readings."""
    third_difference = np.abs(np.diff(record["observed"], n=3, axis=1))
    medians = np.stack([
        np.median(third_difference[:, max(0, tick - 32):tick - 2], axis=1)
        for tick in F.base.MONITOR
    ], axis=1)
    return medians / (0.67448975 * np.sqrt(20) * SCALE)


def smooth(values, method):
    """Calculate a mean or median from current and earlier scores."""
    if method == "raw":
        return values
    if method in ("median3", "mean3", "mean5"):
        count = 5 if method == "mean5" else 3
        padded = np.pad(values, ((0, 0), (count - 1, 0)), constant_values=np.nan)
        windows = sliding_window_view(padded, count, axis=1)
        available = np.isfinite(values)
        result = values.copy()
        reducer = np.nanmedian if method == "median3" else np.nanmean
        result[available] = reducer(windows[available], axis=-1)
        return result
    weight = float(method.removeprefix("ema"))
    result = values.copy()
    for tick in range(1, result.shape[1]):
        previous = result[:, tick - 1]
        current = values[:, tick]
        result[:, tick] = np.where(
            np.isfinite(previous), weight * current + (1 - weight) * previous, current
        )
    return result


def readout(models, record, feature):
    return np.mean([probability(model, record, feature, 3) for model in models], axis=0)


def warning_metrics(values, record, threshold, gap, persistence):
    args = values, record, threshold, gap, persistence
    totals = metric(*score(*args))
    totals["cap_settings"] = sum(
        metric(*score(*args, record["groups"] == group))["uncredited_per100"] <= 5
        for group in np.unique(record["groups"])
    )
    return totals


def forecast_with_noise(record, models, policy, mode, supplied_noise):
    """Run the same alert rule with a different estimate of measurement noise."""
    available = record["available"]
    data = dict(record)
    data["central"] = np.empty_like(record["central"])
    data["cheb"] = np.empty_like(record["cheb"])
    margin = np.empty_like(record["margin"])
    ordinal = np.full(available.shape, -1, dtype=int)
    ordinal[available] = np.arange(available.sum())
    noise_proxy = sensor_noise(record)
    levels = np.array([.10, .14, .18, .22, .26, .30, .34])

    for group in np.unique(record["groups"]):
        rows = np.flatnonzero(record["groups"] == group)
        subset, columns = np.where(available[rows])
        row = rows[subset]
        config = record["reported"][rows[0]]
        readings = record["observed"][row[:, None], F.HISTORY[columns]]
        phase = record["phase"][row, columns]
        well = record["well"][row, columns]
        if mode == "proxy":
            estimates = noise_proxy[row, columns]
            nearest = np.abs(estimates[:, None] - levels).argmin(axis=1)
            groups = [(np.flatnonzero(nearest == idx), level) for idx, level in enumerate(levels)]
        else:
            level = supplied_noise if mode == "oracle" else .10
            groups = [(np.arange(len(phase)), level)]

        for indices, level in groups:
            for start in range(0, len(indices), 512):
                idx = indices[start:start + 512]
                angle = phase[idx]
                initial_phase = angle - 15 * F.D.ANGLE_STEP
                mean, covariance, _ = observer(
                    readings[idx], initial_phase, config, level * SCALE, *PRIOR
                )
                central, histogram = native.forecast(mean, covariance, angle, well[idx], config)
                location = ordinal[row[idx], columns[idx]]
                signed = -central * well[idx, None]
                data["central"][location] = signed / SCALE
                data["cheb"][location] = F.collapse(histogram)
                margin[location] = np.min(np.abs(signed - F.base.CORE), axis=1)

    simple = readout(models["spf"], data, "spf")
    cheb = readout(models["cheb"], data, "cheb")
    blended, _ = policy_prediction(
        policy["values"][:4], simple, cheb, unpack(margin, record), available
    )
    return blended


def replay_rules(record, models, saved, policy, high_noise):
    """Score the saved alert rules on regenerated trajectories."""
    predictions = {key: readout(model, record, key) for key, model in models.items()}
    estimated = sensor_noise(record)
    results = {}
    for name, config in saved["locked"].items():
        values = smooth(predictions[config["arm"]], config["filter"])
        if config["type"] == "adaptive":
            correction = np.clip((estimated - .125) / .125, 0., 1.5)
            values = values - config["penalty"] * correction
        if config["type"] == "oracle" and high_noise:
            values = values - config["penalty"]
        results[name] = warning_metrics(
            values, record, config["threshold"], config["gap"], config["persistence"]
        )

    selective, _ = policy_prediction(
        policy["values"][:4], predictions["spf"], predictions["cheb"],
        unpack(record["margin"], record), record["available"]
    )
    for name, values in (("previous_selective", selective), ("previous_spf_only", predictions["spf"])):
        results[name] = warning_metrics(
            values, record, policy["threshold"], policy["values"][4], policy["persistence"]
        )
    return results


def compare(expected, actual):
    for name, a in actual.items():
        for key in ("hits", "events", "uncredited", "median_lead", "cap_settings"):
            if a[key] != expected[name][key]:
                raise ValueError(f"{name}: {key} differs from the archived result")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observer", action="store_true", help="Repeat the sensor noise estimator test.")
    parser.add_argument("--output", type=Path, help="Save the repeated results to this file.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    saved = json.loads((OUT / "alert_refinement.json").read_text(encoding="utf-8"))
    observer_results = json.loads((OUT / "sensor_covariance.json").read_text(encoding="utf-8"))
    selection = json.loads((OUT / "frozen_selection.json").read_text(encoding="utf-8"))
    policy = selection["policies"]["conditional_de"]
    models = {
        key: archived_models(arm)
        for key, arm in (("spf", "central_gru"), ("cheb", "cheb_stt_gru"))
    }
    rows = saved["rows"]
    trajectories = {row["id"]: F.generate(row, check=True) for row in rows}
    results = {}
    for mode, level in (("nominal", .10), ("noise", .25)):
        data = combine(rows, mode, trajectories)
        rules = replay_rules(data, models, saved, policy, mode == "noise")
        compare(saved["results"][mode], rules)
        results[mode] = {"alert_rules": rules}
        if args.observer:
            estimates = {}
            for name in ("fixed", "proxy", "oracle"):
                values = forecast_with_noise(data, models, policy, name, level)
                estimates[name] = warning_metrics(
                    values, data, policy["threshold"], policy["values"][4], policy["persistence"]
                )
            compare(observer_results[mode], estimates)
            results[mode]["observer_tests"] = estimates
        print(f"{mode}: replay checks passed.", flush=True)
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

