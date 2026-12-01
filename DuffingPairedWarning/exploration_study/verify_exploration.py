"""Independently reconstruct the warning record from archived scores."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_hash(path, expected):
    if hash_file(path) != expected:
        raise ValueError(f"Integrity check failed for {path}")


def labels_from_entries(well, entries):
    leads = np.zeros_like(well, dtype=int)
    origins = np.arange(16, 144)
    for i, (seen, entry) in enumerate(zip(well, entries, strict=True)):
        for direction in (-1, 1):
            event_ticks = np.flatnonzero(entry == direction)
            if event_ticks.size:
                cols = np.flatnonzero(seen == -direction)
                after = np.searchsorted(event_ticks, origins[cols], side="right")
                valid = after < event_ticks.size
                delta = event_ticks[after[valid]] - origins[cols[valid]]
                leads[i, cols[valid]] = np.where(delta <= 16, delta, 0)
    return leads


def replay(score, valid, entries, leads, threshold):
    counts, warning_leads = [], []
    for p, v, event, lead in zip(score, valid, entries, leads, strict=True):
        active = False
        hits, uncredited, alerts = 0, 0, 0
        credited = set()
        for j, (risk, available) in enumerate(zip(p, v, strict=True), start=16):
            alarm = bool(available and np.isfinite(risk) and risk >= threshold)
            if alarm and not active:
                alerts += 1
                delta = int(lead[j - 16])
                when = j + delta
                if 4 <= delta <= 16 and when not in credited:
                    credited.add(when)
                    if 32 <= when < 148:
                        hits += 1
                        warning_leads.append(delta)
                else:
                    uncredited += 1
            active = alarm
        counts.append(
            [hits, np.count_nonzero(event[32:148]), uncredited, alerts, 128, v.sum()]
        )
    return np.array(counts, dtype=int), warning_leads


def verify_scores(path, expected, thresholds):
    with np.load(path, allow_pickle=False) as saved:
        valid, well, entries = (saved[key] for key in ("available", "well", "switch"))
        leads = labels_from_entries(well, entries)
        np.testing.assert_array_equal(leads, saved["leads"])
        np.testing.assert_array_equal(
            np.where(leads == 0, 2, (leads >= 4).astype(int)), saved["labels"]
        )
        assert {key[6:] for key in saved.files if key.startswith("score_")} == set(
            expected
        )
        for key, result in expected.items():
            score = saved[f"score_{key}"]
            np.testing.assert_array_equal(np.isfinite(score), valid)
            assert np.all((score[valid] >= 0) & (score[valid] <= 1))
            counts, lead = replay(score, valid, entries, leads, float(thresholds[key]))
            np.testing.assert_array_equal(counts, saved[f"count_{key}"])
            hits, events, uncredited, alerts, ticks, avail = counts.sum(0)
            assert [hits, events, uncredited, alerts] == [
                result[name] for name in ("hits", "events", "uncredited", "alerts")
            ]
            assert result["median_lead"] == (np.median(lead) if lead else None)
            np.testing.assert_allclose(
                [
                    hits / events if events else 0,
                    1600 * uncredited / ticks,
                    avail / ticks,
                ],
                [
                    result["recall"] if events else 0,
                    result["uncredited_per_100_periods"],
                    result["availability"],
                ],
                rtol=0,
                atol=1e-12,
            )


def check_layout(manifest):
    split_names = ("train", "select", "calibration", "development", "confirmation")
    for key in split_names:
        rows = manifest[key]
        assert len({r["seed"] for r in rows}) == len(rows)
    for i, key in enumerate(split_names):
        rows = manifest[key]
        for later in split_names[i + 1 :]:
            other = manifest[later]
            assert {r["seed"] for r in rows}.isdisjoint(r["seed"] for r in other)
            assert {(r["drive"], r["frequency"]) for r in rows}.isdisjoint(
                (r["drive"], r["frequency"]) for r in other
            )
    for a, b in zip(manifest["flip_cross"], manifest["flip_sham"], strict=True):
        assert (a["count"], a["seed"]) == (b["count"], b["seed"])


def verify(run, root):
    protocol = read(run / "protocol.json")
    calibration = read(run / "calibration_lock.json")
    deployment = read(run / "deployment_lock.json")
    completed = read(run / "completed.json")
    results = read(run / "results.json")
    verify_hash(run / "protocol.json", calibration["protocol_sha256"])
    verify_hash(run / "calibration_lock.json", deployment["calibration_lock_sha256"])
    verify_hash(run / "development.npz", deployment["development_counts_sha256"])
    verify_hash(run / "results.json", completed["result_sha256"])
    historical = root / "runs/hidden_damping_v2"
    verify_hash(historical / "lock.json", protocol["historical_lock_sha256"])
    verify_hash(
        historical / "protocol.json", read(historical / "lock.json")["protocol_sha256"]
    )
    for source in (protocol, read(historical / "protocol.json")):
        for name, checksum in source["source_sha256"].items():
            verify_hash(root / name, checksum)
    for weights in calibration["weights"].values():
        for name, checksum in weights.items():
            verify_hash(run / name, checksum)
    check_layout(protocol["seed_manifest"])
    for result in calibration["calibration"].values():
        assert result["uncredited_per_100_periods"] <= protocol["calibration_alert_cap"]
    cap = protocol["holdout_alert_cap"]
    candidates = {
        k: v
        for k, v in results["development"]["arms"].items()
        if k not in ("fixed", "current_damping_oracle")
        and v["uncredited_per_100_periods"] <= cap
    }
    choice = max(
        candidates, key=lambda k: (candidates[k]["hits"], -candidates[k]["uncredited"])
    )
    assert choice == results["choice"] == deployment["arm"] == completed["chosen"]
    for name, result in results.items():
        if isinstance(result, dict) and "arms" in result:
            verify_scores(
                run / f"{name}.npz", result["arms"], calibration["thresholds"]
            )
            print(f"{name}: all {len(result['arms'])} arms reproduced")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    verify(args.run, Path(__file__).resolve().parents[1])
