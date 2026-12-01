"""Check hashes and independently replay the three follow-up studies."""

import argparse
from pathlib import Path

import numpy as np

from verify_exploration import (
    labels_from_entries,
    read,
    verify_hash,
    verify_scores,
)


def start_ticks(valid, probability, threshold, limit):
    last_alarm, remaining = False, 0
    for tick in range(len(valid)):
        if not valid[tick]:
            if remaining == 0:
                last_alarm = False
            remaining = max(0, remaining - 1)
            continue
        alarm = probability[tick] >= threshold
        if alarm and not last_alarm:
            yield tick
        last_alarm, remaining = alarm, limit


def reconstruct(data, values, threshold, limit):
    array = np.zeros((len(values), 6), dtype=int)
    valid = data["available"]
    truth = data["switch"]
    leads = labels_from_entries(data["well"], truth)
    np.testing.assert_array_equal(leads, data["leads"])
    array[:, 1] = np.count_nonzero(truth[:, 32:148], axis=1)
    array[:, 4] = 128
    array[:, 5] = valid.sum(1)
    for i, scores in enumerate(values):
        targets = []
        for tick in start_ticks(valid[i], scores, threshold, limit):
            array[i, 3] += 1
            lead = leads[i, tick]
            event = tick + 16 + lead
            if 4 <= lead <= 16 and event not in targets:
                targets.append(event)
                array[i, 0] += 32 <= event < 148
            else:
                array[i, 2] += 1
    return array


def metadata(run, root):
    doc, lock = (read(run / f"{name}.json") for name in ("protocol", "lock"))
    completed = read(run / "completed.json")
    verify_hash(run / "protocol.json", lock["protocol_sha256"])
    verify_hash(run / "results.json", completed["result_sha256"])
    for name, sha in doc["source_sha256"].items():
        verify_hash(root / name, sha)
    return doc, lock, completed, read(run / "results.json")


def disjoint(a, b):
    assert {r["seed"] for r in a}.isdisjoint(r["seed"] for r in b)
    assert {(r["drive"], r["frequency"]) for r in a}.isdisjoint(
        (r["drive"], r["frequency"]) for r in b
    )


def verify_robustness(run, root, primary):
    doc, lock, completed, results = metadata(run, root)
    verify_hash(primary / "deployment_lock.json", doc["primary_deployment_sha256"])
    verify_hash(run / "mixed.pt", lock["weights_sha256"])
    verify_hash(run / "development_gap.npz", lock["development_sha256"])
    for key in ("train", "select", "calibrate", "development"):
        disjoint(doc[key], doc["confirmation"])
    for name, sha in completed["archive_sha256"].items():
        verify_hash(run / name, sha)
    base = float(
        read(primary / "calibration_lock.json")["thresholds"]["physics_features"]
    )
    for scenario in ("development_gap", *doc["scenarios"]):
        choices = {
            f"frozen_hold{limit}": {
                "model": "frozen",
                "threshold": base,
                "missing_limit": limit,
            }
            for limit in doc["limits"]
        } | lock["thresholds"].get(scenario, {})
        with np.load(run / f"{scenario}.npz", allow_pickle=False) as data:
            for key, choice in choices.items():
                a = reconstruct(
                    data,
                    data[f"score_{choice['model']}"],
                    float(choice["threshold"]),
                    choice["missing_limit"],
                )
                np.testing.assert_array_equal(a, data[f"count_{key}"])
                total = a.sum(0)
                expected = results[scenario][key]
                assert [total[0], total[1], total[2], total[3]] == [
                    expected[k] for k in ("hits", "events", "uncredited", "alerts")
                ]
    print("Measurement robustness, including missing-reading holds, reproduced")


def verify_transfer(run, root, primary):
    doc, lock, completed, results = metadata(run, root)
    verify_hash(primary / "calibration_lock.json", doc["primary_lock_sha256"])
    verify_hash(run / "development.npz", lock["development_sha256"])
    verify_hash(run / "confirmation.npz", completed["confirmation_sha256"])
    for key in ("train", "select", "calibration", "development"):
        disjoint(doc["splits"][key], doc["splits"]["confirmation"])
    for weight, sha in lock["weights_sha256"].items():
        verify_hash(run / weight, sha)
    for key in ("development", "confirmation"):
        verify_scores(run / f"{key}.npz", results[key], lock["thresholds"])
    assert results["choice"] == lock["choice"]
    print("Coupled-system follow-up reproduced")


def verify_timestamps(run, root, primary):
    doc, lock, completed, results = metadata(run, root)
    verify_hash(primary / "calibration_lock.json", doc["base_lock_sha256"])
    verify_hash(run / "confirmation.npz", completed["confirmation_sha256"])
    disjoint(doc["calibration"], doc["confirmation"])
    verify_scores(run / "confirmation.npz", results, lock["thresholds"])
    print("Timestamp follow-up reproduced")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    primary = args.runs / "exploration_v1"
    verify_robustness(args.runs / "exploration_robustness_v1", source, primary)
    verify_transfer(args.runs / "exploration_transfer_v1", source, primary)
    verify_timestamps(args.runs / "exploration_timestamp_v1", source, primary)
    record = read(primary / "reference_replay.json")
    verify_hash(primary / "ordinary.npz", record["ordinary_archive_sha256"])
    verify_hash(
        Path(__file__).with_name("replay_reference.py"), record["replay_source_sha256"]
    )
    assert record["warning_episodes_equal"]
    print("Compiled reference replay linked to the audited results")
