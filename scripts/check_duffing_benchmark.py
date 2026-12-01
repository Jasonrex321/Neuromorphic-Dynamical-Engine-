"""Check the stored Phase 2 evidence and reproduce the headline clean scores."""

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
PHASE1 = ROOT / "Phase_0_Reading_Pack" / "Phase1_Review"
BENCHMARK = PHASE1 / "phase2_reservoir"
ENGINE = ROOT / "DuffingNumIntegrate" / "engine" / "DuffingReference"
RUN = BENCHMARK / "runs" / "primary"
THRESHOLD = 0.4


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_digest(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def switch(future, start):
    direction = math.copysign(1, start)
    return any(position * direction <= -THRESHOLD for position in future)


def check_windows(windows, trajectories):
    by_key = {(window["id"], window["origin"]): window for window in windows}
    if len(by_key) != len(windows):
        raise ValueError("Duplicate forecast origin")
    for trajectory in trajectories:
        position = trajectory["position"]
        for origin in range(256, 1281, 256):
            if abs(position[origin]) < THRESHOLD:
                continue
            row = by_key.pop((trajectory["id"], origin))
            history = position[origin - 240:origin + 1:16]
            future = position[origin + 16:origin + 257:16]
            if (row["history"], row["future"], row["event"]) != (
                history, future, switch(future, position[origin])
            ):
                raise ValueError(f"Window differs from reference: {row['id']} at {origin}")
    if by_key:
        raise ValueError("Unexpected forecast origins")


def score(windows, positions):
    misses, false_alarms, squared_errors = (defaultdict(list) for _ in range(3))
    for window, future in zip(windows, positions, strict=True):
        trajectory = window["id"]
        if len(future) != 16:
            raise ValueError("A forecast must contain 16 future positions")
        valid = all(value is not None and math.isfinite(value) for value in future)
        rates = misses if window["event"] else false_alarms
        rates[trajectory].append(
            not valid or switch(future, window["history"][-1]) != window["event"]
        )
        if valid:
            squared_errors[trajectory].append(mean(
                (value - reference) ** 2
                for value, reference in zip(future, window["future"], strict=True)
            ))
    error = (mean(map(mean, misses.values())) + mean(map(mean, false_alarms.values()))) / 2
    rmse = math.sqrt(mean(map(mean, squared_errors.values())))
    return error, rmse


def main():
    results = load(RUN / "results.json")
    dataset = load(RUN / "dataset.json")
    lock = load(RUN / "lock.json")
    for name in ("lock", "dataset", "verification", "predictions"):
        check_digest(RUN / f"{name}.json", results[f"{name}_sha256"])
    for partition, record in dataset["partitions"].items():
        check_digest(RUN / f"{partition}.json", record["sha256"])
        if "physics_sha256" in record:
            check_digest(RUN / f"{partition}-physics.json", record["physics_sha256"])
    check_digest(RUN / "models.jls", lock["models_sha256"])
    check_digest(RUN / "reference.json", lock["reference_sha256"])
    for name, digest in lock["source"].items():
        if name == "phase1/feature_fixture":
            path = PHASE1 / "activation_rollout" / "fresh_trajectories.json"
        elif name.startswith("solver/"):
            path = ENGINE / name.removeprefix("solver/").replace("\\", "/")
        else:
            path = BENCHMARK / name
        check_digest(path, digest)

    saved = load(RUN / "predictions.json")
    windows = saved["windows"]
    trajectories = load(RUN / "test.json")
    check_windows(windows, trajectories)
    positives = [row for row in windows if row["event"]]
    coverage = {
        "switch_trajectories": len({row["id"] for row in positives}),
        "stay_trajectories": len({row["id"] for row in windows if not row["event"]}),
        "left_to_right": sum(row["history"][-1] < 0 for row in positives),
        "right_to_left": sum(row["history"][-1] > 0 for row in positives),
        "windows": len(windows),
    }
    if coverage != results["coverage"]:
        raise ValueError("Stored coverage differs from reference counts")
    print(f"{len(trajectories)} test trajectories • {len(windows)} windows • {len(positives)} switch windows")

    by_model = defaultdict(list)
    for forecast in saved["predictions"]:
        by_model[forecast["name"]].append(score(windows, forecast["position"]))
    for name, scores in by_model.items():
        error, rmse = map(mean, zip(*scores, strict=True))
        reference = results["means"][name]
        if any(not math.isclose(value, reference[key], abs_tol=1e-12)
               for key, value in (("balanced_error", error), ("rmse", rmse))):
            raise ValueError(f"Stored summary differs from recomputed scores: {name}")
        print(f"{name:18}  switch error {error:6.2%}  position RMSE {rmse:.4f}")
    print("Verified locked artifacts, source hashes, and clean headline scores.")


if __name__ == "__main__":
    main()
