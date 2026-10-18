"""Schema-v1 verification and qualified-window reader (NumPy + h5py only).

This reader returns raw, unnormalized features. Fit any normalization on training
cases only. A successful file verification is not scientific dataset acceptance;
the release manifest and ACCEPTED.json carry that decision.
"""
from __future__ import annotations

import argparse
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np


def text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def digest(dataset):
    if dataset.dtype.kind in "OSU":
        values = dataset.asstr()[...].tolist()
        payload = json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode()
    elif dataset.dtype.kind == "f":
        payload = np.asarray(dataset[...], dtype="<f8").tobytes(order="C")
    elif dataset.dtype.kind in "iu":
        payload = np.asarray(dataset[...], dtype="<i8").tobytes(order="C")
    else:
        raise ValueError(f"Unsupported schema dtype at {dataset.name}: {dataset.dtype}")
    return hashlib.sha256(payload).hexdigest()


def _verify_trajectory(group):
    n = len(group["time"])
    for name in ("position", "velocity"):
        if len(group[name]) != n:
            raise ValueError(f"Length mismatch: {group.name}/{name}")
    if text(group.attrs["case_id"]) == "":
        raise ValueError("Missing case identity")
    if len(group["parameters"]) != len(group["parameter_names"]):
        raise ValueError("Physical parameter/name mismatch")
    high_precision = group["time"].dtype.kind in "OSU"
    if high_precision:
        times = [Decimal(s) for s in group["time"].asstr()[...]]
        if int(group.attrs["precision_bits"]) < 128:
            raise ValueError("Missing BigFloat precision metadata")
        finite = all(Decimal(s).is_finite() for name in ("time", "position", "velocity")
                     for s in group[name].asstr()[...])
    else:
        times = group["time"][...]
        finite = all(np.isfinite(group[name][...]).all() for name in ("time", "position", "velocity"))
    if text(group.attrs["solver_status"]) == "PASS":
        if not finite or not all(a < b for a, b in zip(times, times[1:])):
            raise ValueError(f"Invalid successful output at {group.name}")
    if "forcing_cos" in group:
        if len(group["forcing_cos"]) != n or len(group["forcing_sin"]) != n:
            raise ValueError("Forcing feature length mismatch")
    return n


def verify_file(path):
    checked = 0
    trajectories = 0
    windows = 0
    with h5py.File(path, "r") as file:
        if int(file.attrs["schema_version"]) != 1 or int(file.attrs["index_base"]) != 0:
            raise ValueError("Unsupported schema or index convention")
        if text(file.attrs["units"]) != "nondimensional":
            raise ValueError("Unexpected units")

        def visit(_name, obj):
            nonlocal checked, trajectories
            if isinstance(obj, h5py.Dataset):
                if obj.ndim != 1:
                    raise ValueError(f"Schema requires one-dimensional datasets: {obj.name}")
                if digest(obj) != text(obj.attrs["sha256"]):
                    raise ValueError(f"Checksum mismatch: {obj.name}")
                checked += 1
            elif {"time", "position", "velocity"} <= set(obj.keys()):
                _verify_trajectory(obj)
                trajectories += 1

        file.visititems(visit)
        if text(file.attrs["kind"]) == "paired_training_windows":
            ids = file["windows/case_id"].asstr()[...]
            origins = file["windows/origin"][...]
            splits = file["windows/split"].asstr()[...]
            if not len(ids) == len(origins) == len(splits):
                raise ValueError("Window table length mismatch")
            history, forecast = int(file.attrs["history"]), int(file.attrs["forecast"])
            seen = set()
            for case_id, origin, split in zip(ids, origins, splits):
                group = file[f"trajectories/{case_id}"]
                if split != text(group.attrs["split"]):
                    raise ValueError("Split assignment mismatch")
                if origin < history - 1 or origin + forecast >= len(group["time"]):
                    raise ValueError("Window crosses the qualified prefix")
                key = (case_id, int(origin))
                if key in seen:
                    raise ValueError("Duplicate window")
                seen.add(key)
            windows = len(ids)
            if windows:
                example = load_window(path, ids[0], int(origins[0]), diagnostic=True)
                if example["history"].shape != (history, 3) or example["target"].shape != (forecast, 1):
                    raise ValueError("Julia/Python feature layout mismatch")
    return {"status": "PASS", "file": str(Path(path).name), "datasets_checked": checked,
            "trajectory_groups": trajectories, "windows": windows,
            "python_version": sys.version, "numpy_version": np.__version__,
            "h5py_version": h5py.__version__}


def require_accepted_release(path):
    """Bind a training file to its accepted manifest and exact content hash."""
    path = Path(path).resolve()
    marker_path, manifest_path = path.parent / "ACCEPTED.json", path.parent / "manifest.json"
    if not marker_path.is_file() or not manifest_path.is_file():
        raise ValueError("Dataset is not an accepted release; diagnostic access must be explicit")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    with manifest_path.open("rb") as stream:
        manifest_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if marker.get("status") != "PASS" or marker.get("manifest_sha256") != manifest_sha:
        raise ValueError("Acceptance marker does not match the release manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if any(manifest.get(key) != "PASS" for key in ("software", "numerical", "dataset")):
        raise ValueError("Release gates have not all passed")
    matches = [file for file in manifest.get("files", []) if file.get("path") == path.name]
    if len(matches) != 1:
        raise ValueError("Training file is not uniquely listed in the accepted release")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if matches[0].get("sha256") != actual:
        raise ValueError("Training file differs from the accepted release")
    return manifest


def load_window(path, case_id, origin, *, diagnostic=False):
    """Return only a listed, qualified window; never expose velocity as a feature."""
    if not diagnostic:
        require_accepted_release(path)
    with h5py.File(path, "r") as file:
        if text(file.attrs["kind"]) != "paired_training_windows":
            raise ValueError("Use a paired training export")
        ids = file["windows/case_id"].asstr()[...]
        origins = file["windows/origin"][...]
        matches = np.flatnonzero((ids == case_id) & (origins == origin))
        if len(matches) != 1:
            raise ValueError("Requested case/origin is not a unique qualified window")
        history, forecast = int(file.attrs["history"]), int(file.attrs["forecast"])
        group = file[f"trajectories/{case_id}"]
        start = origin - history + 1
        observed = slice(start, origin + 1)
        future = slice(origin + 1, origin + forecast + 1)
        features = np.column_stack([group[name][observed] for name in
                                    ("position", "forcing_cos", "forcing_sin")])
        known_future = np.column_stack([group[name][future] for name in ("forcing_cos", "forcing_sin")])
        return {"history": features, "target": group["position"][future][:, None],
                "future_phase": known_future, "case_id": case_id,
                "origin": origin, "split": text(group.attrs["split"]),
                "preset": text(file.attrs["preset"]), "solver": text(file.attrs["solver"])}


class TrainingDataset:
    """Verify once, then serve immutable NumPy windows and copied batches from RAM.

    Default access is training-only. Explicitly select validation/test for
    evaluation. This adapter performs no normalization, noise, or dtype change.
    """
    def __init__(self, path, *, split="train", diagnostic=False):
        if split not in ("train", "validation", "test", None):
            raise ValueError("Unknown split")
        self.manifest = None if diagnostic else require_accepted_release(path)
        self.features, self.families = {}, {}
        with h5py.File(path, "r") as file:
            if int(file.attrs["schema_version"]) != 1 or text(file.attrs["kind"]) != "paired_training_windows":
                raise ValueError("Use a supported paired training export")
            self.history, self.forecast = int(file.attrs["history"]), int(file.attrs["forecast"])
            self.preset, self.solver = text(file.attrs["preset"]), text(file.attrs["solver"])
            ids, origins = file["windows/case_id"].asstr()[...], file["windows/origin"][...]
            splits = file["windows/split"].asstr()[...]
            self.windows = [(str(case), int(origin), str(label)) for case, origin, label
                in zip(ids, origins, splits) if split is None or label == split]
            if len({(case, origin) for case, origin, _ in self.windows}) != len(self.windows):
                raise ValueError("Duplicate training window")
            for case in {case for case, _, _ in self.windows}:
                group = file[f"trajectories/{case}"]
                array = np.column_stack([group[name][...] for name in ("position", "forcing_cos", "forcing_sin")])
                array.flags.writeable = False
                self.features[case] = array
                self.families[case] = text(group.attrs["family"])
                for _, origin, label in (w for w in self.windows if w[0] == case):
                    if label != text(group.attrs["split"]) or origin < self.history - 1 or origin + self.forecast >= len(array):
                        raise ValueError("Window split/boundary mismatch")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        case, origin, split = self.windows[index]
        values = self.features[case]
        future = slice(origin + 1, origin + self.forecast + 1)
        return dict(history=values[origin - self.history + 1:origin + 1], target=values[future, :1],
            future_phase=values[future, 1:], case_id=case, origin=origin, split=split,
            family=self.families[case], preset=self.preset, solver=self.solver)

    def batch(self, indices):
        examples = [self[index] for index in indices]
        if not examples:
            raise ValueError("A batch needs at least one window")
        return dict(history=np.stack([e["history"] for e in examples]),
            target=np.stack([e["target"] for e in examples]),
            future_phase=np.stack([e["future_phase"] for e in examples]),
            metadata=[{key: value for key, value in e.items() if key not in ("history", "target", "future_phase")}
                for e in examples])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify_file(args.path), sort_keys=True))


if __name__ == "__main__":
    main()
