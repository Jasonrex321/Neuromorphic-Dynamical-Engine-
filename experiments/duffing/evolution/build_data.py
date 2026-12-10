"""Build isolated Duffing feature records with high-accuracy switch labels."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np

HERE = Path(__file__).resolve().parent
RELEASE = Path(os.environ.get("DUFFING_RELEASE_ROOT", HERE / "release"))
SOURCE = RELEASE / "DuffingPairedWarning"
sys.path[:0] = [str(SOURCE), str(SOURCE / "upgrade_study")]

import features as F
import forecast_integrators as native

OUT = HERE / "evidence"
CACHE = HERE / "data"
ARCHIVE = SOURCE / "runs" / "upgrade_first_entry_v1"
LOCK = json.loads((ARCHIVE / "lock.json").read_text())
NORM = LOCK["normalization"]
CENTER, SCALE = NORM["center"], NORM["scale"]
PRIOR = np.array(NORM["mean"]), np.array(NORM["covariance"])


def design():
    original = F.design(False)
    specs = {
        "train": original["train"],
        "select": original["select"],
        "calibrate": original["calibrate"],
        "test": [],
    }
    fresh = [
        (.181, .281, 1.137), (.218, .327, 1.257), (.190, .331, 1.173),
        (.225, .273, 1.231), (.204, .308, 1.197), (.241, .315, 1.155),
        (.193, .232, 1.246), (.213, .285, 1.355),
    ]
    for ix, config in enumerate(fresh):
        specs["test"].append(dict(id=f"fresh_{ix}", config=config, n=36, seed=827030 + ix))
    specs["train_shift"] = [dict(row, id=f"augment_{ix}", seed=827100+ix, n=12)
                            for ix, row in enumerate(original["train"])]
    specs["select_shift"] = [dict(row, id=f"select_shift_{ix}", seed=827150+ix)
                             for ix, row in enumerate(original["select"])]
    specs["noise"] = specs["test"]
    specs["bias"] = specs["test"]
    specs["drift"] = specs["test"]
    specs["flip"] = [
        dict(id=f"flip_{ix}", config=(.20, .26, 1.28310033976 + offset),
             n=28, seed=827250+ix)
        for ix, offset in enumerate((-.002, -.0005, .0005, .002))
    ]
    return specs


def build_row(row, mode, raw):
    initial, truth, noise, check = raw
    config = np.array(row["config"])
    reported = config.copy()
    noise_fraction = .10
    if mode in ("train_shift", "select_shift", "noise"):
        noise_fraction = .25
    if mode in ("train_shift", "select_shift", "bias", "drift"):
        reported[0] *= 1.05 if mode != "drift" else 1.
    clean = truth[..., 0]
    observed = clean + noise_fraction * SCALE * noise
    history, well, valid, phase = F.study.observations(observed, initial[:, 2], CENTER, SCALE)
    context = (reported - F.study.NOMINAL) / F.study.SPREAD
    history = np.concatenate((history, np.broadcast_to(context, (*history.shape[:-1], 3))), axis=-1)
    core = F.base.well_history(clean)
    switches = np.where((core[:, 1:] != core[:, :-1]) & (core[:, :-1] != 0), core[:, 1:], 0)
    switch = np.pad(switches, ((0, 0), (1, 0)))
    leads, labels = F.study.study.timing.timing_labels(dict(well=well, available=valid, switch=switch))
    readings = observed[:, F.HISTORY][valid]
    angles, sides = phase[valid], well[valid]
    values = {key: [] for key in ("central", "cheb", "direct", "physics64", "margin")}
    for start in range(0, len(angles), 512):
        sl = slice(start, start + 512)
        angle, side = angles[sl], sides[sl]
        mean, cov = F.D.posterior(readings[sl], angle, reported, .10 * SCALE, PRIOR)
        args = (mean, cov, angle, side, reported)
        central, cheb = native.forecast(*args)
        _, direct = native.forecast(*args, chebyshev=False)
        _, d64 = native.forecast(*args, F.NODES64, chebyshev=False)
        features = dict(central=central * (-side[:, None]) / SCALE, cheb=F.collapse(cheb),
                        direct=F.collapse(direct), physics64=d64[:, 3:16].sum(1),
                        margin=np.min(np.abs(-central * side[:, None] - F.base.CORE), axis=1))
        for key, value in features.items():
            values[key].append(value.astype(np.float32))
    return dict(history=history[valid].astype(np.float32), available=valid, leads=leads,
                labels=labels, switch=switch, observed=observed, phase=phase, well=well,
                state=truth, reported=np.broadcast_to(reported, (len(well), 3)).copy(),
                actual=np.broadcast_to(config, (len(well), 3)).copy(),
                groups=np.full(len(well), row["id"]), **{k: np.concatenate(v) for k, v in values.items()}), check


def main():
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    specs = design()
    (OUT / "protocol.json").write_text(json.dumps(specs, indent=2))
    checks, shared = {}, {}
    for mode, rows in specs.items():
        merged, checks[mode] = [], {}
        for row in rows:
            cached = shared.get(row["id"])
            if cached is None or mode == "drift":
                cached = F.generate(row, check=mode in ("test", "drift", "flip"), drift=mode == "drift")
                if mode != "drift":
                    shared[row["id"]] = cached
            values, checks[mode][row["id"]] = build_row(row, mode, cached)
            merged.append(values)
            print(mode, row["id"], len(values["history"]), flush=True)
        np.savez_compressed(CACHE / f"{mode}.npz", **{key: np.concatenate([v[key] for v in merged]) for key in merged[0]})
        (OUT / "truth_checks.json").write_text(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()

