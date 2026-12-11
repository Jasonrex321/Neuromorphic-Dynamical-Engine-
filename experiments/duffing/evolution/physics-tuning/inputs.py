"""Estimator inputs: the raw readings behind each forecast origin, so Direct Physics can be recomputed.

The extended study saved Direct Physics scores for nine fixed variants. Tuning the state estimator and the
forecasts needs the readings themselves. For each split this module saves, per available forecast origin:
the 16 most recent readings, the drive phase, the current well and the reported damping, drive amplitude and
frequency. It also saves the row arrays used for scoring (availability, leads, labels, switches, groups).

The development splits are rebuilt from the extended study's rows and seeds, so their rows match its records.
The fitting split for the calibration layer and the final test use new seeds. For the final test, the same
simulation also gives the GRU's input features (extended-study data.build).
"""
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
EVO = HERE.parent
sys.path[:0] = [str(EVO), str(EVO / "extended-study")]

import warnings

import numpy as np

warnings.filterwarnings("ignore", message="The balance properties")

import data as D
from build_data import CENTER, SCALE, F

CACHE = Path(os.environ.get("PHYSICS_TUNING_CACHE", HERE / "data"))
ROW_KEYS = ("available", "leads", "labels", "switch", "groups")
DEV_VARIANTS = {"dev_select": {"nominal": dict(noise=.10), "shift": dict(noise=.25, bias=1.05),
                               "high": dict(noise=.25)},
                "dev_calibrate": {"nominal": dict(noise=.10)},
                "dev_out": {"nominal": dict(noise=.10)}}
SPLITS = {"calibrate": "dev_calibrate_nominal", "select": "dev_select_nominal", "shift": "dev_select_shift",
          "high": "dev_select_high", "out": "dev_out_nominal"}
EXTENDED = {"calibrate": "dev_calibrate_nominal_est10", "select": "dev_select_nominal_est10",
            "shift": "dev_select_shift_est10", "high": "dev_select_high_est10", "out": "dev_out_nominal_est10"}


def fit_rows():
    """Rows for fitting the calibration layer: 24 new settings within 0.9 spreads, 16 trajectories each."""
    rows = [dict(config=D.to_config(p), n=16) for p in D.sobol_points(24, -.9, .9, 9461)]
    for i, row in enumerate(rows):
        row.update(id=f"fit_{i}", seed=946000 + i)
    return rows


def make(row, raw, noise=.10, bias=1.):
    """Readings, phase, well and reported settings at each available origin."""
    initial, truth, rnd, _ = raw
    config = np.array(row["config"])
    reported = config.copy()
    reported[0] *= bias
    clean = truth[..., 0]
    observed = clean + noise * SCALE * rnd
    _, well, valid, phase = F.study.observations(observed, initial[:, 2], CENTER, SCALE)
    core = F.base.well_history(clean)
    switches = np.where((core[:, 1:] != core[:, :-1]) & (core[:, :-1] != 0), core[:, 1:], 0)
    switch = np.pad(switches, ((0, 0), (1, 0)))
    leads, labels = F.study.study.timing.timing_labels(dict(well=well, available=valid, switch=switch))
    count = int(valid.sum())
    return dict(readings=observed[:, F.HISTORY][valid], angle=phase[valid], side=well[valid].astype(np.int8),
                reported=np.broadcast_to(reported, (count, 3)).copy(), available=valid, leads=leads,
                labels=labels, switch=switch, groups=np.full(len(well), row["id"]))


def _job(args):
    row, variants, drift, gru = args
    raw = F.generate(row, check=True, drift=drift)
    out = {name: make(row, raw, kw.get("noise", .10), kw.get("bias", 1.)) for name, kw in variants.items()}
    extra = {name: D.build(row, raw, **gru[name]) for name in gru}
    return row["id"], out, extra, raw[-1]


def build(rows, variants, prefix, workers, drift=False, gru=None):
    """Simulate rows once; save {prefix}_{variant}.npz, and {prefix}_{variant}_gru.npz for the GRU features."""
    gru = gru or {}
    CACHE.mkdir(exist_ok=True)
    targets = [CACHE / f"{prefix}_{n}.npz" for n in variants] + [CACHE / f"{prefix}_{n}_gru.npz" for n in gru]
    if all(t.exists() for t in targets):
        return
    with mp.get_context("spawn").Pool(workers) as pool:
        done = {i: (a, b, c) for i, a, b, c in
                pool.imap_unordered(_job, [(r, variants, drift, gru) for r in rows], chunksize=1)}
    for name in variants:
        np.savez(CACHE / f"{prefix}_{name}.npz", **D.merge([done[r["id"]][0][name] for r in rows]))
    for name in gru:
        np.savez(CACHE / f"{prefix}_{name}_gru.npz", **D.merge([done[r["id"]][1][name] for r in rows]))
    (CACHE / f"{prefix}_truth_checks.json").write_text(json.dumps({i: c for i, (*_, c) in done.items()}, indent=1))
    print("built", prefix, list(variants), sum(r["n"] for r in rows), "trajectories", flush=True)


def load(name):
    with np.load(CACHE / f"{name}.npz") as f:
        return dict(f)


def dev():
    return {split: load(name) for split, name in SPLITS.items()}


def check_rows():
    """The rebuilt development rows must match the extended study's records."""
    for split, name in SPLITS.items():
        mine, theirs = load(name), D.load(EXTENDED[split])
        for key in ROW_KEYS:
            np.testing.assert_array_equal(mine[key], theirs[key], err_msg=f"{split}: {key}")
    print("development rows match the extended study", flush=True)


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else os.cpu_count()
    spec = json.loads((EVO / "extended-study" / "pools.json").read_text())
    for prefix, variants in DEV_VARIANTS.items():
        build(spec[prefix], variants, prefix, workers)
    build(fit_rows(), {"nominal": dict(noise=.10)}, "fit", workers)
    check_rows()


if __name__ == "__main__":
    main()
