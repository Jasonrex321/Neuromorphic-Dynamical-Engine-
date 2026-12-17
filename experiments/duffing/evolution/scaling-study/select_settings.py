"""Choose and freeze the scaling study's test settings from their long-run dynamics only.

Run once before any network is trained:  python -B select_settings.py
Writes test_settings.json. The selection uses regimes.py and no warning score.

Cells (normalized coordinates a = (setting - nominal) / spread, max norm |a|):
  interior   |a| <= 0.8   inside every training box of this study
  exterior   1.5 <= |a| <= 1.9   outside the 0.9 and 1.4 boxes, inside the 2.0 box
crossed with the regimes in_well and chaotic. Each cell gets SIX settings that
  - keep their regime label when rerun with twice the substeps, a longer transient,
    twice as many initial states and a new initial-state seed,
  - have at least 0.8 scored switches per trajectory on average,
  - are at least 0.25 (max norm) from every fairness-test setting and from each other.
Within a cell the six are picked by farthest-point sampling from the candidate closest to
the cell's centroid, so they spread over the cell.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import qmc

import regimes as R

HERE = Path(__file__).resolve().parent
FAIR = np.array([(.172, .291, 1.216), (.233, .340, 1.109), (.198, .251, 1.274), (.223, .304, 1.313),
                 (.184, .222, 1.197), (.203, .285, 1.377), (.238, .287, 1.187), (.188, .345, 1.145),
                 (.213, .293, 1.153)])
PER_CELL = 6
CELLS = {"interior": (0., .8), "exterior": (1.5, 1.9)}


def candidates():
    wide = qmc.scale(qmc.Sobol(3, scramble=True, seed=960001).random(2048), [-2] * 3, [2] * 3)
    inner = qmc.scale(qmc.Sobol(3, scramble=True, seed=960003).random(1024), [-.9] * 3, [.9] * 3)
    first = R.screen(R.NOMINAL + R.SPREAD * wide, k=24, seed=960002)
    first += R.screen(R.NOMINAL + R.SPREAD * inner, k=24, seed=960004)
    return first


def main():
    rows = candidates()
    fair_a = (FAIR - R.NOMINAL) / R.SPREAD
    pools = {}
    for loc, (lo, hi) in CELLS.items():
        for regime in ("in_well", "chaotic"):
            pool = [r for r in rows if r["regime"] == regime and lo <= max(map(abs, r["a"])) <= hi
                    and r["record_switches_per_trajectory"] >= .8
                    and np.abs(fair_a - np.array(r["a"])).max(1).min() >= .25]
            pools[(loc, regime)] = pool
    chosen = {}
    for key, pool in pools.items():
        a = np.array([r["a"] for r in pool])
        order = [int(np.argmin(np.abs(a - a.mean(0)).max(1)))]
        picked = []
        tried = set()
        while len(picked) < PER_CELL:
            if len(tried) == len(pool):
                raise SystemExit(f"cell {key}: only {len(picked)} stable settings")
            if not order:
                d = np.min([np.abs(a - a[j]).max(1) for j in picked + list(tried)], axis=0)
                d[list(tried)] = -1
                order = [int(np.argmax(d))]
            j = order.pop()
            tried.add(j)
            if picked and np.abs(a[picked] - a[j]).max(1).min() < .25:
                continue
            check = R.screen([pool[j]["config"]], k=48, seed=960100 + j, sub=16, transient=1000, measure=200)[0]
            if check["regime"] == key[1]:
                picked.append(j)
                pool[j]["recheck"] = {k: check[k] for k in ("regime", "lam_median", "frac_chaotic",
                                                            "late_rate_per_period", "record_switches_per_trajectory")}
        chosen["_".join(key)] = [pool[j] for j in picked]
    out = dict(
        note="Frozen before any network of the scaling study was trained. Chosen from dynamics only (regimes.py).",
        cells={k: dict(pool_size=len(pools[tuple(k.split("_", 1))]), settings=v) for k, v in chosen.items()},
        candidates=dict(total=len(rows), sobol_seeds=[960001, 960003], ic_seeds=[960002, 960004]),
        regimes_sha256=hashlib.sha256((HERE / "regimes.py").read_bytes()).hexdigest())
    (HERE / "test_settings.json").write_text(json.dumps(out, indent=1) + "\n")
    for k, v in chosen.items():
        print(k, "pool", len(pools[tuple(k.split("_", 1))]))
        for r in v:
            print("  ", r["config"], r["a"], round(r["lam_median"], 3), r["record_switches_per_trajectory"])


if __name__ == "__main__":
    main()
