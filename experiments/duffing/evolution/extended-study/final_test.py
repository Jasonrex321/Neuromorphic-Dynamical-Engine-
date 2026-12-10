"""Generate the final test trajectories and score the frozen rules in protocol.json once."""
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVO = HERE.parent
sys.path[:0] = [str(EVO), str(EVO / "scaled-search"), str(HERE)]

import numba
import numpy as np
import scipy
import torch

import data as D
import search as S
from search_gru import archived_models, metric, score, unpack
from search_gru import probability as archived_probability

torch.set_num_threads(1)
if (HERE / "results.json").exists():
    raise SystemExit("results.json exists; this test is meant to run once")
protocol = json.loads((HERE / "protocol.json").read_text())


def ensemble(cfg, files, root):
    members = []
    for name, digest in files.items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name
        model = S.Model(S.Config(**cfg))
        model.load_state_dict(torch.load(root / name, weights_only=True))
        members.append(model.eval())
    return members


extended = ensemble(protocol["gru"]["cfg"], protocol["gru"]["checkpoints"], HERE)
scaled = ensemble(protocol["scaled_gru"]["cfg"], protocol["scaled_gru"]["checkpoints"], EVO / "scaled-search")
archived = archived_models("central_gru")
nodes, est = protocol["physics"]["nodes"], protocol["physics"]["estimator_sd"]
power = int(np.log2(nodes))
rows = {"in": [r for r in protocol["trajectories"] if not r["id"].startswith("final_out")],
        "out": [r for r in protocol["trajectories"] if r["id"].startswith("final_out")]}
CONDITIONS = {"nominal": dict(noise=.10), "high_noise": dict(noise=.25), "bias": dict(noise=.10, bias=1.05)}
workers = int(sys.argv[1]) if len(sys.argv) > 1 else os.cpu_count()

for part, rs in rows.items():
    variants = {}
    for name, kw in CONDITIONS.items():
        variants[name] = dict(kw, est_sd=.10, node_powers=tuple(sorted({6, power})))
        if est != .10:
            variants[name + "_phys"] = dict(kw, est_sd=est, node_powers=(power,))
    D.build_pool(rs, variants, f"final_{part}", workers)
    drift = {"drift": dict(noise=.10, est_sd=.10, node_powers=tuple(sorted({6, power})))}
    if est != .10:
        drift["drift_phys"] = dict(noise=.10, est_sd=est, node_powers=(power,))
    D.build_pool(rs, drift, f"final_{part}_drift", workers, drift=True)


def load(part, condition, suffix=""):
    prefix = f"final_{part}_drift" if condition == "drift" else f"final_{part}"
    return D.load(f"{prefix}_{condition}{suffix}")


PAIRS = (("extended_gru", "extended_physics"), ("extended_gru", "scaled_gru"), ("extended_gru", "gru_tuned"),
         ("extended_physics", "physics_tuned"), ("scaled_gru", "physics_scaled"), ("gru_tuned", "physics_tuned"))
output = dict(protocol_sha256=hashlib.sha256((HERE / "protocol.json").read_bytes()).hexdigest(),
              versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                            torch=torch.__version__, numba=numba.__version__),
              trajectories={k: sum(r["n"] for r in v) for k, v in rows.items()}, results={})
saved = {}
for condition in ("nominal", "high_noise", "bias", "drift"):
    for part in ("in", "out"):
        rec = load(part, condition)
        phys = load(part, condition, "_phys") if est != .10 else rec
        assert np.array_equal(rec["available"], phys["available"])
        scores = dict(
            extended_gru=np.mean([S.probability(m, rec) for m in extended], axis=0),
            scaled_gru=np.mean([S.probability(m, rec) for m in scaled], axis=0),
            gru=np.mean([archived_probability(m, rec, "spf", 3) for m in archived], axis=0),
            physics=unpack(rec["physics64"], rec).astype(np.float64),
            extended_physics=unpack(phys[f"physics{nodes}"], phys).astype(np.float64))
        groups = rec["groups"]
        counts, table = {}, {}
        for name, rule in protocol["rules"].items():
            args = (scores[rule["score"]], rec, rule["threshold"], rule["gap"], rule["persistence"])
            c, leads = score(*args)
            counts[name] = c
            per = {g: metric(*score(*args, groups == g)) for g in np.unique(groups)}
            table[name] = metric(c, leads) | dict(
                settings_under_cap=sum(m["uncredited_per100"] <= 5 for m in per.values()), settings=per)
        rng = np.random.default_rng(20261211)
        idx = np.concatenate([rng.choice(i, (10000, len(i))).astype(np.int32) for g in np.unique(groups)
                              for i in [np.flatnonzero(groups == g)]], axis=1)

        def paired(a, b):
            A = np.concatenate([counts[a][idx[k:k + 500]].sum(1) for k in range(0, len(idx), 500)])
            B = np.concatenate([counts[b][idx[k:k + 500]].sum(1) for k in range(0, len(idx), 500)])
            d = 100 * (A[:, 0] / A[:, 1] - B[:, 0] / B[:, 1])
            u = 1600 * (A[:, 2] / A[:, 4] - B[:, 2] / B[:, 4])
            sa, sb = counts[a].sum(0), counts[b].sum(0)
            return dict(recall_pp=100 * float(sa[0] / sa[1] - sb[0] / sb[1]), recall_pp_ci=np.quantile(d, [.025, .975]).tolist(),
                        uncredited_per100=float(1600 * (sa[2] / sa[4] - sb[2] / sb[4])),
                        uncredited_per100_ci=np.quantile(u, [.025, .975]).tolist())

        label = f"{condition}/{part}"
        output["results"][label] = dict(metrics=table, paired={f"{a} - {b}": paired(a, b) for a, b in PAIRS})
        saved.update({f"{condition}_{part}_p_{k}": v.astype(np.float32) for k, v in scores.items()})
        saved.update({f"{condition}_{part}_counts_{k}": v for k, v in counts.items()})
        print(label, flush=True)
        for name, m in table.items():
            print(f"  {name:17s} {m['hits']}/{m['events']} recall {100 * m['recall']:.2f}% uncredited/100 "
                  f"{m['uncredited_per100']:.2f} lead {m['median_lead']} under cap {m['settings_under_cap']}/{len(m['settings'])}")
        for k, v in output["results"][label]["paired"].items():
            print(f"  {k:36s} recall {v['recall_pp']:+.2f} {np.round(v['recall_pp_ci'], 2)} "
                  f"alerts {v['uncredited_per100']:+.2f} {np.round(v['uncredited_per100_ci'], 2)}", flush=True)
        (HERE / "results.partial.json").write_text(json.dumps(output, indent=2) + "\n")

(HERE / "results.json").write_text(json.dumps(output, indent=2) + "\n")
(HERE / "results.partial.json").unlink()
np.savez_compressed(HERE / "scores.npz", **saved)
