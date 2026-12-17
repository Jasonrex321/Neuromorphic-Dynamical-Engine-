"""GRU scaling study: does more training data, a bigger network or longer training change the
GRU versus Direct Physics comparison, and does the answer differ between in-well and chaotic
settings, inside and outside the GRU's training range?

Stages (each resumes from what is already on disk; see README.md for the design):
  estimate   time the data build and one training epoch per network size, print a projection
  data       simulate the training pools and the development splits (no test data)
  lr         learning-rate sweep, the same three values for every network size, on development data
  train      every run of the plan (data ladder, training range arms, training length arm)
  freeze     choose each run's alert rule on development data, choose the physics variant,
             write protocol.json. Stops: a person reads the protocol before the test.
  test       --confirm <sha256 of protocol.json>: simulate the test trajectories and score once
  analyze    paired, two-level bootstrap (seeds and trajectories); writes results.json

Paths: SCALING_OUT (results, checkpoints, logs; put this on Google Drive) and SCALING_CACHE
(simulated data; local disk is fine, it is rebuilt from seeds after a disconnect).
"""
import argparse
import datetime
import hashlib
import json
import multiprocessing as mp
import os
import platform
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
EVO = HERE.parent
sys.path[:0] = [str(EVO), str(EVO / "scaled-search"), str(EVO / "extended-study"), str(HERE)]

import warnings

import numpy as np
import torch
from scipy.stats import qmc

warnings.filterwarnings("ignore", message="The balance properties")

import data as D                                   # extended-study/data.py: build() with every setting exposed
from build_data import F                           # reference solver and features (release code)
from search import Config, Model                   # scaled-search GRU, the network of the extended study
from search_gru import inputs, labels, metric, score, unpack

OUT = Path(os.environ.get("SCALING_OUT", HERE / "out"))
CACHE = Path(os.environ.get("SCALING_CACHE", HERE / "cache"))
SMOKE = os.environ.get("SCALING_SMOKE") == "1"

# ------------------------------------------------------------------ plan
CAP = 4.                                           # uncredited alerts per 100 drive periods, as in earlier tests
GAPS = tuple(round(.025 * i, 3) for i in range(21))
PERSISTENCE = tuple(range(1, 13))
BOXES = (.9, 1.4, 2.)
MAX_SETTINGS, PER = 1408, 32                       # largest pool: 1408 settings x 32 trajectories = 45,056
DATA = {"N704": (88, 8), "N2816": (88, 32), "N11264": (352, 32), "N45056": (1408, 32)}
# the extended study's selected network (37 units, 13 readings, direct forecast inputs), and two larger ones
BASE = Config(width=37, history=13, features="direct", head=3, layers=1, batch=512, dropout=.155898,
              log_lr=-2.61266, log_wd=-3.933285, log_positive_weight=-.279929)
# batch grows with size so the larger networks keep the GPU busy; the learning-rate sweep is per size
SIZES = {"S": dict(width=37, layers=1, batch=512), "M": dict(width=128, layers=2, batch=1024),
         "L": dict(width=384, layers=3, batch=2048)}
LR_GRID = (-3.1, -2.6, -2.1)
SEEDS = (970001, 970002, 970003, 970004, 970005)
EPOCHS, PATIENCE = 40, 10
PHYSICS = ("physics16_est10", "physics64_est10", "physics16_est17", "physics64_est17")

if SMOKE:
    MAX_SETTINGS, PER = 4, 4
    DATA = {"N8": (2, 4), "N16": (4, 4)}
    SIZES = {"S": dict(width=8, layers=1, batch=512), "M": dict(width=16, layers=2, batch=512)}
    LR_GRID, SEEDS, EPOCHS, PATIENCE = (-2.6,), (1, 2), 2, 2


def plan():
    """name -> run spec. Ladder: data x size in the 0.9 box. Range: 1.4 and 2.0 boxes. Length: epochs."""
    big, mid = list(DATA)[-1], list(DATA)[-2]
    runs = {}
    for d in DATA:
        for s in SIZES:
            runs[f"ladder_{s}_{d}"] = dict(arm="ladder", size=s, data=d, box=.9, epochs=EPOCHS, patience=PATIENCE)
    msize = "M" if "M" in SIZES else list(SIZES)[-1]
    for b in BOXES[1:]:
        for d in (mid, big):
            runs[f"range_{msize}_{d}_box{b}"] = dict(arm="range", size=msize, data=d, box=b, epochs=EPOCHS,
                                                     patience=PATIENCE)
    lsize = list(SIZES)[-1]
    for e, pat in ((max(EPOCHS // 4, 1), None), (3 * EPOCHS, None)):
        runs[f"length_{lsize}_{big}_E{e}"] = dict(arm="length", size=lsize, data=big, box=.9, epochs=e, patience=pat)
    return runs


# ------------------------------------------------------------------ trajectories
def sobol(n, half, seed):
    return qmc.scale(qmc.Sobol(3, scramble=True, seed=seed).random(n), [-half] * 3, [half] * 3)


def train_rows(box):
    k = BOXES.index(box)
    pts = sobol(MAX_SETTINGS, box, 961000 + k)
    return [dict(id=f"box{box}_{i}", config=D.to_config(p), n=PER, seed=9610000 + 10000 * k + i)
            for i, p in enumerate(pts)]


def dev_rows():
    n_set, n = (2, 4) if SMOKE else (24, 48)
    out = {}
    for j, name in enumerate(("calibrate", "select")):
        out[name] = [dict(id=f"dev_{name}_{i}", config=D.to_config(p), n=n, seed=962000 + 100 * j + i)
                     for i, p in enumerate(sobol(n_set, .9, 962900 + j))]
    return out


def test_rows():
    spec = json.loads((HERE / "test_settings.json").read_text())
    n_cell, n_fair = (4, 4) if SMOKE else (400, 320)
    rows = []
    for c, (cell, info) in enumerate(spec["cells"].items()):
        for j, s in enumerate(info["settings"][:1 if SMOKE else None]):
            rows.append(dict(id=f"{cell}_{j}", cell=cell, config=s["config"], n=n_cell, seed=963000 + 100 * c + j))
    fair = [(.172, .291, 1.216), (.233, .340, 1.109), (.198, .251, 1.274), (.223, .304, 1.313), (.184, .222, 1.197),
            (.203, .285, 1.377), (.238, .287, 1.187), (.188, .345, 1.145), (.213, .293, 1.153)]
    fair_cell = ["fair_chaotic", "fair_chaotic", "fair_in_well", "fair_in_well", "fair_in_well", "fair_in_well",
                 "fair_chaotic", "fair_chaotic", "fair_cross_well"]
    for i, (cfg, cell) in enumerate(zip(fair[:1 if SMOKE else None], fair_cell)):
        rows.append(dict(id=f"fair_{i}", cell=cell, config=list(cfg), n=n_fair, seed=963500 + i))
    return rows


# ------------------------------------------------------------------ simulation and features
def tuned_physics():
    """The physics-tuning study's frozen Direct Physics (colleague branch), if its code is present."""
    path = EVO / "physics-tuning"
    if not (path / "physics.py").exists():
        return None
    sys.path.insert(0, str(path))
    import physics as P
    knobs = json.loads((path / "protocol.json").read_text())["physics"]["knobs"]
    return P, P.Knobs(**knobs), hashlib.sha256((path / "protocol.json").read_bytes()).hexdigest()


TRAIN_KEYS = ("history", "central", "direct", "available", "leads", "labels", "switch")


def _build(args):
    row, kind = args
    target = CACHE / kind / f"{row['id']}.npz"
    if target.exists():
        return row["id"], None
    raw = F.generate(row, check=True)
    if kind == "train":
        rec = D.build(row, raw, node_powers=())
        rec = {k: rec[k] for k in TRAIN_KEYS}
    else:
        rec = D.build(row, raw, est_sd=.10, node_powers=(4, 6))
        alt = D.build(row, raw, est_sd=.175, node_powers=(4, 6))
        for p in (16, 64):
            rec[f"physics{p}_est10"] = rec.pop(f"physics{p}")
            rec[f"physics{p}_est17"] = alt[f"physics{p}"]
        tp = tuned_physics()
        if tp is not None:
            P, knobs, _ = tp
            sys.path.insert(0, str(EVO / "physics-tuning"))
            import inputs as I
            rec["physics_tuned"] = P.score(I.make(row, raw), knobs).astype(np.float32)
    tmp = target.with_suffix(".tmp.npz")
    np.savez(tmp, **rec)
    tmp.rename(target)
    return row["id"], raw[-1]


def build_all(rows, kind, workers):
    (CACHE / kind).mkdir(parents=True, exist_ok=True)
    todo = [(r, kind) for r in rows if not (CACHE / kind / f"{r['id']}.npz").exists()]
    if not todo:
        return
    start, checks = time.time(), {}
    with mp.get_context("spawn").Pool(workers) as pool:
        for i, (rid, check) in enumerate(pool.imap_unordered(_build, todo, chunksize=1)):
            checks[rid] = check
            if (i + 1) % 50 == 0 or i + 1 == len(todo):
                print(f"{kind}: {i + 1}/{len(todo)} rows, {time.time() - start:.0f} s", flush=True)
    log = OUT / f"truth_checks_{kind}.jsonl"
    with log.open("a") as f:
        for rid, c in checks.items():
            f.write(json.dumps(dict(id=rid, **(c or {}))) + "\n")


def load_rows(rows, kind, keep=None):
    """Concatenate shards; keep: trajectories per row (first m)."""
    parts = []
    for r in rows:
        with np.load(CACHE / kind / f"{r['id']}.npz") as f:
            rec = dict(f)
        if keep is not None and keep < r["n"]:
            mask = np.arange(r["n"]) < keep
            rec = D.subset(rec, mask)
        rec["groups"] = np.full(len(rec["available"]), r["id"])
        parts.append(rec)
    return D.merge(parts)


# ------------------------------------------------------------------ training on the GPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def config_for(size, log_lr):
    return replace(BASE, **SIZES[size], log_lr=log_lr)


def tensors(record, cfg):
    x, extra = inputs(record, cfg.features)
    return x[:, -cfg.history:].contiguous(), extra, labels(record, cfg.head)


def fit(cfg, train, dev_select, seed, epochs, patience, ckpt):
    """scaled-search fit() on the GPU, with a resumable state file. Same loss, optimizer and best-epoch rule."""
    torch.manual_seed(seed)
    x, e, y = (t.to(DEVICE) for t in tensors(train, cfg))
    vx, ve, vy = (t.to(DEVICE) for t in tensors(dev_select, cfg))
    model = Model(cfg).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=10 ** cfg.log_lr, weight_decay=10 ** cfg.log_wd)
    weights = torch.ones(cfg.head, device=DEVICE)
    weights[1] = 10 ** cfg.log_positive_weight
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    order = torch.Generator(device="cpu").manual_seed(seed)
    state = dict(epoch=0, best=np.inf, best_epoch=0, trace=[], best_state=None)
    if ckpt.exists():
        saved = torch.load(ckpt, map_location=DEVICE, weights_only=False)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        order.set_state(saved["order"])
        torch.set_rng_state(saved["torch_rng"])
        state = saved["state"]
    start = time.time()
    while state["epoch"] < epochs:
        if patience is not None and state["epoch"] - state["best_epoch"] >= patience:
            break
        model.train()
        total = 0.
        for ids in torch.randperm(len(x), generator=order).split(cfg.batch):
            ids = ids.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x[ids], e[ids]), y[ids])
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(ids)
        model.eval()
        with torch.inference_mode():
            val = sum(float(torch.nn.functional.cross_entropy(model(a, b), c, reduction="sum"))
                      for a, b, c in zip(vx.split(8192), ve.split(8192), vy.split(8192))) / len(vy)
        state["epoch"] += 1
        state["trace"].append([total / len(x), val])
        if not np.isfinite(val):
            break
        if val < state["best"]:
            state.update(best=val, best_epoch=state["epoch"],
                         best_state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        tmp = ckpt.with_suffix(".tmp")
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), order=order.get_state(),
                        torch_rng=torch.get_rng_state(), state=state), tmp)
        tmp.replace(ckpt)
    if state["best_state"] is not None:
        model.load_state_dict(state["best_state"])
    model.eval()
    return model, dict(seed=seed, best_val=float(state["best"]), best_epoch=state["best_epoch"],
                       epochs_run=state["epoch"], seconds_this_session=time.time() - start, trace=state["trace"])


def probability(model, record):
    cfg = model.cfg
    x, e, _ = tensors(record, cfg)
    parts = []
    with torch.inference_mode():
        for a, b in zip(x.split(16384), e.split(16384)):
            parts.append(model(a.to(DEVICE), b.to(DEVICE)).softmax(1)[:, 1].double().cpu().numpy())
    flat = np.concatenate(parts)
    return unpack(flat, record) if np.isfinite(flat).all() else None


def load_model(cfg, path):
    model = Model(cfg)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(DEVICE).eval()


# ------------------------------------------------------------------ alert rules (same family and budget for every score)
def calibrate(p, record, gap, persistence, cap=CAP):
    values = p[record["available"]]
    grid = np.r_[np.unique(np.quantile(values, np.r_[np.linspace(0, .9, 24), np.linspace(.9, 1, 81)])), np.inf]
    best = (-1, 0, 0.)
    for t in grid:
        counts, _ = score(p, record, t, gap, persistence)
        hits, _, false, _, exposure, _ = counts.sum(0)
        if 1600 * false <= cap * exposure and (hits, -false, t) > best:
            best = int(hits), -int(false), float(t)
    return best[2]


def choose_rule(p_cal, p_sel, dev):
    """Threshold on dev calibrate at the cap; gap and persistence by dev select recall (ties: fewer uncredited)."""
    best = None
    for gap in GAPS:
        for pers in PERSISTENCE:
            t = calibrate(p_cal, dev["calibrate"], gap, pers)
            m = metric(*score(p_sel, dev["select"], t, gap, pers))
            key = (m["recall"] or 0, -m["uncredited_per100"])
            if best is None or key > best[0]:
                best = key, dict(threshold=t if np.isfinite(t) else "inf", gap=gap, persistence=pers,
                                 dev_select={k: m[k] for k in ("hits", "events", "recall", "uncredited_per100",
                                                               "median_lead")})
    return best[1]


def _rule_job(args):
    name, p_cal, p_sel = args
    return name, choose_rule(p_cal, p_sel, DEV_GLOBAL)


DEV_GLOBAL = None


def _rule_init(dev):
    global DEV_GLOBAL
    DEV_GLOBAL = dev


# ------------------------------------------------------------------ stages
def dev_data():
    rows = dev_rows()
    return {k: load_rows(v, "dev") for k, v in rows.items()}


def train_record(box, data_key):
    n_settings, per = DATA[data_key]
    return load_rows(train_rows(box)[:n_settings], "train", keep=per)


def run_one(name, spec, cfg, dev, seed, cache):
    folder = OUT / "runs" / name
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / f"seed{seed}.pt"
    probs = folder / f"seed{seed}_dev.npz"
    if final.exists() and probs.exists():
        return
    key = (spec["box"], spec["data"])
    if cache.get("key") != key:
        cache.clear()
        cache.update(key=key, train=train_record(*key))
    model, info = fit(cfg, cache["train"], dev["select"], seed, spec["epochs"], spec["patience"],
                      folder / f"seed{seed}_state.pt")
    p = {k: probability(model, dev[k]) for k in ("calibrate", "select")}
    if any(v is None for v in p.values()):
        info["failed"] = "non-finite probabilities"
    else:
        np.savez(probs, **p)
    torch.save(model.state_dict(), final)
    info.update(name=name, spec=spec, cfg=asdict(cfg), train_trajectories=int(len(cache["train"]["available"])),
                train_origins=int(len(cache["train"]["history"])), device=str(DEVICE),
                sha256=hashlib.sha256(final.read_bytes()).hexdigest())
    (folder / f"seed{seed}.json").write_text(json.dumps(info) + "\n")
    print(f"{name} seed {seed}: best epoch {info['best_epoch']}/{info['epochs_run']}, "
          f"val {info['best_val']:.4f}, {info['seconds_this_session']:.0f} s", flush=True)


def dev_objective(p, dev):
    return choose_rule(p["calibrate"], p["select"], dev)["dev_select"]["recall"] or 0.


def stage_lr(dev):
    """Same three learning rates for every size, one seed, at the second-largest data size; pick by dev recall."""
    out_path = OUT / "lr_choice.json"
    if out_path.exists():
        return json.loads(out_path.read_text())
    d = list(DATA)[-2]
    cache, choice = {}, {}
    for size in SIZES:
        scores = {}
        for lr in LR_GRID:
            name = f"lr_{size}_{d}_{lr}"
            spec = dict(arm="lr", size=size, data=d, box=.9, epochs=EPOCHS, patience=PATIENCE)
            run_one(name, spec, config_for(size, lr), dev, SEEDS[0], cache)
            with np.load(OUT / "runs" / name / f"seed{SEEDS[0]}_dev.npz") as f:
                scores[lr] = dev_objective(dict(f), dev)
        choice[size] = dict(log_lr=max(scores, key=scores.get), dev_recall=scores)
        print("lr", size, choice[size], flush=True)
    out_path.write_text(json.dumps(choice, indent=1) + "\n")
    return choice


def stage_train(dev, lr, sizes):
    cache = {}
    runs = sorted(plan().items(), key=lambda kv: (kv[1]["box"], DATA[kv[1]["data"]]))   # reuse loaded data
    for name, spec in runs:
        if spec["size"] not in sizes:
            continue
        cfg = config_for(spec["size"], lr[spec["size"]]["log_lr"])
        for seed in SEEDS:
            run_one(name, spec, cfg, dev, seed, cache)


def stage_freeze(dev, lr, workers):
    if (OUT / "protocol.json").exists():
        raise SystemExit("protocol.json exists; the freeze is done once")
    runs = plan()
    jobs = []
    for name in runs:
        for seed in SEEDS:
            with np.load(OUT / "runs" / name / f"seed{seed}_dev.npz") as f:
                p = dict(f)
            jobs.append((f"{name}/seed{seed}", p["calibrate"], p["select"]))
        ens = [dict(np.load(OUT / "runs" / name / f"seed{s}_dev.npz")) for s in SEEDS]
        jobs.append((f"{name}/ensemble", *(np.mean([e[k] for e in ens], axis=0) for k in ("calibrate", "select"))))
    variants = [v for v in PHYSICS + ("physics_tuned",) if v in dev["calibrate"]]
    for v in variants:
        jobs.append((f"physics/{v}", unpack(dev["calibrate"][v], dev["calibrate"]),
                     unpack(dev["select"][v], dev["select"])))
    with mp.get_context("fork").Pool(workers, initializer=_rule_init, initargs=(dev,)) as pool:
        rules = dict(pool.imap_unordered(_rule_job, jobs))
    seed_mean = {n: float(np.mean([rules[f"{n}/seed{s}"]["dev_select"]["recall"] for s in SEEDS])) for n in runs}
    box09 = [n for n in runs if runs[n]["box"] == .9]
    best_gru = max(box09, key=seed_mean.get)
    best_phys = max(variants, key=lambda v: rules[f"physics/{v}"]["dev_select"]["recall"])
    base = f"ladder_{list(SIZES)[0]}_{list(DATA)[0]}"
    msize = "M" if "M" in SIZES else list(SIZES)[-1]
    big = list(DATA)[-1]
    narrow, wide = f"ladder_{msize}_{big}", f"range_{msize}_{big}_box{BOXES[-1]}"
    checkpoints = {f"{n}/seed{s}": json.loads((OUT / "runs" / n / f"seed{s}.json").read_text())["sha256"]
                   for n in runs for s in SEEDS}
    tp = tuned_physics()
    protocol = dict(
        frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        question=("Does scaling the GRU (training data, network size, training length, training range) change its "
                  "difference from Direct Physics in timely recall and uncredited alerts, and does that difference "
                  "depend on the long-run regime or on extrapolation outside the training range?"),
        cap_uncredited_per_100_periods=CAP,
        rule_family="start/stop: threshold, gap (21 values), persistence (1-12); threshold at the cap on dev calibrate",
        plan=runs, sizes=SIZES, data=DATA, boxes=BOXES, seeds=SEEDS, lr_choice=lr, base_config=asdict(BASE),
        physics_variants=variants, physics_tuned_protocol_sha256=tp[2] if tp else None,
        chosen=dict(best_gru=best_gru, best_gru_rule="per seed", best_physics=best_phys, base_gru=base,
                    narrow_range=narrow, wide_range=wide),
        dev_seed_mean_recall=seed_mean, rules=rules, checkpoints_sha256=checkpoints,
        test_rows=test_rows(),
        primary=[
            dict(id="H1_scaling", contrast=f"interior cells pooled: D({best_gru}) - D({base})",
                 meaning="change in the GRU-minus-physics recall gap from the baseline network to the dev-chosen scaled one"),
            dict(id="H2_regime", contrast=f"D({best_gru}, interior_in_well) - D({best_gru}, interior_chaotic)",
                 meaning="regime effect inside the training range"),
            dict(id="H3_range", contrast=f"D({wide}, exterior_in_well) - D({narrow}, exterior_in_well)",
                 meaning="does training over the wider range remove an out-of-range in-well deficit"),
        ],
        estimand=("D(run, cells) = mean over the run's seeds of [GRU recall - physics recall] in percentage points, "
                  "each seed with its own frozen rule; physics = best_physics with its frozen rule. "
                  "The same contrasts are also reported for uncredited alerts per 100 drive periods."),
        interval=("Two-level paired bootstrap, 10,000 draws, seed 20261217: trajectories resampled within each "
                  "test setting (shared by all methods), seeds resampled within each run. Primary intervals are "
                  "98.33 percent (Bonferroni for three); a contrast is called only if its interval excludes 0. "
                  "An interval that contains 0 is reported as no clear difference, not as equivalence."),
        exploratory=["Scaling curves of D per cell and size", "Five-seed ensembles", "Fairness-test settings with new seeds",
                     "Matched alert rate diagnostic per cell (threshold swept on test data)", "Median leads"],
        limits=["Simulated data only; nominal sensor noise only",
                "Test settings were chosen by dynamics only (regimes.py), before any training",
                "Interior in-well and interior chaotic settings lie in different corners of the 0.8 box, so H2 "
                "also contains a location difference inside the range",
                "Physics does not learn from data; its tuning is a choice among fixed variants on the same dev data"],
        source_sha256={n: hashlib.sha256((HERE / n).read_bytes()).hexdigest()
                       for n in ("study.py", "regimes.py", "test_settings.json")},
        versions=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__))
    path = OUT / "protocol.json"
    path.write_text(json.dumps(protocol, indent=1) + "\n")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"frozen: best GRU {best_gru}, best physics {best_phys}\nprotocol.json sha256 {sha}\n"
          "Stop here. Read protocol.json, then run the test stage with --confirm <sha256>.", flush=True)


def stage_test(confirm, workers):
    path = OUT / "protocol.json"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if confirm != sha:
        raise SystemExit("--confirm does not match the SHA-256 of protocol.json")
    if (OUT / "test_counts.npz").exists():
        raise SystemExit("test_counts.npz exists; the test runs once")
    protocol = json.loads(path.read_text())
    for n, s in protocol["source_sha256"].items():
        if hashlib.sha256((HERE / n).read_bytes()).hexdigest() != s:
            raise SystemExit(f"{n} changed after the freeze")
    rows = protocol["test_rows"]
    build_all(rows, "test", workers)
    rec = load_rows(rows, "test")
    cell = np.concatenate([[r["cell"]] * r["n"] for r in rows])
    counts, leads = {}, {}

    def add(key, p, rule):
        t = float(rule["threshold"]) if rule["threshold"] != "inf" else np.inf
        c, l = score(p, rec, t, rule["gap"], rule["persistence"])
        counts[key], leads[key] = c, l

    for name in protocol["plan"]:
        cfg = Config(**json.loads((OUT / "runs" / name / f"seed{protocol['seeds'][0]}.json").read_text())["cfg"])
        members = []
        for s in protocol["seeds"]:
            f = OUT / "runs" / name / f"seed{s}.pt"
            assert hashlib.sha256(f.read_bytes()).hexdigest() == protocol["checkpoints_sha256"][f"{name}/seed{s}"]
            p = probability(load_model(cfg, f), rec)
            members.append(p)
            add(f"{name}/seed{s}", p, protocol["rules"][f"{name}/seed{s}"])
        add(f"{name}/ensemble", np.mean(members, axis=0), protocol["rules"][f"{name}/ensemble"])
        print("scored", name, flush=True)
    for v in protocol["physics_variants"]:
        add(f"physics/{v}", unpack(rec[v], rec), protocol["rules"][f"physics/{v}"])
    np.savez_compressed(OUT / "test_counts.npz", groups=rec["groups"], cell=cell,
                        **{f"counts::{k}": v for k, v in counts.items()},
                        **{f"leads::{k}": v for k, v in leads.items()})
    print("test scored; run the analyze stage", flush=True)


# ------------------------------------------------------------------ analysis
def stage_analyze():
    protocol = json.loads((OUT / "protocol.json").read_text())
    with np.load(OUT / "test_counts.npz") as f:
        z = dict(f)
    groups, cell = z["groups"], z["cell"]
    C = {k.split("::", 1)[1]: v for k, v in z.items() if k.startswith("counts::")}
    seeds = protocol["seeds"]
    ch = protocol["chosen"]
    phys_key = f"physics/{ch['best_physics']}"
    B = 400 if SMOKE else 10000
    rng = np.random.default_rng(20261217)
    settings = list(np.unique(groups))
    members = [np.flatnonzero(groups == g) for g in settings]
    draws = [rng.choice(i, (B, len(i))) for i in members]          # shared by every method: paired
    seed_draws = rng.integers(len(seeds), size=(B, len(seeds)))
    setting_cell = np.array([cell[i[0]] for i in members])

    def per_setting(c):
        """(B, settings, 6) bootstrap sums and (settings, 6) observed sums."""
        boot = np.stack([c[d].sum(1) for d in draws], axis=1)
        obs = np.stack([c[i].sum(0) for i in members])
        return boot, obs

    cache = {}

    def sums(key):
        if key not in cache:
            cache[key] = per_setting(C[key])
        return cache[key]

    def rates(s):
        return 100 * s[..., 0] / np.maximum(s[..., 1], 1), 1600 * s[..., 2] / np.maximum(s[..., 4], 1)

    def D_(name, cells):
        """Observed and bootstrap D: mean over seeds of GRU minus physics, recall pp and uncredited/100."""
        m = np.isin(setting_cell, cells)
        pb, po = sums(phys_key)
        pr_o, pu_o = rates(po[m].sum(0))
        pr_b, pu_b = rates(pb[:, m].sum(1))
        go = np.stack([sums(f"{name}/seed{s}")[1][m].sum(0) for s in seeds])          # (seeds, 6)
        gb = np.stack([sums(f"{name}/seed{s}")[0][:, m].sum(1) for s in seeds])       # (seeds, B, 6)
        gb = gb[seed_draws.T, np.arange(B)[None, :]]                                  # resample seeds
        gr_o, gu_o = rates(go)
        gr_b, gu_b = rates(gb)
        return (float(gr_o.mean() - pr_o), float(gu_o.mean() - pu_o)), (gr_b.mean(0) - pr_b, gu_b.mean(0) - pu_b)

    def summary(point, boot, level):
        lo = (100 - level) / 2
        return dict(point=point, interval=np.percentile(boot, [lo, 100 - lo]).tolist(), level=level)

    interior = ["interior_in_well", "interior_chaotic"]
    contrasts = {
        "H1_scaling": ((ch["best_gru"], interior), (ch["base_gru"], interior)),
        "H2_regime": ((ch["best_gru"], ["interior_in_well"]), (ch["best_gru"], ["interior_chaotic"])),
        "H3_range": ((ch["wide_range"], ["exterior_in_well"]), (ch["narrow_range"], ["exterior_in_well"])),
    }
    out = dict(protocol_sha256=hashlib.sha256((OUT / "protocol.json").read_bytes()).hexdigest(),
               physics=ch["best_physics"], primary={}, gaps={}, absolute={})
    for hid, (a, b) in contrasts.items():
        (ra, ua), (rab, uab) = D_(*a)
        (rb, ub), (rbb, ubb) = D_(*b)
        out["primary"][hid] = dict(left=a, right=b, recall_pp=summary(ra - rb, rab - rbb, 98.33),
                                   uncredited_per100=summary(ua - ub, uab - ubb, 98.33),
                                   left_gap=[ra, ua], right_gap=[rb, ub])
    cells = sorted(set(setting_cell))
    groups_of = {c: [c] for c in cells} | {"interior": [c for c in cells if c.startswith("interior")],
                                           "exterior": [c for c in cells if c.startswith("exterior")]}
    for name in protocol["plan"]:
        out["gaps"][name] = {}
        for g, cs in groups_of.items():
            (r, u), (rb, ub) = D_(name, cs)
            out["gaps"][name][g] = dict(recall_pp=summary(r, rb, 95), uncredited_per100=summary(u, ub, 95))
        cache = {k: v for k, v in cache.items() if k == phys_key}
    for key, c in C.items():
        out["absolute"][key] = {}
        for g, cs in groups_of.items():
            m = np.isin(cell, cs)
            r, u = rates(c[m].sum(0))
            out["absolute"][key][g] = dict(recall=float(r), uncredited_per100=float(u),
                                           hits=int(c[m, 0].sum()), events=int(c[m, 1].sum()))
    (OUT / "results.json").write_text(json.dumps(out, indent=1) + "\n")
    for hid, v in out["primary"].items():
        print(hid, "recall pp", round(v["recall_pp"]["point"], 2), np.round(v["recall_pp"]["interval"], 2),
              "| uncredited/100", round(v["uncredited_per100"]["point"], 2),
              np.round(v["uncredited_per100"]["interval"], 2), flush=True)


# ------------------------------------------------------------------ compute estimate
def stage_estimate(workers):
    rows = [dict(r, n=8) for r in train_rows(.9)[:max(2, workers)]]
    per_traj = {}
    with mp.get_context("spawn").Pool(workers) as pool:
        list(pool.imap_unordered(_time_build, [(rows[0], "dev")] * workers))   # compile in every worker first
        for kind in ("train", "dev"):
            t = time.time()
            list(pool.imap_unordered(_time_build, [(r, kind) for r in rows]))
            per_traj[kind] = (time.time() - t) / (8 * len(rows))    # wall seconds per trajectory, all workers busy
    n_train = sum(len(train_rows(b)) * PER for b in BOXES)
    n_dev = sum(r["n"] for v in dev_rows().values() for r in v)
    n_test = sum(r["n"] for r in test_rows())
    data_h = (n_train * per_traj["train"] + n_dev * per_traj["dev"]) / 3600
    test_h = n_test * per_traj["dev"] / 3600
    # one epoch per size on synthetic tensors of the right shape
    epoch_s = {}
    for size in SIZES:
        cfg = config_for(size, -2.6)
        n = 200_000
        x = torch.randn(n, cfg.history, 8, device=DEVICE)
        e = torch.randn(n, 19, device=DEVICE)
        y = torch.randint(0, 3, (n,), device=DEVICE)
        model = Model(cfg).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        for rep in range(2):
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            t = time.time()
            for ids in torch.randperm(n, device=DEVICE).split(cfg.batch):
                opt.zero_grad(set_to_none=True)
                torch.nn.functional.cross_entropy(model(x[ids], e[ids]), y[ids]).backward()
                opt.step()
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
        epoch_s[size] = (time.time() - t) / n                 # seconds per training origin per epoch
    origins = {k: v[0] * v[1] * 128 for k, v in DATA.items()}   # about 128 forecast origins per trajectory
    by_arm = {}
    for name, spec in plan().items():
        h = len(SEEDS) * spec["epochs"] * origins[spec["data"]] * epoch_s[spec["size"]] * (.6 if spec["patience"] else 1)
        key = f'{spec["arm"]}_{spec["size"]}'
        by_arm[key] = by_arm.get(key, 0.) + h / 3600
    for s in SIZES:
        by_arm[f"lr_{s}"] = len(LR_GRID) * EPOCHS * origins[list(DATA)[-2]] * epoch_s[s] * .6 / 3600
    total = sum(by_arm.values()) * 3600
    lr_runs = 0.
    print(json.dumps(dict(device=str(DEVICE), gpu=torch.cuda.get_device_name() if DEVICE.type == "cuda" else None,
                          cpus=os.cpu_count(), workers=workers,
                          trajectories=dict(train=n_train, dev=n_dev, test=n_test),
                          seconds_per_trajectory_wall=per_traj, data_hours=round(data_h, 2),
                          test_data_hours=round(test_h, 2), seconds_per_origin_epoch=epoch_s,
                          train_hours=round((total + lr_runs) / 3600, 2),
                          train_hours_by_arm={k: round(v, 2) for k, v in by_arm.items()},
                          note="training assumes early stopping ends the patience runs at about 60% of the epoch cap"),
                     indent=1))


def _time_build(args):
    row, kind = args
    raw = F.generate(row, check=True)
    if kind == "train":
        D.build(row, raw, node_powers=())
    else:
        D.build(row, raw, est_sd=.10, node_powers=(4, 6))
        D.build(row, raw, est_sd=.175, node_powers=(4, 6))
        tp = tuned_physics()
        if tp is not None:
            sys.path.insert(0, str(EVO / "physics-tuning"))
            import inputs as I
            tp[0].score(I.make(row, raw), tp[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("estimate", "data", "lr", "train", "freeze", "test", "analyze"))
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--confirm", default="")
    ap.add_argument("--sizes", default=",".join(SIZES), help="train only these network sizes, e.g. S,M")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    if a.stage == "estimate":
        return stage_estimate(a.workers)
    if a.stage == "data":
        build_all([r for v in dev_rows().values() for r in v], "dev", a.workers)
        for box in BOXES:
            n = max(DATA[d][0] for d in DATA) if box == .9 else max(DATA[spec["data"]][0] for spec in plan().values()
                                                                     if spec["box"] == box)
            build_all(train_rows(box)[:n], "train", a.workers)
        return
    if a.stage == "test":
        return stage_test(a.confirm, a.workers)
    if a.stage == "analyze":
        return stage_analyze()
    torch.backends.cudnn.benchmark = True
    dev = dev_data()
    lr = stage_lr(dev)
    if a.stage == "train":
        stage_train(dev, lr, a.sizes.split(","))
    if a.stage == "freeze":
        stage_freeze(dev, lr, a.workers)


if __name__ == "__main__":
    main()
