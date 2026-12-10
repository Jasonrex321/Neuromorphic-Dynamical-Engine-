"""Scaled, parallel search for GRU settings and alert rules. Generates no test data.

Stage 1 screens many settings with mixed-integer differential evolution (one training
seed per setting, full training data). Stage 2 retrains the best settings with several
seeds and ranks the seed ensembles. Stage 3 freezes the winner and tunes the alert rule
of Direct Physics 64 with the same rule grid, then writes protocol.json for run_test.py.

Every trial is appended to trials.jsonl, so a stopped run resumes where it stopped.
"""
import argparse
import datetime
import hashlib
import json
import multiprocessing as mp
import os
import platform
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
EVO = Path(os.environ.get("DUFFING_EVOLUTION", HERE.parent)).resolve()
sys.path.insert(0, str(EVO))

import numpy as np
import torch
from scipy.optimize import differential_evolution
from torch import nn

from search_gru import calibrate, inputs, labels, load, metric, score, unpack

FEATURES = ("history", "spf", "cheb", "direct")
HEADS = (3, 17)
# name, low, high, integer
SPACE = (
    ("width", 8, 128, True),
    ("history", 4, 16, True),
    ("features", 0, 3, True),
    ("head", 0, 1, True),
    ("augmentation", 0, 1, True),
    ("layers", 1, 2, True),
    ("log2_batch", 6, 9, True),
    ("dropout", 0., .3, False),
    ("log_lr", -3.6, -2.0, False),
    ("log_wd", -7., -2.7, False),
    ("log_positive_weight", -.35, .6, False),
)
GAPS = tuple(round(.025 * i, 3) for i in range(21))   # 0 to 0.5
PERSISTENCE = tuple(range(1, 13))
SPLITS = ("train", "train_shift", "select", "select_shift", "calibrate")


@dataclass(frozen=True)
class Config:
    width: int = 32
    history: int = 16
    features: str = "spf"
    head: int = 3
    augmentation: bool = False
    layers: int = 1
    batch: int = 256
    dropout: float = 0.
    log_lr: float = -3.
    log_wd: float = -7.
    log_positive_weight: float = 0.


def decode(vector):
    v = {name: (int(round(x)) if integer else round(float(x), 6))
         for (name, _, _, integer), x in zip(SPACE, vector, strict=True)}
    return Config(width=v["width"], history=v["history"], features=FEATURES[v["features"]],
                  head=HEADS[v["head"]], augmentation=bool(v["augmentation"]), layers=v["layers"],
                  batch=2 ** v["log2_batch"], dropout=v["dropout"], log_lr=v["log_lr"],
                  log_wd=v["log_wd"], log_positive_weight=v["log_positive_weight"])


def key(cfg):
    return json.dumps(asdict(cfg), sort_keys=True)


class Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.recurrent = nn.GRU(8, cfg.width, num_layers=cfg.layers, batch_first=True,
                                dropout=cfg.dropout if cfg.layers > 1 else 0.)
        self.drop = nn.Dropout(cfg.dropout)
        self.head = nn.Linear(cfg.width + 19, cfg.head)

    def forward(self, history, extra):
        hidden, _ = self.recurrent(history[:, -self.cfg.history:])
        return self.head(torch.cat((self.drop(hidden[:, -1]), extra), dim=1))


def fit(cfg, data, seed, epochs):
    start = perf_counter()
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    model = Model(cfg)
    x, extra = inputs(data["train"], cfg.features)
    target = labels(data["train"], cfg.head)
    if cfg.augmentation:
        xa, ea = inputs(data["train_shift"], cfg.features)
        x, extra = torch.cat((x, xa)), torch.cat((extra, ea))
        target = torch.cat((target, labels(data["train_shift"], cfg.head)))
    vx, ve = inputs(data["select"], cfg.features)
    vy = labels(data["select"], cfg.head)
    opt = torch.optim.Adam(model.parameters(), lr=10 ** cfg.log_lr, weight_decay=10 ** cfg.log_wd)
    weights = torch.ones(cfg.head)
    weights[1 if cfg.head == 3 else slice(3, 16)] = 10 ** cfg.log_positive_weight
    criterion = nn.CrossEntropyLoss(weight=weights)
    best, checkpoint, trace = np.inf, None, []
    for _ in range(epochs):
        model.train()
        total = 0.
        for ids in torch.randperm(len(x), generator=order).split(cfg.batch):
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(x[ids], extra[ids]), target[ids])
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(ids)
        model.eval()
        with torch.inference_mode():
            val = sum(float(nn.functional.cross_entropy(model(i, j), k, reduction="sum"))
                      for i, j, k in zip(vx.split(2048), ve.split(2048), vy.split(2048), strict=True)) / len(vy)
        if not np.isfinite(val):
            break
        trace.append([total / len(x), val])
        if val < best:
            best = val
            checkpoint = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if checkpoint is not None:
        model.load_state_dict(checkpoint)
    model.eval()
    return model, dict(seed=seed, seconds=perf_counter() - start, best_val=float(best),
                       epoch=int(np.argmin(np.asarray(trace)[:, 1])) + 1 if trace else 0)


def probability(model, record):
    cfg = model.cfg
    x, extra = inputs(record, cfg.features)
    with torch.inference_mode():
        parts = []
        for a, b in zip(x.split(2048), extra.split(2048), strict=True):
            p = model(a, b).softmax(1)
            parts.append((p[:, 1] if cfg.head == 3 else p[:, 3:16].sum(1)).double().numpy())
    flat = np.concatenate(parts)
    if not np.isfinite(flat).all():
        return None
    return unpack(flat, record)


def rule_objective(p_cal, p_sel, p_shift, data, gap, persistence):
    """The original search objective, evaluated for one alert rule."""
    cal, sel, shifted = data["calibrate"], data["select"], data["select_shift"]
    threshold = calibrate(p_cal, cal, gap, persistence)
    nominal = metric(*score(p_sel, sel, threshold, gap, persistence))
    shift = metric(*score(p_shift, shifted, threshold, gap, persistence))
    value = .65 * (nominal["recall"] or 0) + .35 * (shift["recall"] or 0)
    value -= .045 * (.65 * max(nominal["uncredited_per100"] - 5, 0) + .35 * max(shift["uncredited_per100"] - 5, 0))
    brier = float(np.mean((p_sel[sel["available"]] - (sel["labels"][sel["available"]] == 1)) ** 2))
    value -= .1 * brier
    return value, dict(threshold=float(threshold) if np.isfinite(threshold) else "inf", gap=gap,
                       persistence=persistence, nominal=nominal, shifted=shift, brier=brier)


def best_rule(p_cal, p_sel, p_shift, data):
    best = (-np.inf, None)
    for gap in GAPS:
        for persistence in PERSISTENCE:
            value, info = rule_objective(p_cal, p_sel, p_shift, data, gap, persistence)
            if value > best[0]:
                best = value, info
    return best


def ensemble_objective(models, data):
    probs = []
    for name in ("calibrate", "select", "select_shift"):
        parts = [probability(m, data[name]) for m in models]
        if any(p is None for p in parts):
            return -1., None
        probs.append(np.mean(parts, axis=0))
    return best_rule(*probs, data)


# ---------------------------------------------------------------- worker side
DATA = None


def worker_init():
    global DATA
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    DATA = {name: load(name) for name in SPLITS}


def screen_job(args):
    cfg, seed, epochs = args
    model, training = fit(cfg, DATA, seed, epochs)
    value, rule = ensemble_objective([model], DATA)
    return dict(stage="screen", cfg=asdict(cfg), objective=value, rule=rule, training=[training])


def promote_job(args):
    cfg, seeds, epochs, save_dir = args
    models, training = [], []
    for seed in seeds:
        model, info = fit(cfg, DATA, seed, epochs)
        models.append(model)
        training.append(info)
    value, rule = ensemble_objective(models, DATA)
    singles = [ensemble_objective([m], DATA)[0] for m in models]
    if save_dir:
        digest = hashlib.sha256(key(cfg).encode()).hexdigest()[:12]
        for seed, model in zip(seeds, models, strict=True):
            torch.save(model.state_dict(), Path(save_dir) / f"{digest}_{seed}.pt")
    return dict(stage="promote", cfg=asdict(cfg), objective=value, rule=rule, training=training,
                single_seed_objectives=singles)


# ---------------------------------------------------------------- parent side
class Log:
    def __init__(self, path):
        self.path = path
        self.rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def cached(self, stage, cfg):
        k = key(cfg)
        for row in self.rows:
            if row["stage"] == stage and key(Config(**row["cfg"])) == k:
                return row
        return None

    def add(self, row):
        self.rows.append(row)
        with self.path.open("a") as out:
            out.write(json.dumps(row, allow_nan=False) + "\n")


class ScreenMap:
    """Map passed to differential_evolution: skips settings already in the log."""

    def __init__(self, pool, log, seed, epochs):
        self.pool, self.log, self.seed, self.epochs = pool, log, seed, epochs
        self.generation = 0

    def __call__(self, _func, vectors):
        configs = [decode(v) for v in vectors]
        todo = list({key(c): c for c in configs if self.log.cached("screen", c) is None}.values())
        start = perf_counter()
        for row in self.pool.imap_unordered(screen_job, [(c, self.seed, self.epochs) for c in todo]):
            row["generation"] = self.generation
            self.log.add(row)
        values = [self.log.cached("screen", c)["objective"] for c in configs]
        screened = [r["objective"] for r in self.log.rows if r["stage"] == "screen"]
        print(f"generation {self.generation}: {len(todo)} new trials in {perf_counter() - start:.0f}s, "
              f"best this batch {max(values):.4f}, best so far {max(screened):.4f}, "
              f"{len(screened)} screened", flush=True)
        self.generation += 1
        return [-v for v in values]


def physics_rule(data):
    probs = [unpack(data[n]["physics64"], data[n]).astype(np.float64)
             for n in ("calibrate", "select", "select_shift")]
    return best_rule(*probs, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--popsize", type=int, default=4, help="population = popsize x 11 dimensions")
    parser.add_argument("--generations", type=int, default=40)
    parser.add_argument("--screen-epochs", type=int, default=6)
    parser.add_argument("--promote", type=int, default=24, help="settings retrained with several seeds")
    parser.add_argument("--promote-seeds", type=int, default=4)
    parser.add_argument("--final-epochs", type=int, default=14)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "checkpoints").mkdir(exist_ok=True)
    if (args.out / "results.json").exists():
        raise SystemExit("results.json exists: the test for this search has already been run")
    log = Log(args.out / "trials.jsonl")
    started = perf_counter()

    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, initializer=worker_init) as pool:
        # Stage 1: screen. The original archived setting and the original search defaults seed the population.
        bounds = [(lo, hi) for _, lo, hi, _ in SPACE]
        integrality = [integer for *_, integer in SPACE]
        n_pop = args.popsize * len(SPACE)
        rng = np.random.default_rng(931001)
        # Latin hypercube initial population
        init = np.empty((n_pop, len(SPACE)))
        for j, (lo, hi) in enumerate(bounds):
            init[:, j] = lo + (hi - lo) * (rng.permutation(n_pop) + rng.random(n_pop)) / n_pop
        init[0] = (32, 16, 1, 0, 0, 1, 8, 0., -3., -7., 0.)   # original default, single forecast
        init[1] = (32, 16, 2, 0, 0, 1, 8, 0., -3., -7., 0.)   # original default, Chebyshev
        mapper = ScreenMap(pool, log, seed=931201, epochs=args.screen_epochs)
        differential_evolution(lambda v: 0., bounds, integrality=integrality, init=init,
                               maxiter=args.generations, popsize=args.popsize, workers=mapper,
                               updating="deferred", polish=False, tol=0, atol=0, rng=931101,
                               mutation=(.5, 1.), recombination=.7)
        screen_rows = [r for r in log.rows if r["stage"] == "screen"]
        print(f"stage 1 done: {len(screen_rows)} trials, {perf_counter() - started:.0f}s", flush=True)

        # Stage 2: promote the best distinct settings and train seed ensembles at full length.
        ranked = sorted(screen_rows, key=lambda r: r["objective"], reverse=True)
        chosen = []
        for row in ranked:
            cfg = Config(**row["cfg"])
            if cfg not in chosen:
                chosen.append(cfg)
            if len(chosen) == args.promote:
                break
        seeds = tuple(931301 + i for i in range(args.promote_seeds))
        todo = [c for c in chosen if log.cached("promote", c) is None]
        jobs = [(c, seeds, args.final_epochs, str(args.out / "checkpoints")) for c in todo]
        for row in pool.imap_unordered(promote_job, jobs):
            log.add(row)
            print("promoted", round(row["objective"], 4), np.round(row["single_seed_objectives"], 4).tolist(),
                  row["cfg"], flush=True)

    promoted = sorted((log.cached("promote", c) for c in chosen), key=lambda r: r["objective"], reverse=True)
    winner = promoted[0]
    worker_init()
    physics_value, physics = physics_rule(DATA)
    cfg = Config(**winner["cfg"])
    digest = hashlib.sha256(key(cfg).encode()).hexdigest()[:12]
    checkpoints = {f"checkpoints/{digest}_{s}.pt": hashlib.sha256((args.out / "checkpoints" / f"{digest}_{s}.pt")
                                                                   .read_bytes()).hexdigest() for s in seeds}
    # keep only the winner's checkpoints
    for path in (args.out / "checkpoints").glob("*.pt"):
        if f"checkpoints/{path.name}" not in checkpoints:
            path.unlink()
    fair = json.loads((EVO / "fairness-test" / "protocol.json").read_text())["rules"]
    settings = [r["config"] for r in fair_settings()]
    protocol = dict(
        frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        question=("After a much larger search of GRU settings and alert rules, with the same rule grid "
                  "for Direct Physics 64, does the GRU differ from Direct Physics 64 on new trajectories?"),
        search=dict(screened=len(screen_rows), promoted=len(promoted), promote_seeds=list(seeds),
                    screen_epochs=args.screen_epochs, final_epochs=args.final_epochs,
                    generations=args.generations, population=n_pop, workers=args.workers,
                    seconds=perf_counter() - started, space=[list(s) for s in SPACE],
                    rule_grid=dict(gap=GAPS, persistence=PERSISTENCE),
                    objective="0.65 recall(select) + 0.35 recall(select_shift) - 0.045 x excess alerts over 5 "
                              "- 0.1 Brier(select); threshold from calibrate at <= 4 uncredited per 100 periods"),
        winner=dict(cfg=winner["cfg"], objective=winner["objective"],
                    single_seed_objectives=winner["single_seed_objectives"], checkpoints=checkpoints),
        runner_up=[dict(cfg=r["cfg"], objective=r["objective"]) for r in promoted[1:6]],
        trajectories=[dict(id=f"scaled_{i}", config=c, n=320, seed=914100 + i) for i, c in enumerate(settings)],
        sensor_noise="primary nominal (10%); secondary high (25%) on the same trajectories",
        cap_uncredited_per_100_periods=5,
        primary="scaled_gru minus physics_scaled: timely recall (percentage points) and uncredited alerts per 100 drive periods",
        interval="95% percentile, 10000 paired trajectory bootstrap draws stratified by setting, seed 20261210",
        rules=dict(
            scaled_gru=dict(score="scaled_gru", **{k: winner["rule"][k] for k in ("threshold", "gap", "persistence")},
                            selection=dict(objective=winner["objective"], nominal=winner["rule"]["nominal"],
                                           shifted=winner["rule"]["shifted"])),
            physics_scaled=dict(score="physics", **{k: physics[k] for k in ("threshold", "gap", "persistence")},
                                selection=dict(objective=physics_value, nominal=physics["nominal"],
                                               shifted=physics["shifted"])),
            gru_tuned=dict(fair["gru_tuned"], score="gru", note="fairness test rule, unchanged"),
            physics_tuned=dict(fair["physics_tuned"], score="physics", note="fairness test rule, unchanged"),
        ),
        limits=["The nine oscillator settings are the ones used by the earlier confirmation and the fairness test; the seeds are new",
                "The selection splits are the same ones the earlier searches used; a much larger search can fit them more closely"],
        source_sha256={n: hashlib.sha256((EVO / n).read_bytes()).hexdigest()
                       for n in ("build_data.py", "search_gru.py", "scaled-search/search.py")},
        versions=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__),
    )
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print("winner", round(winner["objective"], 4), winner["cfg"], {k: winner["rule"][k] for k in ("threshold", "gap", "persistence")})
    print("physics", round(physics_value, 4), {k: physics[k] for k in ("threshold", "gap", "persistence")})
    print("protocol sha256", hashlib.sha256((args.out / "protocol.json").read_bytes()).hexdigest())


def fair_settings():
    return json.loads((EVO / "fairness-test" / "protocol.json").read_text())["trajectories"]


if __name__ == "__main__":
    main()
