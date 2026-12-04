"""Jointly trained Duffing state estimation with a matched optimization-layer ablation."""
import argparse
import ctypes
import hashlib
import inspect
import json
import tempfile
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import scipy
from scipy.integrate import solve_ivp
from torch import nn

import experiment as base
import transition_study as study
from upgrade_study import features as warning

ROOT = Path(__file__).resolve().parent
N_BACK = 10
HORIZON = 16
MODEL_SEEDS = (761101, 761102, 761103)
EPOCHS = 12
CAL_CAPS = (2., 3., 4.)
ARM_NAMES = ("direct", "refined")


def init_kernel():
    library = ROOT / "flow.so"
    if not library.exists() or library.stat().st_mtime < (ROOT / "flow.c").stat().st_mtime:
        subprocess.run(["cc", "-O3", "-shared", "-fPIC", str(ROOT / "flow.c"),
                        "-o", str(library), "-lm"], check=True)
    solver = ctypes.CDLL(str(library)).solve
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    solver.argtypes = (ctypes.c_size_t, ctypes.c_int, ctypes.c_int) + (array,)*4
    solver.restype = None
    return solver


class Flow(torch.autograd.Function):
    """Run compiled RK4 forward or backward, retaining its exact state derivatives."""

    @staticmethod
    def forward(ctx, initial, context, ticks, direction):
        shape = initial.shape[:-1] + (ticks,)
        position = np.empty(shape, dtype=np.float64)
        jacobian = np.empty((*shape, 3), dtype=np.float64)
        SOLVER(initial.numel()//3, ticks, direction,
               np.ascontiguousarray(initial.detach().numpy(), dtype=np.float64),
               np.ascontiguousarray(context.detach().numpy(), dtype=np.float64),
               position, jacobian)
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(torch.from_numpy(jacobian).to(initial.dtype))
        return torch.from_numpy(position).to(initial.dtype)

    @staticmethod
    def backward(ctx, grad):
        jacobian, = ctx.saved_tensors
        return (jacobian*grad.unsqueeze(-1)).sum(dim=-2), None, None, None


def refine(mean, sigma, observed, context, noise_std):
    """Solve one regularized Gauss–Newton step in units of prior uncertainty."""
    scale = torch.cat((torch.full_like(mean[:, :1], .12),
                       torch.full_like(mean[:, :1], .24), sigma), dim=1)
    directions = torch.diag_embed(.012*scale)
    perturbations = torch.cat((mean[:, None], mean[:, None]+directions,
                               mean[:, None]-directions), dim=1)
    history = Flow.apply(perturbations, context[:, None].expand_as(perturbations), N_BACK, -1)
    value = torch.cat((mean[:, :1], history[:, 0]), dim=1)
    residual = (value-observed[:, -(N_BACK+1):].flip(1))/noise_std
    older_j = (history[:, 1:4]-history[:, 4:7]).transpose(1, 2)/.024
    terminal_j = torch.cat((scale[:, :1], torch.zeros_like(scale[:, 1:])), dim=1)[:, None]
    jacobian = torch.cat((terminal_j, older_j), dim=1)/noise_std
    transpose = jacobian.transpose(1, 2)
    direction = torch.linalg.solve(transpose @ jacobian + 1.25*torch.eye(3),
                                   -(transpose @ residual.unsqueeze(2))).squeeze(2)
    updated = mean + scale*torch.tanh(direction)
    return torch.cat((updated[:, :2], updated[:, 2:].clamp(.065, .395)), dim=1)


class Forecaster(nn.Module):
    """Infer the terminal state and marginal damping uncertainty from noisy history."""

    def __init__(self, use_refinement, noise_std):
        super().__init__()
        self.use_refinement = use_refinement
        self.noise_std = noise_std
        self.gru = nn.GRU(8, 32, batch_first=True)
        self.head = nn.Linear(32, 4)
        nn.init.zeros_(self.head.bias)

    def forward(self, inputs, observations, context, side):
        hidden, _ = self.gru(inputs)
        estimate = self.head(hidden[:, -1])
        recent = observations[:, -4:]
        anchor = recent @ recent.new_tensor([-.2, .1, .4, .7])
        dt = (2*np.pi/16)/context[:, 2]
        velocity = (recent @ recent.new_tensor([-.3, -.1, .1, .3]))/dt
        mean = torch.stack((anchor + .30*estimate[:, 0].tanh(),
                            velocity + 1.4*estimate[:, 1].tanh(),
                            context[:, 3] + .12*estimate[:, 2].tanh()), dim=1)
        sigma = .008 + .052*estimate[:, 3:].sigmoid()
        context = context[:, :3]
        if self.use_refinement:
            mean = refine(mean, sigma, observations, context, self.noise_std)
        nodes = torch.tensor([-np.sqrt(3.), 0., np.sqrt(3.)], dtype=mean.dtype)
        damping = (mean[:, 2:] + sigma*nodes).clamp(.065, .395)
        samples = torch.cat((mean[:, None, :2].expand(-1, 3, -1), damping.unsqueeze(2)), dim=2)
        paths = Flow.apply(samples, context[:, None].expand_as(samples), HORIZON, 1)
        # A soft first-entry distribution sends gradients to the simulated paths.
        logits = (-side[:, None, None]*paths-base.CORE)/.075
        log_survival = nn.functional.logsigmoid(-logits)
        alive = torch.cat((torch.zeros_like(logits[:, :, :1]), log_survival.cumsum(2)), dim=2)
        sequential = torch.cat((alive[:, :, :-1]+nn.functional.logsigmoid(logits),
                                alive[:, :, -1:]), dim=2)
        weights = mean.new_tensor([1/6, 2/3, 1/6])
        log_probability = torch.logsumexp(sequential+weights.log()[None, :, None], dim=1)
        return log_probability, mean, sigma, paths[:, 1]


def checks():
    from torch.autograd import gradcheck

    state = torch.tensor([[.4, -.2, .19], [-.9, .3, .22]], dtype=torch.double, requires_grad=True)
    phase = torch.tensor([[1.2, .30, 1.19], [.5, .30, 1.19]], dtype=torch.double)
    sigma = torch.full((2, 1), .032, dtype=torch.double, requires_grad=True)
    observed = torch.full((2, 16), .1, dtype=torch.double)
    assert gradcheck(lambda s: Flow.apply(s, phase, 16, 1), (state,), atol=2e-6)
    assert gradcheck(lambda s: Flow.apply(s, phase, N_BACK, -1), (state,), atol=2e-6)
    assert gradcheck(lambda s, u: refine(s, u, observed, phase, .08), (state, sigma), atol=2e-5)
    initial = state.detach().numpy()
    context = phase.numpy()
    expected = study.dynamics.advance(initial[:, :2], context[:, 0], (.19, .30, 1.19), 4)
    np.testing.assert_allclose(Flow.apply(state, phase, 1, 1).detach().numpy()[0, 0],
                               expected[0, 0], atol=2e-13, rtol=0)
    model = Forecaster(True, .08)
    output = model(torch.zeros(2, 16, 8), observed.float(),
                   torch.cat((phase, state.detach()[:, 2:]), dim=1).float(), torch.ones(2))
    torch.testing.assert_close(output[0].exp().sum(1), torch.ones(2))
    warning.verify()


def get_rows():
    layouts = warning.design(False)
    counts = {"train": 20, "select": 24, "calibrate": 40, "test": 48}
    result = {}
    for index, (split, count) in enumerate(counts.items()):
        result[split] = [dict(row, n=count, seed=761000+1000*index+i)
                         for i, row in enumerate(layouts[split])]
    assert len({tuple(row["config"]) for split in result.values() for row in split}) == sum(map(len, result.values()))
    return result


def fingerprint(*parts):
    """Return a content key for a cache entry."""
    content = json.dumps(parts, sort_keys=True, allow_nan=False)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def atomic_write(path, write):
    """Publish a complete file. Keep temporary data beside its destination."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            write(stream)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_results(path, result):
    data = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf-8")
    atomic_write(path, lambda stream: stream.write(data))


def reference(row, mode, cache):
    seed = row["seed"]
    if mode not in {"known", "drift", "strong"}:
        raise ValueError(f"Unknown damping condition: {mode}")
    cache.mkdir(parents=True, exist_ok=True)
    key = fingerprint(row, mode, base.TICKS, np.__version__, scipy.__version__,
                      inspect.getsource(reference), inspect.getsource(warning.initials))
    path = cache / f"{seed}_{mode}_{key}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            return tuple(saved[k] for k in ("initial", "noise", "state", "damping"))
    initial, noise = warning.initials(row)
    gamma, drive, omega = row["config"]
    rng = np.random.default_rng(seed+50000)
    offset = rng.uniform(-.09, .09, len(initial))
    magnitude = rng.uniform(.045, .12, len(initial))
    direction = rng.choice([-1., 1.], len(initial))
    if mode == "known":
        offset = np.zeros_like(offset)
        magnitude = np.zeros_like(magnitude)
    if mode == "strong":
        magnitude = rng.uniform(.155, .215, len(initial))
    times = np.arange(base.TICKS)*2*np.pi/(16*omega)
    slope = direction*magnitude
    damping = gamma*(1+offset[:, None]+slope[:, None]*(2*times/times[-1]-1))
    states = []
    for start in range(0, len(initial), 12):
        section = slice(start, start+12)
        group = initial[section]
        offset_batch, slope_batch = offset[section], slope[section]

        def rhs(t, flat):
            x, v = flat.reshape(-1, 2).T
            g = gamma*(1+offset_batch+slope_batch*(2*t/times[-1]-1))
            return np.column_stack((v, x-x*x*x-g*v+drive*np.cos(group[:, 2]+omega*t))).ravel()

        for rtol, atol in ([(2e-12, 2e-14), (2e-13, 2e-15)] if start == 0 else [(2e-13, 2e-15)]):
            solved = solve_ivp(rhs, (0, times[-1]), group[:, :2].ravel(),
                               t_eval=times, method="DOP853", rtol=rtol, atol=atol)
            assert solved.success and np.isfinite(solved.y).all()
            state = solved.y.T.reshape(base.TICKS, len(group), 2).transpose(1, 0, 2)
            if rtol == 2e-12:
                coarse = base.well_history(state[:, :, 0])
            elif start == 0:
                np.testing.assert_array_equal(coarse, base.well_history(state[:, :, 0]))
        states.append(state)
    result = initial, noise, np.concatenate(states), damping
    arrays = dict(zip(("initial", "noise", "state", "damping"), result, strict=True))
    atomic_write(path, lambda stream: np.savez(stream, **arrays))
    return result


def make_dataset(row, raw, center, std, subsample):
    initial, noise, state, damping = raw
    nominal, drive, omega = row["config"]
    observed = state[:, :, 0] + .10*std*noise
    history, well, available, phase = study.observations(observed, initial[:, 2], center, std)
    core = base.well_history(state[:, :, 0])
    changed = (core[:, 1:] != core[:, :-1]) & (core[:, :-1] != 0)
    switch = np.pad(np.where(changed, core[:, 1:], 0), ((0, 0), (1, 0)))
    record = dict(well=well, available=available, switch=switch)
    record["leads"], record["labels"] = study.study.timing.timing_labels(record)
    valid = available.copy()
    if subsample:
        valid[:, np.arange(valid.shape[1]) % 3 != 0] = False
    normal = (np.array(row["config"])-study.NOMINAL)/study.SPREAD
    features = np.concatenate((history, np.broadcast_to(normal, (*history.shape[:-1], 3))), axis=-1)
    angle_windows = base.MONITOR[:, None]+base.HISTORY_OFFSETS
    context = np.stack((phase, np.full(phase.shape, drive), np.full(phase.shape, omega),
                        np.full(phase.shape, nominal)), axis=2)
    lead = record["leads"][valid]
    arrays = (features[valid], observed[:, angle_windows][valid], context[valid], well[valid],
              np.where(lead > 0, lead-1, 16), state[:, base.MONITOR][valid],
              state[:, base.MONITOR[:, None]+base.FORECAST_OFFSETS, 0][valid],
              damping[:, base.MONITOR][valid])
    data = tuple(torch.as_tensor(v, dtype=torch.int64 if i==4 else torch.float32)
                 for i, v in enumerate(arrays))
    return record, data


def stacked(dataset):
    records, data = zip(*dataset, strict=True)
    return ({key: np.concatenate([record[key] for record in records]) for key in records[0]},
            tuple(torch.cat(parts) for parts in zip(*data, strict=True)))


def objective(net, data):
    inputs, observations, context, side, label, state, future, _ = data
    log_prob, mean, _, path = net(inputs, observations, context, side)
    return (nn.functional.nll_loss(log_prob, label)
            + 2.*nn.functional.mse_loss(mean[:, :2], state)
            + .4*nn.functional.mse_loss(path, future))


def validate(training, selection, refine_enabled, noise_std, seed):
    torch.manual_seed(seed)
    net = Forecaster(refine_enabled, noise_std)
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002)
    best, curve = np.inf, []
    for epoch in range(EPOCHS):
        net.train()
        for ids in torch.randperm(len(training[0]), generator=generator).split(384):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(net, tuple(column[ids] for column in training))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.)
            optimizer.step()
        net.eval()
        with torch.inference_mode():
            val = sum(float(objective(net, batch))*len(batch[0])
                      for batch in zip(*(col.split(512) for col in selection), strict=True))/len(selection[0])
        curve.append(val)
        if val < best:
            best = val
            chosen = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if (epoch+1)%4 == 0:
            print(seed, refine_enabled, epoch+1, round(val, 5), flush=True)
    net.load_state_dict(chosen)
    return net, curve


def predict(model, dataset):
    record, data = stacked(dataset)
    with torch.inference_mode():
        output = [model(*batch) for batch in zip(*(column.split(1024) for column in data[:4]), strict=True)]
    log_prob, mean, std, _ = (torch.cat(parts).numpy() for parts in zip(*output, strict=True))
    scores = np.full(record["available"].shape, np.nan)
    scores[record["available"]] = np.exp(log_prob[:, 3:16]).sum(1)
    return scores, log_prob, mean, std


def scan(score, record, extra_thresholds=()):
    values = score[record["available"]]
    if not len(values):
        return [(np.inf, warning.metrics(*warning.score_alerts(score, record, np.inf)))]
    distinct = np.unique(values)
    grid = distinct if len(distinct) <= 251 else np.quantile(
        values, np.r_[np.linspace(0, 1, 151), np.linspace(.95, 1, 101)])
    thresholds = np.unique(np.r_[grid, extra_thresholds, np.inf])
    hits = []
    for threshold in thresholds:
        counts, leads = warning.score_alerts(score, record, threshold)
        hits.append((threshold, warning.metrics(counts, leads)))
    return hits


def best_threshold(curve, cap):
    threshold, info = max((pair for pair in curve if pair[1]["uncredited_per_100_periods"] <= cap),
                          key=lambda pair: (pair[1]["hits"], -pair[1]["uncredited"], pair[0]))
    return threshold, info


def paired_interval(delta, exposure, setting_sizes, multiplier):
    rng = np.random.default_rng(760991)
    totals, denominators = np.zeros(4000), np.zeros(4000)
    cuts = np.cumsum(setting_sizes)[:-1]
    for differences, denominator in zip(np.split(delta, cuts), np.split(exposure, cuts), strict=True):
        indices = rng.integers(0, len(differences), (4000, len(differences)))
        totals += differences[indices].sum(1)
        denominators += denominator[indices].sum(1)
    return np.quantile(multiplier*totals/denominators, [.025, .975]).tolist()


def evaluate(calibration, testing, models):
    cal_record, _ = stacked(calibration)
    test_record, test_data = stacked(testing)
    report, frozen_counts = {}, {}
    for name, nets in models.items():
        cal_predictions = [predict(net, calibration) for net in nets]
        test_predictions = [predict(net, testing) for net in nets]
        cal_scores = np.mean([p[0] for p in cal_predictions], axis=0)
        scores = np.mean([p[0] for p in test_predictions], axis=0)
        probability = np.mean([np.exp(p[1]) for p in test_predictions], axis=0)
        means = np.mean([p[2] for p in test_predictions], axis=0)
        gamma_sd = np.sqrt(np.maximum(0., np.mean([p[3].ravel()**2+p[2][:, 2]**2
                                                   for p in test_predictions], axis=0)-means[:, 2]**2))
        target = np.column_stack((test_data[5].numpy(), test_data[-1].numpy()))
        selected = test_data[4].numpy()
        report[name] = dict(rmse=np.sqrt(np.mean((means-target)**2, axis=0)).tolist(),
                            first_entry_nll=float(-np.log(np.maximum(1e-9, probability[np.arange(len(selected)), selected])).mean()),
                            brier=float(np.mean((probability[:, 3:16].sum(1)-((selected>=3)&(selected<16)))**2)),
                            damping_interval_90_coverage=float(np.mean(np.abs(means[:, 2]-target[:, 2]) <= 1.645*gamma_sd)),
                            average_damping_sd=float(gamma_sd.mean()), operating_points={})
        cal_curve = scan(cal_scores, cal_record)
        test_curve = scan(scores, test_record, [best_threshold(cal_curve, cap)[0]
                                                for cap in CAL_CAPS])
        for cap in CAL_CAPS:
            threshold, cal_metrics = best_threshold(cal_curve, cap)
            stats, leads = warning.score_alerts(scores, test_record, threshold)
            key = str(cap)
            report[name]["operating_points"][key] = dict(
                threshold=threshold if np.isfinite(threshold) else None,
                calibration=cal_metrics, test=warning.metrics(stats, leads),
                descriptive_test_envelope=best_threshold(test_curve, cap)[1])
            frozen_counts[name, key] = stats
        # Each seed is also scored with its own frozen calibration threshold.
        reps = []
        for cal_prediction, test_prediction in zip(cal_predictions, test_predictions, strict=True):
            threshold, _ = best_threshold(scan(cal_prediction[0], cal_record), 4.)
            stats, leads = warning.score_alerts(test_prediction[0], test_record, threshold)
            reps.append(warning.metrics(stats, leads))
        report[name]["single_seed_test_at_calibration_cap_4"] = reps
    sizes = [len(record["well"]) for record, _ in testing]
    for cap in CAL_CAPS:
        key = str(cap)
        a, b = (frozen_counts[name, key] for name in ARM_NAMES)
        report["refined"]["operating_points"][key]["paired_refined_minus_direct"] = dict(
            recall_ci_pp=paired_interval(b[:, 0]-a[:, 0], a[:, 1], sizes, 100.),
            alerts_ci_per_100=paired_interval(b[:, 2]-a[:, 2], a[:, 4]/16, sizes, 100.))
    return report


def benchmark(models, dataset):
    _, data = stacked(dataset)
    locations = np.linspace(0, len(data[0])-1, 128).astype(int)
    timings = {}
    for arm, nets in models.items():
        times = []
        with torch.inference_mode():
            for _ in range(2):
                for i in locations:
                    arguments = tuple(column[i:i+1] for column in data[:4])
                    now = perf_counter()
                    for net in nets:
                        net(*arguments)
                    times.append(1e3*(perf_counter()-now))
        timings[arm] = np.percentile(times[128:], [50, 95]).tolist()
    return timings


def main():
    global SOLVER
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=ROOT / "reference_cache")
    parser.add_argument("--fit-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    SOLVER = init_kernel()
    checks()
    print("Compiled RK4, gradient and warning checks passed", flush=True)
    args.cache.mkdir(parents=True, exist_ok=True)
    rows = get_rows()
    raw = {split: [reference(row, "drift", args.cache) for row in rows[split]]
           for split in ("train", "select")}
    training_states = np.concatenate([r[2][:, :, 0] for r in raw["train"]])
    center, std = float(training_states.mean()), float(training_states.std(ddof=1))
    dataset = {}
    for split, items in raw.items():
        ds = [make_dataset(row, item, center, std, subsample=True)
              for row, item in zip(rows[split], items, strict=True)]
        dataset[split] = stacked(ds)[1]
    runs, models = {}, {}
    code_sources = [Path(__file__), ROOT / "flow.c", Path(base.__file__),
                    Path(study.__file__), Path(warning.__file__),
                    Path(study.study.__file__), Path(study.study.timing.__file__)]
    data_hash = hashlib.sha256()
    for split in ("train", "select"):
        for column in dataset[split]:
            data_hash.update(str((column.shape, column.dtype)).encode())
            data_hash.update(column.numpy().tobytes())
    fit_key = fingerprint(rows["train"], rows["select"], MODEL_SEEDS, EPOCHS,
                          torch.__version__, data_hash.hexdigest(),
                          [hashlib.sha256(p.read_bytes()).hexdigest() for p in code_sources])
    fit_path = args.cache / f"models_{fit_key}.pt"
    if fit_path.exists():
        saved = torch.load(fit_path, weights_only=True)
        runs = saved["curves"]
        for name in ARM_NAMES:
            models[name] = []
            for weights in saved["weights"][name]:
                net = Forecaster(name == "refined", .10*std)
                net.load_state_dict(weights)
                models[name].append(net.eval())
    else:
        for arm in ARM_NAMES:
            runs[arm], models[arm] = [], []
            for seed in MODEL_SEEDS:
                net, curve = validate(dataset["train"], dataset["select"], arm == "refined",
                                      .10*std, seed)
                models[arm].append(net)
                runs[arm].append(curve)
        checkpoint = dict(curves=runs, weights={name: [net.state_dict() for net in nets]
                                               for name, nets in models.items()})
        atomic_write(fit_path, lambda stream: torch.save(checkpoint, stream))
    if args.fit_only:
        return
    report = dict(conditions={}, design=rows, curves=runs, seeds=MODEL_SEEDS,
                  torch_version=torch.__version__, calibration_caps=CAL_CAPS, epochs=EPOCHS)
    for condition in ("drift", "strong", "known"):
        loaded = [[make_dataset(row, reference(row, condition, args.cache), center, std, subsample=False)
                   for row in rows[split]] for split in ("calibrate", "test")]
        report["conditions"][condition] = evaluate(*loaded, models)
        if condition == "drift":
            report["batch_one_cpu_ms_p50_p95"] = benchmark(models, loaded[1])
        print("Scored", condition, flush=True)
    write_results(args.output, report)


if __name__ == "__main__":
    main()
