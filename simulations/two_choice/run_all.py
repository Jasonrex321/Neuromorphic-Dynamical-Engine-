"""Run every experiment for the two-choice model and save settings with results.

Usage (from the repository root or from this folder):

    python simulations/two_choice/run_all.py

Writes:

    results/traces/<run_id>.npz   saved traces for the main runs (git-ignored; regenerate by rerunning)
    results/dwell_times.csv       every complete dwell from the main runs (git-ignored; regenerate by rerunning)
    report/runs.csv               one row per run: every setting, the seed, the code version, every measurement
    report/tables.md              the summary tables (auto-generated; do not edit by hand)
    report/run_info.json          code version, Python/NumPy versions, the lists of seeds and values used

Rerunning with unchanged code should give identical runs.csv, dwell_times.csv and tables.md.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

from measure import WIN_MARGIN, find_dwells, label_winners, summarise
from model import Settings, simulate

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
TRACES = RESULTS / "traces"
REPORT = HERE / "report"

STARTER = Settings()
SEEDS = list(range(1, 11))  # ten seeds; includes the recipe's seed 7
SHOWN_SEED = STARTER.seed   # the seed drawn in the time plots
BIASES = [-0.10, -0.05, 0.0, 0.05, 0.10]

# One setting at a time, inside the ranges named in the team recipe.
ONE_AT_A_TIME = {
    "base_input": [0.50, 0.60, 0.70, 0.80, 0.90],
    "inhibition": [1.5, 2.0, 2.5, 3.0],
    "tiredness": [1.0, 1.5, 2.0, 2.5],
    "noise_size": [0.02, 0.05, 0.08, 0.12, 0.20],
}

CODE_FILES = ["model.py", "measure.py", "run_all.py"]
SETTING_NAMES = list(STARTER.as_dict())
METRIC_NAMES = [
    "frac_choice1", "frac_choice2", "frac_no_winner",
    "frac_both_high", "frac_only1_high", "frac_only2_high", "frac_both_low",
    "n_switches", "n_dwells", "mean_dwell", "sd_dwell", "cv_dwell", "min_dwell", "max_dwell",
    "mean_dwell_choice1", "mean_dwell_choice2", "n_returns",
]


def code_version() -> str:
    """Short fingerprint of the exact code that produced the numbers."""
    digest = hashlib.sha256()
    for name in CODE_FILES:
        digest.update((HERE / name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:12]


def git_state() -> dict:
    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return "unknown"

    status = git("status", "--porcelain", "--", *CODE_FILES)
    return {"commit": git("rev-parse", "HEAD"), "code_files_differ_from_commit": bool(status) and status != "unknown"}


def plan_runs() -> list[dict]:
    """The full list of runs: (run_id, experiment, what it is, settings, keep trace?)."""
    runs: list[dict] = []

    def add(run_id: str, experiment: str, what: str, settings: Settings, trace: bool = True, **extra) -> None:
        runs.append({"run_id": run_id, "experiment": experiment, "what": what, "settings": settings, "trace": trace, **extra})

    add("step1_competition_only", "step1_competition_only", "competition only (tiredness = 0, noise_size = 0)",
        STARTER.changed(tiredness=0.0, noise_size=0.0))
    add("step2_tiredness_no_noise", "step2_tiredness_no_noise", "competition + tiredness (noise_size = 0)",
        STARTER.changed(noise_size=0.0))
    for seed in SEEDS:
        add(f"step3_full_seed{seed:02d}", "step3_full", "full model, starter settings", STARTER.changed(seed=seed))
    for bias in BIASES:
        for seed in SEEDS:
            add(f"step4_bias{bias:+.2f}_seed{seed:02d}", "step4_bias", f"full model, bias = {bias:+.2f}",
                STARTER.changed(bias=bias, seed=seed))
    for seed in SEEDS:
        add(f"ablation_no_competition_seed{seed:02d}", "ablation_no_competition", "inhibition = 0",
            STARTER.changed(inhibition=0.0, seed=seed))
        add(f"ablation_no_tiredness_seed{seed:02d}", "ablation_no_tiredness", "tiredness = 0",
            STARTER.changed(tiredness=0.0, seed=seed))
    add("ablation_no_randomness", "ablation_no_randomness", "noise_size = 0", STARTER.changed(noise_size=0.0))
    # Time-step check: the same model with steps half as long (saved at the same times).
    half_dt = STARTER.changed(dt=STARTER.dt / 2, save_every=STARTER.save_every * 2)
    add("check_half_dt_no_noise", "check_half_dt_no_noise", "dt = 0.0025, noise_size = 0", half_dt.changed(noise_size=0.0),
        trace=False)
    for seed in SEEDS:
        add(f"check_half_dt_full_seed{seed:02d}", "check_half_dt_full", "dt = 0.0025, full model", half_dt.changed(seed=seed),
            trace=False)
    for name, values in ONE_AT_A_TIME.items():
        for value in values:
            for seed in SEEDS:
                add(f"sweep_{name}_{value:.2f}_seed{seed:02d}", "one_at_a_time", f"{name} = {value:.2f}",
                    STARTER.changed(**{name: value, "seed": seed}), trace=False, changed_setting=name, changed_value=value)
    return runs


def fmt(value) -> str:
    """Fixed formatting so reruns give identical files."""
    if isinstance(value, float):
        return "nan" if math.isnan(value) else f"{value:.6g}"
    return str(value)


# ---------- summary tables ----------

def pooled(rows: list[dict], dwells_by_run: dict[str, list[dict]]) -> dict:
    """Average the fraction-of-time numbers over runs; pool the dwell times across runs."""
    durations = [d["duration"] for row in rows for d in dwells_by_run[row["run_id"]]]
    d1 = [d["duration"] for row in rows for d in dwells_by_run[row["run_id"]] if d["choice"] == 1]
    d2 = [d["duration"] for row in rows for d in dwells_by_run[row["run_id"]] if d["choice"] == 2]
    mean = float(np.mean(durations)) if durations else math.nan
    sd = float(np.std(durations, ddof=1)) if len(durations) >= 2 else math.nan
    out = {
        "runs": len(rows),
        "n_dwells": len(durations),
        "mean_dwell": mean,
        "sd_dwell": sd,
        "cv_dwell": sd / mean if len(durations) >= 2 else math.nan,
        "mean_dwell_choice1": float(np.mean(d1)) if d1 else math.nan,
        "mean_dwell_choice2": float(np.mean(d2)) if d2 else math.nan,
        "switches_per_run": float(np.mean([row["n_switches"] for row in rows])),
    }
    for key in ("frac_choice1", "frac_choice2", "frac_no_winner", "frac_both_high", "frac_both_low"):
        values = [row[key] for row in rows]
        out[key] = float(np.mean(values))
        out[key + "_sd"] = float(np.std(values, ddof=1)) if len(values) >= 2 else math.nan
    return out


def pct(x: float) -> str:
    return "–" if math.isnan(x) else f"{100 * x:.1f}%"


def num(x: float, digits: int = 2) -> str:
    return "–" if math.isnan(x) else f"{x:.{digits}f}"


def describe(p: dict) -> str:
    """Plain-English label from fixed rules (thresholds are stated in the README)."""
    if p["frac_both_high"] > 0.05:
        return "both choices often high together"
    if p["frac_no_winner"] > 0.5:
        return "no clear winner most of the time"
    if p["switches_per_run"] < 1:
        return "one choice wins the whole run"
    if p["switches_per_run"] < 10:
        return "rare switching"
    if math.isnan(p["cv_dwell"]) or p["cv_dwell"] < 0.05:
        return "regular, clock-like switching"
    return "irregular switching"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def write_tables(run_rows: list[dict], dwells_by_run: dict[str, list[dict]], version: str) -> None:
    by_experiment: dict[str, list[dict]] = {}
    for row in run_rows:
        by_experiment.setdefault(row["experiment"], []).append(row)

    def standard_row(label: str, rows: list[dict]) -> list[str]:
        p = pooled(rows, dwells_by_run)
        return [label, str(p["runs"]), pct(p["frac_choice1"]), pct(p["frac_choice2"]), pct(p["frac_no_winner"]),
                pct(p["frac_both_high"]), num(p["switches_per_run"], 1), str(p["n_dwells"]),
                num(p["mean_dwell"]), num(p["sd_dwell"]), num(p["cv_dwell"]), describe(p)]

    standard_header = ["Run", "Runs", "Choice 1 wins", "Choice 2 wins", "No clear winner", "Both high",
                       "Switches per run", "Dwells measured", "Mean dwell", "SD of dwell", "CV of dwell", "Behaviour"]

    out = [
        "# Two-choice model: summary tables",
        "",
        f"Auto-generated by `run_all.py` (code version `{version}`). Do not edit by hand; rerun the script instead.",
        "",
        "Every row can be traced to individual runs in `runs.csv`, which lists every setting and seed.",
        f"Unless a row says otherwise, settings are the starter settings and each multi-run row uses seeds {SEEDS[0]} to {SEEDS[-1]}.",
        "Fractions of time are averaged over runs. Dwell times are pooled over runs. Time is in model time units.",
        f"\"Both high\" means both activities are above 0.5 at the same saved point. Winner margin = {WIN_MARGIN:.2f}.",
        "",
        "## 1. Build order",
        "",
        table(standard_header, [
            standard_row("Step 1: competition only (tiredness = 0, noise_size = 0)", by_experiment["step1_competition_only"]),
            standard_row("Step 2: add tiredness (noise_size = 0)", by_experiment["step2_tiredness_no_noise"]),
            standard_row("Step 3: add randomness (full model)", by_experiment["step3_full"]),
        ]),
        "",
        "## 2. Full model, one row per seed",
        "",
        table(["Seed", "Choice 1 wins", "Choice 2 wins", "No clear winner", "Switches", "Dwells measured", "Mean dwell",
               "SD of dwell", "CV of dwell", "Shortest", "Longest"],
              [[str(r["seed"]), pct(r["frac_choice1"]), pct(r["frac_choice2"]), pct(r["frac_no_winner"]), str(r["n_switches"]),
                str(r["n_dwells"]), num(r["mean_dwell"]), num(r["sd_dwell"]), num(r["cv_dwell"]), num(r["min_dwell"]),
                num(r["max_dwell"])] for r in by_experiment["step3_full"]]),
        "",
        "## 3. Bias test (step 4)",
        "",
        "Positive bias helps Choice 1. The ± value is the standard deviation across the ten seeds.",
        "",
    ]
    bias_rows = []
    for bias in BIASES:
        rows = [r for r in by_experiment["step4_bias"] if r["bias"] == bias]
        p = pooled(rows, dwells_by_run)
        bias_rows.append([f"{bias:+.2f}", f"{pct(p['frac_choice1'])} ± {100 * p['frac_choice1_sd']:.1f}",
                          f"{pct(p['frac_choice2'])} ± {100 * p['frac_choice2_sd']:.1f}", pct(p["frac_no_winner"]),
                          num(p["mean_dwell_choice1"]), num(p["mean_dwell_choice2"]), num(p["switches_per_run"], 1)])
    out += [
        table(["Bias", "Choice 1 wins", "Choice 2 wins", "No clear winner", "Mean dwell, Choice 1", "Mean dwell, Choice 2",
               "Switches per run"], bias_rows),
        "",
        "## 4. Taking one ingredient away",
        "",
        table(standard_header, [
            standard_row("No competition (inhibition = 0)", by_experiment["ablation_no_competition"]),
            standard_row("No tiredness (tiredness = 0)", by_experiment["ablation_no_tiredness"]),
            standard_row("No randomness (noise_size = 0)", by_experiment["ablation_no_randomness"]),
            standard_row("Full model", by_experiment["step3_full"]),
        ]),
        "",
        "## 5. One setting at a time",
        "",
        "Each row changes exactly one setting from the starter value (marked *starter*) and keeps everything else fixed.",
        "",
    ]
    sweep_rows = []
    for name, values in ONE_AT_A_TIME.items():
        for value in values:
            rows = [r for r in by_experiment["one_at_a_time"] if r["changed_setting"] == name and r["changed_value"] == value]
            label = f"{name} = {value:.2f}" + (" *(starter)*" if getattr(STARTER, name) == value else "")
            sweep_rows.append(standard_row(label, rows))
    out += [
        table(["Setting changed"] + standard_header[1:], sweep_rows),
        "",
        "## 6. Time-step check",
        "",
        "Same model with time steps half as long. With randomness on, a different step size uses the random numbers",
        "differently, so only the statistics can be compared, not individual switches.",
        "",
        table(standard_header, [
            standard_row("No randomness, dt = 0.005 (starter)", by_experiment["step2_tiredness_no_noise"]),
            standard_row("No randomness, dt = 0.0025", by_experiment["check_half_dt_no_noise"]),
            standard_row("Full model, dt = 0.005 (starter)", by_experiment["step3_full"]),
            standard_row("Full model, dt = 0.0025", by_experiment["check_half_dt_full"]),
        ]),
        "",
    ]
    (REPORT / "tables.md").write_text("\n".join(out), encoding="utf-8", newline="\n")


def main() -> None:
    TRACES.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    version = code_version()
    runs = plan_runs()

    run_rows: list[dict] = []
    dwells_by_run: dict[str, list[dict]] = {}
    for position, run in enumerate(runs, start=1):
        settings: Settings = run["settings"]
        trace = simulate(settings)
        if not all(np.isfinite(values).all() for values in trace.values()):
            raise RuntimeError(f"{run['run_id']}: the simulation produced a non-finite number")
        metrics = summarise(trace["y1"], trace["y2"], settings.save_dt)
        dwells = [d for d in find_dwells(label_winners(trace["y1"], trace["y2"]), settings.save_dt) if d["complete"]]
        dwells_by_run[run["run_id"]] = dwells
        if run["trace"]:
            # Saved as float32 to keep files small; all measurements above use the full-precision values.
            np.savez_compressed(TRACES / f"{run['run_id']}.npz", **{k: v.astype(np.float32) for k, v in trace.items()})
        run_rows.append({
            "run_id": run["run_id"], "experiment": run["experiment"], "what": run["what"],
            "changed_setting": run.get("changed_setting", ""), "changed_value": run.get("changed_value", ""),
            **settings.as_dict(), "win_margin": WIN_MARGIN, **metrics,
            "code_version": version, "data_version": "none (the model generates its own data)",
        })
        if position % 50 == 0 or position == len(runs):
            print(f"  {position}/{len(runs)} runs done")

    columns = (["run_id", "experiment", "what", "changed_setting", "changed_value"] + SETTING_NAMES + ["win_margin"]
               + METRIC_NAMES + ["code_version", "data_version"])
    with (REPORT / "runs.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        for row in run_rows:
            writer.writerow([fmt(row[c]) for c in columns])

    with (RESULTS / "dwell_times.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["run_id", "experiment", "seed", "bias", "choice", "start_time", "duration", "returns"])
        for row in run_rows:
            if row["experiment"] == "one_at_a_time" or row["experiment"].startswith("check_"):
                continue
            for dwell in dwells_by_run[row["run_id"]]:
                writer.writerow([row["run_id"], row["experiment"], row["seed"], fmt(row["bias"]), dwell["choice"],
                                 fmt(dwell["start_index"] * row["dt"] * row["save_every"]), fmt(dwell["duration"]),
                                 dwell["returns"]])

    write_tables(run_rows, dwells_by_run, version)

    info = {
        "code_version": version,
        "code_version_meaning": "first 12 hex digits of SHA-256 over " + ", ".join(CODE_FILES),
        "git": git_state(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "random_generator": "numpy.random.default_rng(seed).standard_normal",
        "data_version": "none (the model generates its own data)",
        "starter_settings": STARTER.as_dict(),
        "win_margin": WIN_MARGIN,
        "seeds": SEEDS,
        "seed_shown_in_time_plots": SHOWN_SEED,
        "biases": BIASES,
        "one_at_a_time": ONE_AT_A_TIME,
        "number_of_runs": len(runs),
        "command": "python " + " ".join(sys.argv),
    }
    (REPORT / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {len(runs)} runs to {REPORT / 'runs.csv'} (code version {version})")


if __name__ == "__main__":
    main()
