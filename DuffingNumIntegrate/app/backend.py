"""Portable user workflows around the unchanged, accepted numerical data."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_RELEASE = ROOT / "data" / "accepted-pilot"
RELEASE = ORIGINAL_RELEASE
ENGINE = ROOT / "engine" / "DuffingReference"
OUTPUTS = ROOT / "outputs"
TASKS = {"0.2": "a1", "0.3": "a2"}
SPLITS = ("train", "validation", "test")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def settings():
    path = ROOT / "settings.local.json"
    return read_json(path) if path.exists() else {}


def reader_module():
    name = "duffing_verified_reader"
    if name not in sys.modules:
        path = ENGINE / "scripts" / "read_dataset.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    return sys.modules[name]


def training_path(amplitude="0.2", solver="dp8"):
    if amplitude not in TASKS or solver not in ("dp8", "irkgl16"):
        raise ValueError("Choose amplitude 0.2 or 0.3 and a listed solver.")
    return RELEASE / f"training_{TASKS[amplitude]}_{solver}.h5"


def verify_release(full=False, progress=lambda message: None, release=None):
    release = Path(release) if release is not None else RELEASE
    if not (release / "ACCEPTED.json").is_file():
        raise FileNotFoundError(f"Accepted data not found. Select the results folder containing ACCEPTED.json. Expected: {release}")
    manifest = read_json(release / "manifest.json")
    marker = read_json(release / "ACCEPTED.json")
    if marker.get("status") != "PASS" or marker.get("manifest_sha256") != sha(release / "manifest.json"):
        raise ValueError("Acceptance record does not match the manifest. Restore the original data; do not edit its records.")
    if any(manifest.get(key) != "PASS" for key in ("software", "numerical", "dataset")):
        raise ValueError("This release has not passed every required acceptance gate.")
    files = manifest["files"] if full else [f for f in manifest["files"] if f["path"].startswith("training_")]
    if len(files) != (5 if full else 4):
        raise ValueError("The accepted file list is incomplete.")
    for item in files:
        name = item["path"]
        path = (release / name).resolve()
        if path.parent != release.resolve():
            raise ValueError("File list contains an invalid path.")
        progress(f"Checking {name}…")
        if not path.is_file() or sha(path) != item["sha256"]:
            raise ValueError(f"File is missing or changed: {name}. Restore the original copy; do not use it for training.")
    return dict(status="PASS", scope="all five data files" if full else "four training files",
                manifest_sha256=sha(release / "manifest.json"), checked_files=len(files),
                cases=manifest["attempted_cases"], windows=sum(manifest["coverage"].values()))


def check_selectable_release(path, progress=lambda message: None):
    path=Path(path).resolve()
    if not (path/"ACCEPTED.json").is_file():
        children=[p for p in path.glob("run-*") if (p/"ACCEPTED.json").is_file()]
        if len(children)==1: path=children[0]
    result=verify_release(release=path,progress=progress)
    expected=sha(ENGINE/"config"/"training-pilot.toml")
    manifest=read_json(path/"manifest.json")
    if manifest.get("provenance",{}).get("configuration_sha256")!=expected:
        raise ValueError("This application supports the frozen 32-case pilot configuration. This folder uses a different contract; use its own documented reader.")
    result["release"]=path
    result["task_windows"]={a:sum(n for case,n in manifest["coverage"].items() if case.startswith(task+"_")) for a,task in TASKS.items()}
    return result


def dataset(amplitude="0.2", solver="dp8", split="train"):
    return reader_module().TrainingDataset(training_path(amplitude, solver), split=split)


def preview(amplitude="0.2", solver="dp8", split="train"):
    import h5py
    import numpy as np
    ds = dataset(amplitude, solver, split)
    if not len(ds):
        raise ValueError("This partition has no qualified examples.")
    example = ds[0]
    origin = example["origin"]
    with h5py.File(training_path(amplitude, solver), "r") as file:
        times = file[f"trajectories/{example['case_id']}/time"][origin - 255:origin + 257]
    return dict(times=times, position=np.concatenate((example["history"][:, 0], example["target"][:, 0])),
                cosine=np.concatenate((example["history"][:, 1], example["future_phase"][:, 0])),
                sine=np.concatenate((example["history"][:, 2], example["future_phase"][:, 1])),
                metadata={k: v for k, v in example.items() if k not in ("history", "target", "future_phase")})


def new_output(category, label):
    parent = OUTPUTS / category
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H%M%S")
    path = parent / f"{label}_{stamp}_{uuid.uuid4().hex[:6]}"
    path.mkdir()  # Unique name; never replace an existing export.
    return path


def export_training(amplitude="0.2", solver="dp8", progress=lambda message: None):
    """Create three explicit, unnormalized Float64 training partitions; verify each."""
    import h5py
    import numpy as np
    source = training_path(amplitude, solver)
    accepted = reader_module().require_accepted_release(source)
    destination = new_output("training-exports", f"A{amplitude.replace('.', 'p')}-{solver}")
    write_json(destination / "INCOMPLETE.json", {"status": "INCOMPLETE", "reason": "Export is being written; do not train from partial output."})
    files = []
    try:
        for split in SPLITS:
            progress(f"Preparing {split} examples…")
            ds = dataset(amplitude, solver, split)
            if not len(ds):
                raise ValueError(f"No examples in {split}.")
            batch = ds.batch(range(len(ds)))
            meta = batch["metadata"]
            arrays = {key: batch[key] for key in ("history", "target", "future_phase")}
            arrays.update({key: np.asarray([m[key] for m in meta]) for key in ("case_id", "family", "origin")})
            with h5py.File(source, "r") as file:
                all_times = {case: file[f"trajectories/{case}/time"][...] for case in ds.features}
            arrays["history_time"] = np.stack([all_times[m["case_id"]][m["origin"]-255:m["origin"]+1] for m in meta])
            arrays["target_time"] = np.stack([all_times[m["case_id"]][m["origin"]+1:m["origin"]+257] for m in meta])
            path = destination / f"{split}.npz"
            temporary = path.with_suffix(".partial")
            with temporary.open("xb") as stream:
                np.savez_compressed(stream, **arrays)
            with np.load(temporary, allow_pickle=False) as restored:
                if set(restored.files) != set(arrays):
                    raise ValueError("Export array names changed during verification.")
                for key, expected in arrays.items():
                    actual = restored[key]
                    if actual.dtype != expected.dtype or not np.array_equal(actual, expected):
                        raise ValueError(f"Export round-trip failed for {split}/{key}.")
            temporary.rename(path)
            files.append(dict(path=path.name, split=split, examples=len(ds), sha256=sha(path)))
        write_json(destination / "export-summary.json", dict(status="COMPLETE_DERIVED_EXPORT", schema_version=1,
            source_manifest_sha256=sha(RELEASE / "manifest.json"), source_file=source.name,
            source_file_sha256=next(f["sha256"] for f in accepted["files"] if f["path"] == source.name),
            amplitude=amplitude, solver=solver, dtype="Float64", normalization="none", noise="none",
            feature_order=["position", "cosine_forcing_phase", "sine_forcing_phase"],
            history_samples=256, forecast_samples=256, origin_index_base=0, files=files,
            limitations="Overlapping windows from 32 pilot cases; only listed windows are qualified. No model has been trained."))
        (destination / "READ ME.txt").write_text(
            "TRAINING EXPORT\n\nUse train.npz to fit your model. Use validation.npz to select settings.\n"
            "Use test.npz only for final evaluation. Keep amplitudes as separate tasks.\n\n"
            "Load with numpy.load(path, allow_pickle=False). Arrays:\n"
            "history: [examples,256,3] = position, cosine phase, sine phase.\n"
            "target: [examples,256,1] = the next 256 positions.\n"
            "future_phase: [examples,256,2] = known future cosine/sine phase.\n"
            "history_time / target_time: nondimensional timestamps per example.\n"
            "case_id / family / origin: trace each example to the accepted source.\n\n"
            "Values are unnormalized Float64. Fit normalization on train only.\n"
            "No neural network is included or trained. Velocity stays diagnostic-only.\n"
            "NPZ files contain repeated overlapping windows, so they can be larger\n"
            "than the compact HDF5 source. Original data have not been changed.\n"
            "export-summary.json records source identity and verified file checksums.\n", encoding="utf-8")
        (destination / "INCOMPLETE.json").unlink()
        write_json(destination / "EXPORT_COMPLETE.json", {"status": "PASS", "summary_sha256": sha(destination / "export-summary.json")})
        return destination
    except Exception as error:
        write_json(destination / "INCOMPLETE.json", {"status": "FAIL", "reason": str(error)})
        raise


def export_preview(amplitude="0.2", solver="dp8"):
    example = preview(amplitude, solver)
    destination = new_output("previews", f"A{amplitude.replace('.', 'p')}-{solver}")
    path = destination / "one-example.csv"
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["role", "time_nondimensional", "position", "cosine_forcing_phase", "sine_forcing_phase"])
        for i, row in enumerate(zip(example["times"], example["position"], example["cosine"], example["sine"])):
            writer.writerow(["observed_history" if i < 256 else "future_target", *row])
    write_json(destination / "example-info.json", dict(example["metadata"], amplitude=amplitude, solver=solver,
        source_file_sha256=sha(training_path(amplitude, solver)), csv_sha256=sha(path),
        meaning="A preview of one training example, not the complete dataset or independent test data."))
    return path


def environment():
    import h5py
    import numpy as np
    configuration = settings()
    candidates = [os.environ.get("DUFFING_JULIA", ""), configuration.get("julia", ""), shutil.which("julia") or ""]
    candidates += [str(p) for p in (Path.home()/".julia"/"juliaup").glob("julia-1.12.6*/bin/julia.exe")]
    julia = next((p for p in candidates if p and Path(p).is_file()), None)
    memory=None
    if os.name=="posix" and hasattr(os,"sysconf"):
        memory=os.sysconf("SC_PHYS_PAGES")*os.sysconf("SC_PAGE_SIZE")
        limit=Path("/sys/fs/cgroup/memory.max")
        if limit.is_file():
            value=limit.read_text().strip()
            if value.isdigit(): memory=min(memory,int(value))
    docker=Path("/.dockerenv").is_file()
    ready=bool(julia) and (not docker or memory is None or memory>=6*1024**3)
    note=("Docker has less than 6 GiB of reported memory. For full generation, allocate 8 GB or more to Docker Desktop and restart this service. Existing data/export still work."
          if julia and not ready else "Julia found. New numerical output still requires its own acceptance checks." if julia else
          "This lightweight edition uses existing data. Start the solver edition for numerical generation.")
    return dict(python=sys.executable, numpy=np.__version__, h5py=h5py.__version__, julia=julia,
        required_julia="1.12.6", engine=str(ENGINE), release=str(RELEASE), outputs=str(OUTPUTS),
        depot=os.environ.get("JULIA_DEPOT_PATH",str(ROOT/"cache"/"julia-packages")), references=str(ROOT/"cache"/"references"),
        memory_bytes=memory,container=docker,generation_ready=ready,generation_note=note)


def launch_solver():
    """Start an ordinary, fully qualified pipeline run; never mutate the accepted pilot."""
    runtime = environment()
    if not runtime["julia"]:
        raise RuntimeError("Julia 1.12.6 was not found. See Help > Generating another dataset.")
    if not runtime["generation_ready"]:
        raise RuntimeError(runtime["generation_note"])
    version = subprocess.run([runtime["julia"], "--startup-file=no", "--version"], capture_output=True, text=True, check=True)
    if "1.12.6" not in version.stdout:
        raise RuntimeError("This numerical baseline needs Julia 1.12.6. Other versions require requalification.")
    if not (Path(runtime["depot"])/"packages").is_dir():
        raise RuntimeError("Julia packages are not set up. Run tools/SET UP JULIA.cmd, then try again.")
    destination = new_output("solver-runs", "validated-pilot")
    configuration = ENGINE/"config"/"training-pilot.toml"
    arguments = [runtime["julia"], "--startup-file=no", "--compiled-modules=existing", "--threads=1",
        "--math-mode=ieee", "--check-bounds=yes", f"--project={ENGINE}",
        str(ENGINE/"scripts"/"duffing.jl"), "all", "--config", str(configuration), "--output", str(destination)]
    if (ROOT/"cache"/"references"/"references.json").is_file():
        arguments += ["--cache", str(ROOT/"cache"/"references")]
    env = os.environ.copy()
    env.update(JULIA_DEPOT_PATH=runtime["depot"], JULIA_PKG_PRECOMPILE_AUTO="0", JULIA_NUM_PRECOMPILE_TASKS="2", DUFFING_PYTHON=sys.executable)
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with (destination/"progress.log").open("x",encoding="utf-8") as log, (destination/"details.log").open("x",encoding="utf-8") as errors:
        process = subprocess.Popen(arguments, cwd=ROOT, env=env, stdout=log, stderr=errors, creationflags=flags,
                                   start_new_session=os.name != "nt")
    write_json(destination/"job.json", dict(pid=process.pid, arguments=arguments,
        started_utc=datetime.now(timezone.utc).isoformat(), output=str(destination),
        policy="A job record is not proof of success. Require the child run's matching ACCEPTED.json and all three PASS gates."))
    return destination, process


def solver_status(destination, process):
    """A live process or a completed logfile alone cannot certify a dataset."""
    destination = Path(destination)
    children = sorted(destination.glob("run-*"))
    child = children[-1] if children else None
    exit_code = process.poll()
    if exit_code is None:
        return "RUNNING", child
    if exit_code == 0 and child and (child/"ACCEPTED.json").is_file():
        marker, manifest = read_json(child/"ACCEPTED.json"), read_json(child/"manifest.json")
        if marker.get("manifest_sha256") == sha(child/"manifest.json") and marker.get("status") == "PASS" and all(
                manifest.get(k) == "PASS" for k in ("software", "numerical", "dataset")):
            return "ACCEPTED", child
    return "INCOMPLETE", child


def stop_solver(destination, process):
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
            capture_output=True, check=True, creationflags=subprocess.CREATE_NO_WINDOW)
    else:
        os.killpg(process.pid, signal.SIGTERM)
    write_json(Path(destination)/"STOPPED.json", dict(status="STOPPED_BY_USER",
        stopped_utc=datetime.now(timezone.utc).isoformat(),
        meaning="The owned solver process was stopped. Preserve partial results as diagnostics; this marker does not certify a dataset."))
