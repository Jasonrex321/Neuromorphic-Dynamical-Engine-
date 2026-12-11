"""Check the re-test: hashes, a replay of every rule, the independent rescoring and a recomputation of the scores.

  1. protocol.json is the file results.json names; the sources and GRU checkpoints match the hashes it records;
     the frozen knobs and calibration are the ones in the development files
  2. every rule, replayed with the extended study's alerts.py from the saved scores, gives the saved counts
  3. rescore.py: the independent alert counting agrees cell by cell, and on the primary interval
  4. in a new process, the physics scores (tuned, hybrid, ext) of the primary condition are recomputed from the
     cached readings and compared with the saved ones; the GRU probabilities too, if the cached features exist
Step 4 needs the data cache (data/retest_*.npz); it is skipped, and reported as skipped, without it.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
EVO = SRC.parent
EXT = EVO / "extended-study"
HERE = Path(os.environ.get("PHYSICS_TUNING_OUT", SRC))
sys.path[:0] = [str(EVO), str(EVO / "scaled-search"), str(EXT), str(SRC)]

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


RECOMPUTE = """
import json, os, sys
import numpy as np
sys.path[:0] = {path!r}
import torch
import inputs as I, physics as P, search as S
torch.set_num_threads(1)
protocol = json.loads(open({protocol!r}).read())
saved = np.load({scores!r})
condition, part = protocol["primary"]["condition"].split("/")
key = f"{{condition}}_{{part}}"
rec = I.load(f"retest_{{part}}_{{condition}}")
flat, extra = P.score(rec, P.from_dict(protocol["physics"]["knobs"]), features=True)
model = P.Calibration.from_json(protocol["hybrid"]["calibration"])
fresh = dict(tuned=P.unpack(flat, rec), hybrid=P.unpack(model(flat, extra), rec),
             ext=P.unpack(P.score(rec, P.from_dict(protocol["physics_ext"]["knobs"])), rec))
gru_path = I.CACHE / f"retest_{{part}}_{{condition}}_gru.npz"
if gru_path.exists():
    grec = I.load(f"retest_{{part}}_{{condition}}_gru")
    members = []
    for name in protocol["gru"]["checkpoints"]:
        m = S.Model(S.Config(**protocol["gru"]["cfg"]))
        m.load_state_dict(torch.load({ext!r} + "/" + name, weights_only=True))
        members.append(m.eval())
    fresh["gru"] = np.mean([S.probability(m, grec) for m in members], axis=0)
out = {{}}
for name, p in fresh.items():
    old = saved[f"{{key}}_p_{{name}}"]
    new = p.astype(old.dtype)
    out[name] = dict(identical=bool(np.array_equal(new, old, equal_nan=True)), dtype=old.dtype.name,
                     max_abs_difference=float(np.nanmax(np.abs(p - old.astype(np.float64)))))
print(json.dumps(out))
"""


def main():
    import alerts as A
    import inputs as I
    report = {}
    protocol_bytes = (HERE / "protocol.json").read_bytes()
    protocol = json.loads(protocol_bytes)
    results = json.loads((HERE / "results.json").read_text())

    # 1. hashes and frozen settings
    checks = {"results.json names protocol.json": results["protocol_sha256"] == hashlib.sha256(protocol_bytes).hexdigest()}
    for name, digest in protocol["source_sha256"].items():
        checks[f"source {name}"] = sha(SRC / name) == digest
    for name, digest in protocol["gru"]["checkpoints"].items():
        checks[f"checkpoint {name}"] = sha(EXT / name) == digest
    ext = json.loads((EXT / "protocol.json").read_text())
    checks["GRU setup carried over unchanged"] = protocol["gru"] == ext["gru"] and all(
        protocol["rules"][n] == ext["rules"][n] for n in protocol["rules"] if n.startswith("gru_"))
    calibration = json.loads((HERE / "calibration.json").read_text())
    checks["calibration is calibration.json"] = calibration["model"] == protocol["hybrid"]["calibration"]
    checks["knobs are the ones calibrated"] = calibration["knobs"] == protocol["physics"]["knobs"]
    report["hashes"] = checks

    # 2. replay with alerts.py
    saved = np.load(HERE / "scores.npz")
    replay = dict(cells=0, identical=0)
    for label in results["results"]:
        key = label.replace("/", "_")
        rec = {k: saved[f"{key}_rows_{k}"] for k in I.ROW_KEYS}
        p = {name.removeprefix(f"{key}_p_"): {"t": saved[name].astype(np.float64)}
             for name in saved.files if name.startswith(f"{key}_p_")}
        for name, rule in protocol["rules"].items():
            counts, _ = A.score_rule(A.method_scores(rule, p, "t"), rec, rule)
            replay["cells"] += 1
            replay["identical"] += int(np.array_equal(counts, saved[f"{key}_counts_{name}"]))
    report["replay"] = replay
    print("replay with alerts.py:", replay, flush=True)

    # 3. independent rescoring
    import importlib.util  # this study's rescore.py, not the extended study's, which comes first on sys.path
    spec = importlib.util.spec_from_file_location("retest_rescore", SRC / "rescore.py")
    rescore = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rescore)
    (HERE / "rescore.json").unlink(missing_ok=True)
    rescore.main()
    report["rescore"] = {k: v for k, v in json.loads((HERE / "rescore.json").read_text()).items() if k != "differences"}

    # 4. recomputation in a new process
    condition, part = protocol["primary"]["condition"].split("/")
    if (I.CACHE / f"retest_{part}_{condition}.npz").exists():
        code = RECOMPUTE.format(path=[str(EVO), str(EVO / "scaled-search"), str(EXT), str(SRC)], protocol=str(HERE / "protocol.json"),
                                scores=str(HERE / "scores.npz"), ext=str(EXT))
        run = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True)
        report["recompute"] = json.loads(run.stdout.strip().splitlines()[-1])
    else:
        report["recompute"] = "skipped: no data cache"
    print("recompute:", report["recompute"], flush=True)

    passed = all(checks.values()) and replay["identical"] == replay["cells"] and report["rescore"]["passed"] \
        and (isinstance(report["recompute"], str) or all(v["identical"] for v in report["recompute"].values()))
    report["passed"] = bool(passed)
    (HERE / "verify.json").write_text(json.dumps(report, indent=2) + "\n")
    for k, v in checks.items():
        if not v:
            print("FAILED:", k)
    print("PASSED" if passed else "FAILED")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
