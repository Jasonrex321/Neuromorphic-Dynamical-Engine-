"""Retrain the frozen GRU's first seed from scratch and compare it with the frozen checkpoint.

This is the first planned check in protocol.json. It runs in a new process, rebuilds the training set from
the cached development pools, trains with the frozen settings, seed and number of epochs, and compares the
weights and the development probabilities with the saved checkpoint. It writes retrain_check.json and does
not touch the checkpoints.
"""
import hashlib
import json
import platform
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "scaled-search"), str(HERE)]

import numpy as np
import torch

import experiments as E
import search as S


def main():
    protocol = json.loads((HERE / "protocol.json").read_text())
    frozen = protocol["gru"]
    path, digest = next(iter(frozen["checkpoints"].items()))
    assert hashlib.sha256((HERE / path).read_bytes()).hexdigest() == digest
    seed = int(Path(path).stem.rsplit("_", 1)[1])
    cfg = replace(S.Config(**frozen["cfg"]), augmentation=False)

    E.worker_init()
    train = E.training_record(E.POOLS, frozen["training"])
    model, info = S.fit(cfg, {"train": train, "select": E.DEV["select"]}, seed, E.EPOCHS)
    reference = S.Model(cfg)
    reference.load_state_dict(torch.load(HERE / path, weights_only=True))
    reference.eval()

    new, old = model.state_dict(), reference.state_dict()
    weights = {k: float((new[k].double() - old[k].double()).abs().max()) for k in old}
    probabilities = {}
    for split, record in E.DEV.items():
        a, b = S.probability(model, record), S.probability(reference, record)
        ok = record["available"]
        probabilities[split] = float(np.abs(a[ok] - b[ok]).max())
    report = dict(checkpoint=path, seed=seed, epochs=E.EPOCHS, training=frozen["training"],
                  train_trajectories=int(len(train["available"])), best_epoch=info["epoch"],
                  seconds=round(info["seconds"], 1),
                  weights_identical=all(torch.equal(new[k], old[k]) for k in old),
                  max_weight_difference=max(weights.values()),
                  max_probability_difference=probabilities,
                  versions=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__))
    (HERE / "retrain_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=1))
    if max(probabilities.values()) > 1e-6:
        raise SystemExit("the retrained network differs from the frozen checkpoint")


if __name__ == "__main__":
    main()
