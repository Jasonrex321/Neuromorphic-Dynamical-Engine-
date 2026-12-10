"""Replay Direct Physics 64 on the main jointly trained holdout at matched alert budgets."""
import argparse
from pathlib import Path

import numpy as np
import torch

import run_joint as joint


def predict(row, raw, data, scale, prior):
    record, tensors = data
    observations, context, side = (t.numpy().astype(np.float64) for t in tensors[1:4])
    phase = raw[0][:, 2, None]+joint.base.MONITOR*joint.warning.D.ANGLE_STEP
    context[:, 0] = phase[record["available"]]
    noise = .10*scale
    config = row["config"]
    nodes = joint.warning.NODES64
    score = np.empty(len(side))
    for start in range(0, len(side), 256):
        section = slice(start, start+256)
        angle, well = context[section, 0], side[section]
        mean, cov = joint.warning.D.posterior(observations[section], angle, config, noise, prior)
        chol = np.linalg.cholesky(cov+1e-10*np.eye(2))
        xv = mean[:, None]+nodes @ chol.transpose(0, 2, 1)
        samples = np.concatenate((xv, np.full((*xv.shape[:2], 1), config[0])), axis=2)
        shape = (*samples.shape[:2], joint.HORIZON)
        path, jacobian = np.empty(shape), np.empty((*shape, 3))
        context_batch = np.broadcast_to(context[section, None, :3], samples.shape).copy()
        context_batch[:, :, 1] = config[1]
        context_batch[:, :, 2] = config[2]
        joint.SOLVER(len(samples)*len(nodes), joint.HORIZON, 1, samples, context_batch, path, jacobian)
        last = joint.warning.PHYSICS.visit(xv[:, :, 0], well[:, None])
        first = np.zeros_like(last, dtype=np.int8)
        for tick in range(joint.HORIZON):
            last, first = joint.warning.PHYSICS.record_entry(
                path[:, :, tick], last, first, -well[:, None], tick+1)
        score[section] = (first >= joint.base.LEAD_MIN).mean(1)
    scores = np.full(record["available"].shape, np.nan)
    scores[record["available"]] = score
    return record, scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=joint.ROOT / "reference_cache")
    args = parser.parse_args()
    joint.SOLVER = joint.init_kernel()
    torch.set_num_threads(2)
    rows = joint.get_rows()
    raw_train = np.concatenate([joint.reference(row, "drift", args.cache)[2] for row in rows["train"]])
    center, scale = raw_train[..., 0].mean(), raw_train[..., 0].std(ddof=1)
    start = raw_train[:, joint.base.MONITOR+joint.base.HISTORY_OFFSETS[0]].reshape(-1, 2)
    prior = start.mean(0), np.cov(start.T)
    scores = {}
    for split in ("calibrate", "test"):
        groups = []
        for row in rows[split]:
            raw = joint.reference(row, "drift", args.cache)
            group = joint.make_dataset(row, raw, center, scale, subsample=False)
            groups.append(predict(row, raw, group, scale, prior))
            print(split, row["id"], flush=True)
        records, score = zip(*groups, strict=True)
        scores[split] = ({k: np.concatenate([record[k] for record in records]) for k in records[0]},
                         np.concatenate(score))
    cal_record, cal_score = scores["calibrate"]
    test_record, test_score = scores["test"]
    cal_curve = joint.scan(cal_score, cal_record)
    test_curve = joint.scan(test_score, test_record, [joint.best_threshold(cal_curve, cap)[0]
                                                    for cap in joint.CAL_CAPS])
    result = {}
    for cap in joint.CAL_CAPS:
        threshold, cal = joint.best_threshold(cal_curve, cap)
        stats, leads = joint.warning.score_alerts(test_score, test_record, threshold)
        result[str(cap)] = dict(
            threshold=threshold if np.isfinite(threshold) else None,
            calibration=cal, test=joint.warning.metrics(stats, leads),
            descriptive_test_envelope=joint.best_threshold(test_curve, cap)[1])
    joint.write_results(args.output, result)


if __name__ == "__main__":
    main()
