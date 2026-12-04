"""! @file
@brief Score complete sensor windows with compiled RK4 and the locked Chebyshev GRU.
"""

import argparse
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch

import experiment as base
import physics_timing_warning as physics
import transition_features as dynamics
import transition_study as study
from upgrade_study import forecast_integrators

ARM = "cheb_stt_gru"
BATCH = 512


@dataclass(frozen=True)
class WarningBatch:
    """! @brief Aligned scores and physics outputs for a batch of forecast origins.

    @details Unavailable origins have NaNs in numeric outputs and false flags.
    The threshold flag is per origin. An episode begins on a rising edge.
    """

    available: np.ndarray
    probability: np.ndarray
    threshold_met: np.ndarray
    central: np.ndarray
    first_entry: np.ndarray


class CompiledWarning:
    """! @brief Apply the frozen Chebyshev model to causal displacement windows."""

    def __init__(self, models, normalization, threshold):
        """! @brief Store a checkpoint ensemble and its training normalization."""
        self.models = tuple(models)
        self.center = float(normalization["center"])
        self.scale = float(normalization["scale"])
        mean = np.array(normalization["mean"], dtype=np.float64, copy=True)
        covariance = np.array(normalization["covariance"], dtype=np.float64, copy=True)
        self.prior = mean, covariance
        self.threshold = float(threshold)
        if (
            not self.models
            or not np.isfinite((self.center, self.scale)).all()
            or self.scale <= 0
        ):
            raise ValueError(
                "Expected models and finite normalization with positive scale"
            )
        if mean.shape != (2,) or covariance.shape != (2, 2):
            raise ValueError("Expected a two-state prior and covariance")
        if not np.isfinite(mean).all() or not np.isfinite(covariance).all():
            raise ValueError("Expected a finite prior")
        if not np.allclose(covariance, covariance.T, rtol=1e-12, atol=1e-14):
            raise ValueError("Expected a symmetric prior covariance")
        if np.linalg.eigvalsh(covariance)[0] < 0:
            raise ValueError("Expected a positive semidefinite prior covariance")
        if not (0 <= self.threshold <= 1 or self.threshold == np.inf):
            raise ValueError("Expected a probability threshold or positive infinity")

    @classmethod
    def from_run(cls, directory):
        """! @brief Restore the Chebyshev arm after checking protocol and checkpoint hashes.

        @param directory Upgrade-study directory containing its lock, protocol and checkpoints.
        @return Model ensemble ready for CPU inference.
        @exception ValueError A protocol or checkpoint fails its recorded fingerprint.
        """
        directory = Path(directory)
        lock = json.loads((directory / "lock.json").read_bytes())
        protocol_bytes = (directory / "protocol.json").read_bytes()
        if hashlib.sha256(protocol_bytes).hexdigest() != lock["protocol_sha256"]:
            raise ValueError("Upgrade protocol checksum mismatch")
        protocol = json.loads(protocol_bytes)
        checkpoints = lock["checkpoints"][ARM]
        seeds = protocol["seeds"]
        if not seeds or any(type(seed) is not int for seed in seeds):
            raise ValueError("Expected integer initialization seeds in the protocol")
        names = [f"{ARM}_{seed}.pt" for seed in seeds]
        if len(set(names)) != len(names) or set(checkpoints) != set(names):
            raise ValueError("Chebyshev checkpoints do not match the protocol seeds")
        models = []
        for name in names:
            checkpoint = (directory / name).read_bytes()
            if hashlib.sha256(checkpoint).hexdigest() != checkpoints[name]:
                raise ValueError(f"Checkpoint checksum mismatch: {name}")
            state = torch.load(
                BytesIO(checkpoint), map_location="cpu", weights_only=True
            )
            model = study.ConditionedGRU()
            model.load_state_dict(state)
            models.append(model.eval())
        return cls(models, lock["normalization"], lock["thresholds"][ARM])

    def predict(self, readings, phase, config, previous_well=None):
        """! @brief Estimate the current state, forecast with RK4 and score each window.

        @param readings Causal displacement windows with shape (origins, 16), oldest first.
        @param phase Drive phase at the most recent reading, in radians, shape (origins,).
        @param config Damping, drive amplitude and positive drive angular frequency.
        @param previous_well Well signs just before each window, using zero when unknown.
        @return WarningBatch with useful-lead probability, central paths and 17-bin histograms.
        @exception ValueError Input shapes, signs or physical parameters are invalid.
        """
        readings = np.asarray(readings, dtype=np.float64)
        phase = np.asarray(phase, dtype=np.float64)
        config = np.asarray(config, dtype=np.float64)
        if (
            readings.ndim != 2
            or readings.shape[1] != base.HISTORY
            or phase.shape != readings.shape[:1]
        ):
            raise ValueError(
                "Expected (origins, 16) readings and one current phase per origin"
            )
        if config.shape != (3,) or not np.isfinite(config).all() or config[2] <= 0:
            raise ValueError(
                "Expected finite damping, drive and positive angular frequency"
            )
        if not np.isfinite(phase).all():
            raise ValueError("Expected finite drive phases")
        previous = (
            np.zeros(len(readings), dtype=np.int8)
            if previous_well is None
            else np.asarray(previous_well)
        )
        if previous.shape != phase.shape or not np.isin(previous, (-1, 0, 1)).all():
            raise ValueError("Expected one previous well sign (-1, 0, or 1) per origin")

        cores = np.empty_like(readings, dtype=np.int8)
        well = previous.astype(np.int8)
        present = np.isfinite(readings)
        for index in range(base.HISTORY):
            well = np.where(
                present[:, index], physics.visit(readings[:, index], well), well
            )
            cores[:, index] = well
        available = (well != 0) & present.all(axis=1)
        probability = np.full(len(readings), np.nan)
        central = np.full((len(readings), base.LEAD_MAX), np.nan)
        first_entry = np.full((len(readings), base.LEAD_MAX + 1), np.nan)
        active = np.flatnonzero(available)
        for start in range(0, len(active), BATCH):
            indices = active[start : start + BATCH]
            window, angle, side = readings[indices], phase[indices], well[indices]
            mean, covariance = dynamics.posterior(
                window, angle, config, study.NOISE * self.scale, self.prior
            )
            path, histogram = forecast_integrators.forecast(
                mean, covariance, angle, side, config
            )
            central[indices], first_entry[indices] = path, histogram
            angles = angle[:, None] + base.HISTORY_OFFSETS * dynamics.ANGLE_STEP
            history = np.stack(
                (
                    (window - self.center) / self.scale,
                    np.cos(angles),
                    np.sin(angles),
                    present[indices],
                    cores[indices],
                ),
                axis=2,
            )
            context = (config - study.NOMINAL) / study.SPREAD
            history = np.concatenate(
                (history, np.broadcast_to(context, (*window.shape, 3))), axis=2
            )
            record = {
                "history": history.astype(np.float32),
                "central": (path * (-side[:, None]) / self.scale).astype(np.float32),
                "forecasts": {
                    "cheb_stt": np.column_stack(
                        (
                            histogram[:, : base.LEAD_MIN - 1].sum(axis=1),
                            histogram[:, base.LEAD_MIN - 1 : base.LEAD_MAX].sum(axis=1),
                            histogram[:, base.LEAD_MAX],
                        )
                    ).astype(np.float32)
                },
            }
            inputs = study.model_inputs(record, ARM)
            with torch.inference_mode():
                scores = [
                    model(*inputs).softmax(1)[:, 1].numpy() for model in self.models
                ]
            values = np.mean(scores, axis=0, dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError("Chebyshev model returned a nonfinite score")
            probability[indices] = values
        return WarningBatch(
            available, probability, probability >= self.threshold, central, first_entry
        )


def main():
    """! @brief Read forecast inputs as JSON and emit one JSON result per origin."""
    parser = argparse.ArgumentParser(
        description="Score Duffing windows with compiled RK4 and the Chebyshev GRU."
    )
    parser.add_argument(
        "run", type=Path, help="Directory with frozen protocol, lock and checkpoints"
    )
    parser.add_argument(
        "input",
        type=Path,
        help="JSON with readings, phase, config and optional previous_well",
    )
    parser.add_argument(
        "--threads", type=int, default=2, help="CPU threads for the recurrent readout"
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    data = json.loads(args.input.read_bytes())
    engine = CompiledWarning.from_run(args.run)
    result = engine.predict(**data)
    rows = [
        {
            "available": bool(valid),
            "threshold_met": bool(threshold),
            "probability": float(probability) if valid else None,
            "central": central.tolist() if valid else None,
            "first_entry": first_entry.tolist() if valid else None,
        }
        for valid, threshold, probability, central, first_entry in zip(
            result.available,
            result.threshold_met,
            result.probability,
            result.central,
            result.first_entry,
            strict=True,
        )
    ]
    print(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    main()
