"""! @file
@brief Regression tests for the compiled Duffing ensemble forecast.
"""

import unittest
from unittest.mock import patch

import numpy as np

import experiment as base
import transition_features as legacy
from upgrade_study import forecast_integrators as compiled


class ForecastIntegratorTests(unittest.TestCase):
    """! @brief Verify the public default, probability reduction and input contracts."""

    def setUp(self):
        """! @brief Prepare distinct driving phases and symmetric state estimates."""
        self.inputs = {
            "mean": np.array([[-0.75, 0.7], [0.68, -0.49], [0.45, 0.06]]),
            "covariance": np.array(
                [
                    [[0.08, 0.02], [0.02, 0.06]],
                    [[0.09, -0.01], [-0.01, 0.05]],
                    [[0.055, 0.01], [0.01, 0.04]],
                ]
            ),
            "phase": np.array([0.3, 2.0, 4.6]),
            "well": np.array([-1, 1, 1]),
            "config": (0.224, 0.33, 1.15),
        }

    def test_rollout_matches_legacy_rk4(self):
        """! @brief Compare both state components at every tick and member."""
        state = np.array(
            [
                [[-0.8, -0.3, -0.5], [0.4, 0.7, 1.2], [0.9, 0.1, 1.0]],
                [[0.44, 0.1, -0.2], [-0.3, 0.1, -0.2], [0.3, 0.5, -0.1]],
            ]
        )
        phase, config = self.inputs["phase"], self.inputs["config"]
        initial = state.transpose(1, 0, 2).copy()
        for substeps in (1, 4, 8):
            with self.subTest(substeps=substeps):
                expected = [initial]
                for tick in base.FORECAST_OFFSETS:
                    angle = phase[:, None] + (tick - 1) * legacy.ANGLE_STEP
                    expected.append(
                        legacy.advance(expected[-1], angle, config, substeps)
                    )
                actual = compiled.integrate(state, phase, config, substeps=substeps)
                np.testing.assert_allclose(
                    actual,
                    np.asarray(expected).transpose(0, 2, 1, 3),
                    rtol=0,
                    atol=2e-13,
                )
                np.testing.assert_array_equal(actual[0], state)

    def test_forecast_matches_frozen_chebyshev_and_direct(self):
        """! @brief Compare the compiled forecasts with the archived feature algorithm."""
        mean, covariance, phase, well, config = (
            self.inputs[name]
            for name in ("mean", "covariance", "phase", "well", "config")
        )
        expected_central, expected_probabilities, _ = legacy.forecast(
            mean, covariance, phase, well, config, reference=True
        )
        for chebyshev, name in ((True, "cheb_stt"), (False, "direct")):
            with self.subTest(chebyshev=chebyshev):
                central, histogram = compiled.forecast(
                    **self.inputs, chebyshev=chebyshev
                )
                _, explicit_rk4 = compiled.forecast(
                    **self.inputs, method="rk4", chebyshev=chebyshev
                )
                cutoff = base.LEAD_MIN - 1
                aggregated = np.column_stack(
                    (
                        histogram[:, :cutoff].sum(axis=1),
                        histogram[:, cutoff:-1].sum(axis=1),
                        histogram[:, -1],
                    )
                )
                np.testing.assert_allclose(
                    central, expected_central, rtol=0, atol=2e-13
                )
                np.testing.assert_array_equal(histogram, explicit_rk4)
                np.testing.assert_array_equal(aggregated, expected_probabilities[name])
                self.assertGreater(histogram[:, :-1].sum(), 0)

    def test_hysteresis_and_first_entry(self):
        """! @brief Include exact threshold equality, reentry and gap hysteresis."""
        core = base.CORE
        inner = np.nextafter(-core, 0)
        initial = np.array([core, -core, 0.0, 0.0])
        path = np.array(
            [
                [-core, -core, inner, core],
                [core, core, -core, 0.0],
                [-core, -core, core, inner],
            ]
        )
        reverse = -path
        reverse[1, -1] = core
        initial = np.stack((initial, -initial))
        positions = np.stack((path, reverse), axis=1)
        well = np.array([1, -1])
        expected_ticks = np.array([[1, 3, 2, 0], [1, 3, 2, 2]])
        expected_probabilities = np.array(
            [[0.25, 0.25, 0.25, 0.25], [0.25, 0.5, 0.25, 0]]
        )
        np.testing.assert_array_equal(
            compiled.first_entries(positions, initial, well), expected_ticks
        )
        np.testing.assert_array_equal(
            compiled._entry_histogram(positions, initial, well), expected_probabilities
        )

    def test_empty_origins_and_zero_ticks(self):
        """! @brief Empty batches and zero-duration rollouts retain their declared axes."""
        empty = self.inputs | {
            name: self.inputs[name][:0]
            for name in ("mean", "covariance", "phase", "well")
        }
        central, histogram = compiled.forecast(**empty)
        self.assertEqual(central.shape, (0, base.LEAD_MAX))
        self.assertEqual(histogram.shape, (0, base.LEAD_MAX + 1))
        initial = self.inputs["mean"].T[:, :, None]
        np.testing.assert_array_equal(
            compiled.integrate(
                initial, self.inputs["phase"], self.inputs["config"], ticks=0
            ),
            initial[None],
        )

    def test_unsigned_well_does_not_wrap_target(self):
        """! @brief A positive observed well predicts a signed negative target."""
        inputs = {
            "mean": [[0.55, -0.9]],
            "covariance": 1e-4 * np.eye(2)[None],
            "phase": [1.0],
            "config": self.inputs["config"],
        }
        _, signed = compiled.forecast(**inputs, well=np.array([1], dtype=np.int8))
        _, unsigned = compiled.forecast(**inputs, well=np.array([1], dtype=np.uint8))
        self.assertGreater(signed[0, :-1].sum(), 0)
        np.testing.assert_array_equal(unsigned, signed)

    def test_validate_forecast_inputs(self):
        """! @brief Reject malformed inputs before producing a probability histogram."""
        cases = (
            ({"mean": np.zeros(2)}, "mean"),
            ({"covariance": np.eye(2)}, "covariance"),
            ({"phase": [0.1]}, "phase"),
            ({"phase": [0.1, np.nan, 0.2]}, "finite"),
            ({"well": [1, 0, -1]}, "well signs"),
            ({"nodes": np.empty((0, 2))}, "nonempty"),
            ({"nodes": [[0.0, np.inf]]}, "finite sampling nodes"),
            ({"covariance": np.tile([[1.0, 0.1], [0.0, 1.0]], (3, 1, 1))}, "symmetric"),
            ({"covariance": np.tile([[1.0, 0.0], [0.0, np.nan]], (3, 1, 1))}, "finite"),
            ({"config": (0.2, 0.3, 0.0)}, "positive frequency"),
            ({"config": (np.inf, 0.3, 1.2)}, "finite parameters"),
            ({"substeps": 0}, "at least one substep"),
        )
        for changes, message in cases:
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(ValueError, message):
                    compiled.forecast(**(self.inputs | changes))
        with self.assertRaises(np.linalg.LinAlgError):
            compiled.forecast(
                **(
                    self.inputs
                    | {"covariance": np.tile([[1.0, 2.0], [2.0, 1.0]], (3, 1, 1))}
                )
            )

    def test_reject_nonfinite_velocity(self):
        """! @brief Reject a nonfinite terminal velocity even when all positions are finite."""
        trajectory = np.zeros((base.LEAD_MAX + 1, 2, 3, len(legacy.PARTICLES) + 1))
        trajectory[-1, 1, 0, 0] = np.inf
        with patch.object(compiled, "integrate", return_value=trajectory):
            with self.assertRaisesRegex(ValueError, "Nonfinite rollout"):
                compiled.forecast(**self.inputs)


if __name__ == "__main__":
    unittest.main()
