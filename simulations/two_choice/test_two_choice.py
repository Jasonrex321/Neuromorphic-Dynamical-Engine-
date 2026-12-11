"""Checks for the two-choice model.

Run from the repository root or from this folder (takes a few seconds):

    python simulations/two_choice/test_two_choice.py

These tests check that the code does what the recipe says. They do not check
that the recipe is good biology.
"""
from __future__ import annotations

import math
import unittest

import numpy as np

from measure import find_dwells, label_winners, summarise
from model import Settings, activity, simulate

STARTER = Settings()


class ActivityFunction(unittest.TestCase):
    def test_matches_the_recipe_formula(self):
        for v in (-0.5, -0.1, 0.0, 0.05, 0.1, 0.7):
            self.assertAlmostEqual(activity(v, 0.12), 1.0 / (1.0 + math.exp(-v / 0.12)), places=14)

    def test_half_at_zero_and_stays_between_0_and_1(self):
        self.assertEqual(activity(0.0, 0.12), 0.5)
        self.assertEqual(activity(-1000.0, 0.12), 0.0)  # would overflow in the naive formula
        self.assertEqual(activity(1000.0, 0.12), 1.0)


class UpdateRule(unittest.TestCase):
    def test_first_updates_match_a_separate_hand_written_copy_of_the_recipe(self):
        s = Settings(total_time=0.1, save_every=1, bias=0.05, seed=3)  # 20 updates, every one saved
        trace = simulate(s)

        rng = np.random.default_rng(s.seed)
        v1, v2, a1, a2, n1, n2 = 0.10, -0.10, 0.0, 0.0, 0.0, 0.0
        for k in range(s.n_steps):
            y1 = 1 / (1 + math.exp(-v1 / s.slope))
            y2 = 1 / (1 + math.exp(-v2 / s.slope))
            for name, value in (("y1", y1), ("y2", y2), ("v1", v1), ("v2", v2), ("a1", a1), ("a2", a2), ("n1", n1), ("n2", n2)):
                self.assertAlmostEqual(trace[name][k], value, places=12, msg=f"{name} at update {k}")
            input1 = s.base_input + s.bias
            input2 = s.base_input - s.bias
            change_v1 = (-v1 + input1 - s.inhibition * y2 - s.tiredness * a1 + s.noise_size * n1) / s.fast_time
            change_v2 = (-v2 + input2 - s.inhibition * y1 - s.tiredness * a2 + s.noise_size * n2) / s.fast_time
            change_a1 = (-a1 + y1) / s.tired_time
            change_a2 = (-a2 + y2) / s.tired_time
            new_n1 = n1 + s.dt * (-n1 / s.noise_time) + math.sqrt(2 * s.dt / s.noise_time) * rng.standard_normal()
            new_n2 = n2 + s.dt * (-n2 / s.noise_time) + math.sqrt(2 * s.dt / s.noise_time) * rng.standard_normal()
            v1, v2 = v1 + s.dt * change_v1, v2 + s.dt * change_v2
            a1, a2 = a1 + s.dt * change_a1, a2 + s.dt * change_a2
            n1, n2 = new_n1, new_n2

    def test_starter_run_has_40000_updates_and_4001_saved_points(self):
        self.assertEqual(STARTER.n_steps, 40_000)
        trace = simulate(STARTER)
        self.assertEqual(len(trace["t"]), 4001)
        self.assertEqual(trace["t"][0], 0.0)
        self.assertAlmostEqual(trace["t"][-1], 200.0)
        self.assertAlmostEqual(trace["t"][1] - trace["t"][0], STARTER.save_dt)


class Reproducibility(unittest.TestCase):
    def test_same_seed_gives_exactly_the_same_run(self):
        first, second = simulate(STARTER), simulate(STARTER)
        for name in first:
            self.assertTrue(np.array_equal(first[name], second[name]), name)

    def test_different_seeds_give_different_runs(self):
        self.assertFalse(np.array_equal(simulate(STARTER)["y1"], simulate(STARTER.changed(seed=8))["y1"]))

    def test_without_randomness_the_seed_does_not_matter(self):
        quiet = STARTER.changed(noise_size=0.0)
        self.assertTrue(np.array_equal(simulate(quiet)["y1"], simulate(quiet.changed(seed=99))["y1"]))


class RandomSignal(unittest.TestCase):
    def test_noise_has_mean_near_0_and_standard_deviation_near_1(self):
        n1 = simulate(STARTER.changed(total_time=2000.0))["n1"]
        # With Euler steps the exact long-run variance is 1 / (1 - dt / (2 * noise_time)) = 1.032.
        self.assertAlmostEqual(float(np.mean(n1)), 0.0, delta=0.05)
        self.assertAlmostEqual(float(np.var(n1)), 1.032, delta=0.08)


class WinnerAndDwell(unittest.TestCase):
    def test_winner_rule_uses_the_0_20_margin(self):
        y1 = np.array([0.9, 0.5, 0.1, 0.60, 0.40])
        y2 = np.array([0.1, 0.5, 0.9, 0.40, 0.61])
        self.assertEqual(label_winners(y1, y2).tolist(), [1, 0, 2, 0, 2])

    def test_dwells_on_a_hand_made_sequence(self):
        #         first dwell | complete dwell of 2 | complete dwell of 1 with one dip | last dwell
        labels = [1, 1, 0,      2, 2, 2, 0,           1, 1, 0, 1,                        2, 2]
        dwells = find_dwells(np.array(labels), save_dt=0.05)
        self.assertEqual([d["choice"] for d in dwells], [1, 2, 1, 2])
        self.assertEqual([d["complete"] for d in dwells], [False, True, True, False])
        self.assertEqual([round(d["duration"], 2) for d in dwells], [0.10, 0.15, 0.15, 0.10])
        self.assertEqual([d["returns"] for d in dwells], [0, 0, 1, 0])

    def test_transition_time_is_not_counted_as_winning(self):
        labels = np.array([1, 0, 0, 2, 2, 0, 1, 1, 1, 0, 2])
        y1 = np.where(labels == 1, 1.0, np.where(labels == 2, 0.0, 0.5))
        y2 = np.where(labels == 2, 1.0, np.where(labels == 1, 0.0, 0.5))
        m = summarise(y1, y2, save_dt=1.0)
        self.assertAlmostEqual(m["frac_choice1"] + m["frac_choice2"] + m["frac_no_winner"], 1.0)
        self.assertAlmostEqual(m["frac_no_winner"], 4 / 11)
        self.assertEqual(m["n_dwells"], 2)          # the first and last dwell are left out
        self.assertAlmostEqual(m["mean_dwell"], 2.5)  # dwells of 2 and 3 points


class StarterBehaviour(unittest.TestCase):
    """The 'when you are finished' list, as pass/fail checks at the starter settings."""

    def measure(self, **changes) -> dict:
        s = STARTER.changed(**changes)
        trace = simulate(s)
        return summarise(trace["y1"], trace["y2"], s.save_dt)

    def test_step1_competition_only_one_choice_suppresses_the_other(self):
        m = self.measure(tiredness=0.0, noise_size=0.0)
        self.assertGreater(m["frac_choice1"], 0.99)
        self.assertEqual(m["n_switches"], 0)

    def test_step2_tiredness_gives_regular_switching(self):
        m = self.measure(noise_size=0.0)
        self.assertGreater(m["n_switches"], 20)
        self.assertLess(m["cv_dwell"], 0.05)

    def test_step3_randomness_makes_switch_times_irregular(self):
        m = self.measure()
        self.assertGreater(m["n_switches"], 20)
        self.assertGreater(m["cv_dwell"], 0.10)
        self.assertEqual(m["frac_both_high"], 0.0)
        self.assertGreater(m["frac_choice1"] + m["frac_choice2"], 0.95)

    def test_step4_bias_favours_the_matching_choice(self):
        toward_1, toward_2 = self.measure(bias=0.10), self.measure(bias=-0.10)
        self.assertGreater(toward_1["frac_choice1"], toward_1["frac_choice2"] + 0.1)
        self.assertGreater(toward_2["frac_choice2"], toward_2["frac_choice1"] + 0.1)

    def test_without_competition_there_is_usually_no_clear_winner(self):
        self.assertGreater(self.measure(inhibition=0.0)["frac_no_winner"], 0.5)

    def test_without_tiredness_nothing_switches(self):
        self.assertEqual(self.measure(tiredness=0.0)["n_switches"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
