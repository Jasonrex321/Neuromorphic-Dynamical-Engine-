"""Two-choice competition model (Phase 0, Team Owen + Pranav).

Two choices push each other down, the active choice slowly gets tired, and a
small smooth random signal makes the switching times irregular.

The equations and starter settings are copied from the "Build recipe" in the
team's Phase 0 objectives. Do not change the equations without team agreement;
change settings through the `Settings` object instead.

The update loop is written in plain Python on purpose, one line per line of
the recipe, so that a person can read it and check it by hand.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Settings:
    """Every number needed to repeat a run exactly. Defaults are the starter settings."""

    dt: float = 0.005          # size of one time step
    total_time: float = 200.0  # length of the run
    fast_time: float = 0.05    # how quickly a choice reacts (small = fast)
    tired_time: float = 4.0    # how slowly tiredness builds and fades (large = slow)
    noise_time: float = 0.08   # how smooth the random signal is
    slope: float = 0.12        # smaller = more all-or-nothing activity
    base_input: float = 0.70   # drive given to both choices
    inhibition: float = 2.0    # how hard each choice pushes the other down
    tiredness: float = 1.5     # how strongly tiredness holds a choice back
    noise_size: float = 0.08   # strength of the random signal (0 = no randomness)
    bias: float = 0.0          # positive helps Choice 1, negative helps Choice 2
    seed: int = 7              # random seed; same seed = same run
    v1_start: float = 0.10
    v2_start: float = -0.10
    a1_start: float = 0.0
    a2_start: float = 0.0
    n1_start: float = 0.0
    n2_start: float = 0.0
    save_every: int = 10       # keep one point every this many updates

    def changed(self, **changes) -> "Settings":
        """Return a copy with some settings replaced."""
        return replace(self, **changes)

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def n_steps(self) -> int:
        return round(self.total_time / self.dt)

    @property
    def save_dt(self) -> float:
        """Time between two saved points."""
        return self.dt * self.save_every


def activity(v: float, slope: float) -> float:
    """Turn `v` into an activity between 0 (off) and 1 (fully on).

    This is 1 / (1 + exp(-v / slope)). The two branches give the same number;
    the second one only avoids a floating-point overflow when v is very negative.
    """
    x = v / slope
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def simulate(s: Settings) -> dict[str, np.ndarray]:
    """Run the model once and return the saved traces.

    Saved points: the starting state (t = 0) and then the state after every
    `save_every` updates, so the starter settings give 4001 points.

    Returned arrays: t, y1, y2, v1, v2, a1, a2, n1, n2.
    """
    n_steps = s.n_steps
    if abs(n_steps * s.dt - s.total_time) > 1e-9:
        raise ValueError("total_time must be a whole number of dt steps")
    if n_steps % s.save_every != 0:
        raise ValueError("number of steps must be a multiple of save_every")

    # All random numbers for the run are drawn up front from one seeded
    # generator: row k holds the two numbers used in update k (n1 first, n2
    # second). They are drawn even when noise_size is 0, so switching noise
    # off never changes which random numbers a seed produces.
    rng = np.random.default_rng(s.seed)
    random_numbers = rng.standard_normal((n_steps, 2)).tolist()

    v1, v2 = s.v1_start, s.v2_start
    a1, a2 = s.a1_start, s.a2_start
    n1, n2 = s.n1_start, s.n2_start

    input1 = s.base_input + s.bias
    input2 = s.base_input - s.bias
    noise_decay = s.dt / s.noise_time
    noise_kick = math.sqrt(2.0 * s.dt / s.noise_time)

    n_saved = n_steps // s.save_every + 1
    saved = np.empty((n_saved, 9))
    row = 0

    for step in range(n_steps):
        y1 = activity(v1, s.slope)
        y2 = activity(v2, s.slope)

        if step % s.save_every == 0:
            saved[row] = (step * s.dt, y1, y2, v1, v2, a1, a2, n1, n2)
            row += 1

        # Everything on the right-hand side is an OLD value.
        change_v1 = (-v1 + input1 - s.inhibition * y2 - s.tiredness * a1 + s.noise_size * n1) / s.fast_time
        change_v2 = (-v2 + input2 - s.inhibition * y1 - s.tiredness * a2 + s.noise_size * n2) / s.fast_time
        change_a1 = (-a1 + y1) / s.tired_time
        change_a2 = (-a2 + y2) / s.tired_time
        r1, r2 = random_numbers[step]
        new_n1 = n1 - noise_decay * n1 + noise_kick * r1
        new_n2 = n2 - noise_decay * n2 + noise_kick * r2

        v1 = v1 + s.dt * change_v1
        v2 = v2 + s.dt * change_v2
        a1 = a1 + s.dt * change_a1
        a2 = a2 + s.dt * change_a2
        n1, n2 = new_n1, new_n2

    saved[row] = (n_steps * s.dt, activity(v1, s.slope), activity(v2, s.slope), v1, v2, a1, a2, n1, n2)

    names = ("t", "y1", "y2", "v1", "v2", "a1", "a2", "n1", "n2")
    return {name: saved[:, k].copy() for k, name in enumerate(names)}
