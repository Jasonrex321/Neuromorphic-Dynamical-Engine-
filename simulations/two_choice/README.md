# Two-choice competition model

Phase 0 small project, Team Owen + Pranav.

A tiny model of two choices competing. Each choice pushes the other down, the active choice slowly gets tired, and a small smooth random signal makes the switching times irregular. An input bias can favour either choice.

This is **not** a quantum model and uses no Duffing data, images, TDA, hypergraphs or learned Koopman models.

**Status:** simulator built, the four build steps run, measurements and plots made. Results are in [report/RESULTS.md](report/RESULTS.md). A person still has to rerun this and check it (see "Rerun it yourself").

## What is in this folder

| File | What it is |
| --- | --- |
| `model.py` | The simulator: the settings and the update rules |
| `measure.py` | The winner rule and the dwell-time measurements |
| `run_all.py` | Runs every experiment and saves settings with results |
| `plots.py` | Draws the figures from the saved runs |
| `test_two_choice.py` | 17 checks that the code does what the recipe says |
| [report/RESULTS.md](report/RESULTS.md) | What the model did, with the plots |
| [report/tables.md](report/tables.md) | Summary tables (auto-generated) |
| `report/runs.csv` | One row per run: every setting, the seed, the code version, every measurement |
| `report/run_info.json` | Code version, Python and NumPy versions, seeds and values used |
| [report/READING_NOTES.md](report/READING_NOTES.md) | Which paper supports which modelling choice (page, equation, figure) |
| [report/CHANGE_LOG.md](report/CHANGE_LOG.md) | Table of every setting change, equation change and failed attempt |
| `results/` | Saved traces and the list of dwell times. Git-ignored; made by `run_all.py` |

## Rerun it yourself

From the repository root, with Python 3.11 or newer:

```sh
pip install -r simulations/two_choice/requirements.txt
python simulations/two_choice/test_two_choice.py
python simulations/two_choice/run_all.py
python simulations/two_choice/plots.py
```

`run_all.py` takes about 15 seconds. Then compare your `report/runs.csv` and `report/tables.md` with the committed ones:

```sh
git diff --stat simulations/two_choice/report
```

No difference in `runs.csv` and `tables.md` means you reproduced every number. The results were made with Python 3.13.18 and NumPy 2.5.3. A different NumPy version should give the same numbers unless NumPy has changed how it generates normal random numbers; if your numbers differ, check `report/run_info.json` first.

## The model

The equations and starter settings are copied from the "Build recipe" in the team's Phase 0 objectives.

Four numbers change over time: `v1` and `v2` (how strongly each choice wants to win) and `a1` and `a2` (how tired each choice is). Two more, `n1` and `n2`, are the smooth random signals.

```text
activity(v) = 1 / (1 + exp(-v / slope))
y1 = activity(v1)
y2 = activity(v2)

input1 = base_input + bias
input2 = base_input - bias

change_v1 = (-v1 + input1 - inhibition * y2 - tiredness * a1 + noise_size * n1) / fast_time
change_v2 = (-v2 + input2 - inhibition * y1 - tiredness * a2 + noise_size * n2) / fast_time
change_a1 = (-a1 + y1) / tired_time
change_a2 = (-a2 + y2) / tired_time

v1 = v1 + dt * change_v1        (same for v2, a1, a2)

n1 = n1 + dt * (-n1 / noise_time) + sqrt(2 * dt / noise_time) * normal_random_number()   (same for n2)
```

Every new value is calculated from the old values. Starter settings:

```text
dt = 0.005        total_time = 200     fast_time = 0.05    tired_time = 4.0    noise_time = 0.08
slope = 0.12      base_input = 0.70    inhibition = 2.0    tiredness = 1.5     noise_size = 0.08
bias = 0.0        seed = 7             v1, v2 = 0.10, -0.10     a1, a2 = 0, 0     n1, n2 = 0, 0
```

One run is 40,000 updates. Time is in model time units; the recipe does not say how many seconds one unit is.

## How winning and dwell time are measured

At every saved point:

```text
y1 - y2 > 0.20   Choice 1 wins
y2 - y1 > 0.20   Choice 2 wins
otherwise        transition / no clear winner
```

A dwell time is the time spent with the same clear winner before the other choice becomes the clear winner.

## Choices the recipe left open

The recipe does not settle these, so the code had to pick something. **Each one needs the team's agreement.** None of them changes the equations.

| Choice made here | Why | Effect if changed |
| --- | --- | --- |
| Multi-seed runs use seeds 1 to 10. Time plots show seed 7 | The recipe asks for "at least 10 saved seeds" and names seed 7 | Other seeds give other switch times; the statistics should stay close |
| Saved points are the start (t = 0) plus the state after every 10th update: 4001 points | The recipe says "every 10 updates" but not whether the start is kept | One point more or less |
| Each update draws two normal random numbers from `numpy.random.default_rng(seed)`, first for `n1`, then for `n2`. They are drawn even when `noise_size` is 0 | A fixed order is needed to repeat a run. Drawing them always means the same seed gives the same noise in every version of the model | A different order gives different switch times for the same seed |
| A dwell counts only the time the choice was the clear winner. A brief dip into "no clear winner" that returns to the same choice does not end the dwell | The recipe says not to count transition time as a winner, and that a dwell ends when the *other* choice becomes the clear winner | Small: 9 such dips in 653 switches across the ten full-model runs |
| The first and last dwell of each run are left out of dwell statistics | The first starts from hand-picked starting values, not a switch. The last is cut off by the end of the run | Including them would add two odd values per run |
| Dwell times are measured to the nearest 0.05 time units | That is the spacing of the saved points | Saving every update would give 0.005 |
| "Variation in dwell times" is reported as the standard deviation (dividing by N − 1) and as the coefficient of variation, CV = SD / mean | The recipe allows either. Shpiro et al. (2009) use the same CV formula (their Eq. 6) | None |
| "Both high" means both activities above 0.5 at the same saved point | The recipe asks to show the choices are "rarely high at the same time" but gives no threshold | A lower threshold would count more moments |
| "No competition" = `inhibition = 0`. "No tiredness" = `tiredness = 0` with randomness on. "No randomness" = `noise_size = 0` | The most direct way to remove each ingredient | — |
| The "Behaviour" column in the tables uses fixed rules, checked in this order: both high more than 5% of the time; no clear winner more than 50%; fewer than 1 switch per run; fewer than 10; CV below 0.05 (regular); otherwise irregular | To label rows the same way every time | Labels near a threshold could flip; the numbers beside them do not |

## How settings are saved with results

- `report/runs.csv` has one row for each of the 274 runs, with every setting, the seed and every measurement.
- **Code version:** each row carries a 12-character fingerprint of `model.py`, `measure.py` and `run_all.py`. If any of those files changes, the fingerprint changes. `report/run_info.json` also records the git commit the code was run from.
- **Data version:** none. The model generates its own data.
- **Random seed:** in every row.

## Limits

- The starter settings are a starting point, not correct biology.
- Showing that the model switches does not show that the brain switches this way.
- Read [report/RESULTS.md](report/RESULTS.md) for what did and did not match expectations.
