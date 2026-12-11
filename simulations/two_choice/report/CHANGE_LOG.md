# Change log: settings, equations and failed attempts

Team rule: change one setting at a time, write down every change, and keep failed attempts.

## Changes to the starter settings

**None.** The model did everything on the "when you are finished" list at the starter settings, so no setting had to be changed. All reported results use the starter settings unless a row or plot names a change.

| Date | Setting | From | To | Why | What happened | Kept? |
| --- | --- | --- | --- | --- | --- | --- |
| — | — | — | — | No change was needed | — | — |

## Changes to the equations

**None.** The update rules in `model.py` are the recipe's rules. The test `test_first_updates_match_a_separate_hand_written_copy_of_the_recipe` compares the simulator with a second, separately typed copy of the recipe for 20 updates.

One thing looks different in the code but gives the same numbers: `activity()` uses a second form of the same formula when `v` is negative, to avoid a floating-point overflow for very negative `v`.

## One setting at a time

The recipe names ranges to try one setting at a time. All 18 values were run with seeds 1 to 10, changing exactly one setting from the starter value each time. The full table is section 5 of [tables.md](tables.md).

| Setting | Values tried | What changed |
| --- | --- | --- |
| `base_input` | 0.50, 0.60, 0.70, 0.80, 0.90 | More input gave longer dwells: mean 2.30 at 0.50, 3.71 at 0.90 |
| `inhibition` | 1.5, 2.0, 2.5, 3.0 | More inhibition gave longer dwells: mean 2.18 at 1.5, 4.71 at 3.0 |
| `tiredness` | 1.0, 1.5, 2.0, 2.5 | More tiredness gave shorter dwells: mean 5.94 at 1.0, 1.46 at 2.5. Time with no clear winner rose from 0.5% to 7.0% |
| `noise_size` | 0.02, 0.05, 0.08, 0.12, 0.20 | More randomness gave shorter and more irregular dwells: mean 3.94 and CV 0.08 at 0.02; mean 1.66 and CV 0.40 at 0.20 |

Every one of the 18 settings still switched irregularly, and the two choices were never both above 0.5. None of the problems in the recipe's "if it does not work" list appeared inside these ranges.

These runs change one setting at a time. They say nothing about changing two settings together.

## Failed attempts

**No model run failed.** Step 1, step 2, step 3 and the bias test all behaved as the recipe expected on the first run at the starter settings.

Results that were weaker than hoped, or that the team should look at, are listed under "Things to be careful about" in [RESULTS.md](RESULTS.md). They are not failures of the build, but they are not hidden either.

Add a row here for every later attempt that does not work.

| Date | What was tried | Settings and seed | What happened | What it taught us |
| --- | --- | --- | --- | --- |
| — | — | — | — | — |
