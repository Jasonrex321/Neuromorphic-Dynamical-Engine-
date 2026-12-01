# Phase 0: two small team projects

## The big idea

We are **not** trying to build the whole manifesto yet.

First we need two small projects that work, are easy to explain, and give us a fair starting point for the next stage. Each team may use AI to read papers, write code, make plots, and check work. A person must still understand and rerun every result.

## Rules for both teams

- Work on one small task at a time. Do not add features just because they sound interesting.
- Save the settings for every result: code version, data version, and random seed.
- Keep a short note showing which paper supported an important choice, including the page, equation, or figure.
- AI is helpful, but it is not proof. Run the code and look at the result yourselves.
- Save failed attempts too. They teach us what does not work.
- Do not use big or fancy extras yet: image inputs, huge neural networks, hypergraphs, TDA, or learned Koopman models.

---

# Team Owen + Pranav

## Your goal

Make a tiny model of **two choices competing** with each other.

Think of two buttons. Usually only one should be “on.” After one has been on for a while, it gets tired and the other can take over. A small random signal should make the switching times irregular, rather than perfectly clock-like.

You are **not** building a quantum model or using the Duffing data in this project.

## What to read first

- Owen: `P17_Wilson_Cowan_1972.pdf` and `P04_Spiking_neuron_model_binocular_rivalry.pdf`
- Pranav: `P06_Noise_Induced_Alternations_in_an_Attractor_Network_Model_of_Perceptual_Bistability.pdf` and `P07_The_laws_of_binocular_rivalry_50_years_of_Levelt_s_propositions.pdf`
- Both: use the P05 link in `pdf_access_status.md` for an extra paper about tiredness/adaptation and randomness.

Write a one- or two-page shared note in plain English: what makes the choices compete, what makes the winner tired, and what makes switching times irregular.

## What to build

Build only a two-choice model:

- Choice 1 pushes down Choice 2.
- Choice 2 pushes down Choice 1.
- The active choice slowly gets tired.
- There is a small random signal.
- A simple input bias can favour either choice.

Start without randomness. Then turn it on. This makes it clear what randomness changes.

## Build recipe: use this exact starting version

### 1. Make four numbers that change over time

For each choice, keep:

- `v1` and `v2`: how strongly the two choices want to win;
- `a1` and `a2`: how tired each choice is.

Turn each `v` value into an easy-to-read activity between 0 and 1:

```text
activity(v) = 1 / (1 + exp(-v / slope))
y1 = activity(v1)
y2 = activity(v2)
```

Here, 0 means “off” and 1 means “fully on.” Start with `slope = 0.12`. A smaller slope makes the choices more all-or-nothing.

### 2. Use these update rules

At every small time step, calculate all new values from the *old* values:

```text
input1 = base_input + bias
input2 = base_input - bias

change_v1 = (-v1 + input1 - inhibition * y2 - tiredness * a1 + noise_size * n1) / fast_time
change_v2 = (-v2 + input2 - inhibition * y1 - tiredness * a2 + noise_size * n2) / fast_time

change_a1 = (-a1 + y1) / tired_time
change_a2 = (-a2 + y2) / tired_time

v1 = v1 + dt * change_v1
v2 = v2 + dt * change_v2
a1 = a1 + dt * change_a1
a2 = a2 + dt * change_a2
```

What each line means:

- `- inhibition * y2`: Choice 2 pushes Choice 1 down.
- `- tiredness * a1`: the longer Choice 1 is active, the more it is held back.
- `base_input + bias` and `base_input - bias`: positive bias helps Choice 1; negative bias helps Choice 2.
- `fast_time` is small, so choices react quickly. `tired_time` is much larger, so tiredness builds slowly.

### 3. Add the random signal properly

Use a smooth random signal instead of picking a totally new random number every step. Keep two extra values, `n1` and `n2`, starting at zero:

```text
n1 = n1 + dt * (-n1 / noise_time) + sqrt(2 * dt / noise_time) * normal_random_number()
n2 = n2 + dt * (-n2 / noise_time) + sqrt(2 * dt / noise_time) * normal_random_number()
```

A `normal_random_number()` is a new random number with average 0 and standard deviation 1. Use a fixed seed, so the same run can be repeated exactly.

### 4. Starter settings

Use these as a starting point, not as “correct biology”:

```text
dt          = 0.005
total_time  = 200
fast_time   = 0.05
tired_time  = 4.0
noise_time  = 0.08
slope       = 0.12
base_input  = 0.70
inhibition  = 2.0
tiredness   = 1.5
noise_size  = 0.08
bias        = 0.0
seed        = 7
v1, v2      = 0.10, -0.10
a1, a2      = 0.0, 0.0
n1, n2      = 0.0, 0.0
```

Run `total_time / dt = 40,000` updates. Save the values of `y1`, `y2`, `a1`, and `n1/n2` every 10 updates so the plot files stay small.

### 5. Build it in this order

1. **Competition only:** set `tiredness = 0` and `noise_size = 0`. Start with slightly different `v1` and `v2`. Check that one choice suppresses the other.
2. **Add tiredness:** keep `noise_size = 0`, restore `tiredness = 1.5`. See whether the winner weakens and the other choice can take over. This may look regular.
3. **Add randomness:** restore `noise_size = 0.08`. Run at least 10 saved seeds. Switching should now vary from run to run and should not occur at a perfectly fixed interval.
4. **Bias test:** run `bias = -0.10, -0.05, 0, 0.05, 0.10`. Positive bias should favour Choice 1; negative bias should favour Choice 2.

### 6. Decide who is winning

At each saved point:

```text
if y1 - y2 > 0.20: Choice 1 wins
if y2 - y1 > 0.20: Choice 2 wins
otherwise: transition / no clear winner
```

A **dwell time** is the time spent with the same clear winner before the other choice becomes the clear winner. Do not count the short transition period as a winner. Report:

- fraction of time Choice 1 wins;
- fraction of time Choice 2 wins;
- average dwell time;
- variation in dwell times (standard deviation or coefficient of variation);
- fraction of time where neither has a clear win.

### 7. If it does not work, change only one setting at a time

- Both choices are high together: increase `inhibition` a little.
- One choice wins forever: increase `tiredness` a little, or reduce `base_input` a little.
- The model almost never switches after randomness is on: increase `noise_size` a little.
- The model switches wildly or both choices keep tying: lower `noise_size`.
- Both choices stay off: increase `base_input` a little.

Make a small table of every change. Start by trying one parameter at a time in these ranges:

```text
base_input: 0.50 to 0.90
inhibition: 1.5 to 3.0
tiredness:  1.0 to 2.5
noise_size: 0.02 to 0.20
```

Do not change the equations unless the team writes down why and gets agreement first.

## What to show

Make four simple plots:

1. A time plot showing which choice wins over time.
2. A plot showing the two choices rarely being high at the same time.
3. A chart of how long each winner stays active.
4. A chart showing that adding a bias makes the favoured choice win more often.

Then repeat the time plot with: no competition, no tiredness, no randomness, and the full model.

## When you are finished

You are done when you can show:

- usually one choice wins at a time;
- bias makes the matching choice win more;
- removing competition, tiredness, or randomness changes the behaviour in an understandable way;
- with randomness on, the time between switches is not perfectly regular.

If the simple model does not do this, report that honestly. Do not solve it by adding lots of biology.

## Who does what

- **Owen:** build the simulator, save settings, make the plots.
- **Pranav:** write the reading notes, explain what each plot means, rerun Owen’s work independently, and check that the conclusion matches the plots.

---

# Team Bryson + Jack

## Your goal

Make two small reference tools before we build any big QT or Koopman system.

1. Check that we can reproduce the **QT activation function** from the source paper.
2. Make a simple, honest prediction baseline for the supplied **Duffing** data.

These are separate jobs for now. Do not combine them yet.

## A quick translation

- **QT activation:** a special mathematical curve borrowed from quantum tunnelling. In this stage, only check that we coded the curve correctly.
- **Duffing data:** data from a nonlinear moving system. We want to predict what it will do next from its recent history.
- **Koopman / DMD / EDMD:** simple ways to turn a history of a nonlinear system into a linear prediction model. They are baselines to beat later, not proof that the real system is linear.

## What to read first

- Bryson: `P01_Quantum_tunneling_deep_neural_network_for_optical_illusion_recognition.pdf` and `P02_Quantum_tunneling_oscillator.pdf`
- Jack: `P23_A_Data_Driven_Approximation_of_the_Koopman_Operator_Extending_Dynamic_Mode_Decomposition.pdf`, `P24_Koopman_Invariant_Subspaces_and_Finite_Linear_Representations_of_Nonlinear_Dynamical_Systems_for_Control.pdf`, and `P28_Dynamic_Mode_Decomposition_with_Control.pdf`
- Both: `phase0_reading_guide.md` before touching the data.

## Job A: QT function check

Copy the QT function from the source paper exactly as written. Test it at inputs below, around, and above the barrier. Also check the slope used for training by comparing it with a numerical estimate.

If you find what looks like a math mistake, do **not** quietly change the source version. Keep two labelled versions:

- `source_faithful`: exactly what the paper says;
- `corrected`: your proposed fix, with an explanation and test.

Success here means “we tested the equation,” not “we built an intelligent system.”

## Job B: simple Duffing prediction baseline

Use the accepted pilot data exactly as supplied. Start only with the named train/validation/test split and the `a1` DP8 data.

Build predictors in this order:

1. a basic linear prediction from recent history;
2. a slightly richer version using a small list of hand-made features;
3. a version that also uses the known phase information in the data.

For each one, show how well it predicts 32, 64, 128, and 256 future samples. Use the same held-out test data for every comparison. Do not tune on the test data.

Do **not** build the 32-unit QT network, a recurrent QT cell, or a learned neural Koopman model yet. Those only make sense after the simple baseline is trusted.

## What to hand in

1. A short QT test report: equation used, example inputs/outputs, and slope check.
2. A short data check: confirm data shapes, train/validation/test split, and phase fields.
3. A results table for the three simple predictors and each forecast length.
4. One picture showing the real future path beside the predictions.
5. A short note naming the exact baseline a future QT model has to beat.

## When you are finished

You are done when:

- the QT function and its training slope pass your checks;
- another person can rerun the Duffing result from your saved settings;
- you have compared predictions with and without phase information;
- you have a fair held-out score that a later QT model must beat.

Do not claim that the source QT paper already gives us a time-evolving recurrent network. Its repeated output sequence comes from repeated independent runs, not one model remembering its past.

## Who does what

- **Bryson:** source paper, QT equation, source-code details, and QT tests.
- **Jack:** Duffing data checks, simple prediction models, and the results table.
- **Both:** check each other’s work before calling anything complete.

---

# What happens after both teams finish

We will hold a short review and ask one question:

> Is there a clear problem in the simple Duffing predictor that a small recurrent QT model might actually solve?

If yes, we build one carefully chosen next model and compare it fairly. If no, the two small projects are still useful results, and we do not force them together.
