(* Solve each case in mathematica_cases.wl and compare the switch samples.
   Each case is {{gamma, A, omega}, {x0, v0, phi}, switch samples, final x}.
   All quantities have no units. See ../../TERMS.md#units.
   Run from this folder: wolframscript -file check_switches.wl *)
cases = Get[FileNameJoin[{DirectoryName[$InputFileName], "mathematica_cases.wl"}]];

check[{cfg_, init_, ticks_, xEnd_}] := Module[
  {g, a, om, x0, v0, ph, dt, sol, xs, well, switches, y, t},
  {g, a, om} = SetPrecision[cfg, 40];
  {x0, v0, ph} = SetPrecision[init, 40];
  dt = 2 Pi/om/16;
  sol = NDSolveValue[
    {y''[t] + g y'[t] - y[t] + y[t]^3 == a Cos[om t + ph], y[0] == x0, y'[0] == v0},
    y, {t, 0, 160 dt},
    WorkingPrecision -> 40, PrecisionGoal -> 14, AccuracyGoal -> 14, MaxSteps -> Infinity];
  xs = Table[sol[k dt], {k, 0, 160}];
  well = FoldList[Which[#2 >= 4/10, 1, #2 <= -4/10, -1, True, #1] &,
    Which[First[xs] >= 4/10, 1, First[xs] <= -4/10, -1, True, 0], Rest[xs]];
  switches = Select[Range[160], well[[# + 1]] != well[[#]] && well[[#]] != 0 &];
  <|"match" -> switches === ticks, "switches" -> Length[switches],
    "final x difference" -> N[Abs[Last[xs] - xEnd]]|>];

results = check /@ cases;
Print[Dataset[results]];
Print["All switch samples match: ", AllTrue[results, #match &]];
