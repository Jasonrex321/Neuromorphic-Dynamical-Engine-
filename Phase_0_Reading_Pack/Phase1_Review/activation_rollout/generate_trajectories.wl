(* Independent partitions with a distinct seed from microbenchmarks.wl. *)
outDir = DirectoryName[$InputFileName];
period = 5 Pi/3;
grid = Range[0, 1536] period/256;
partitionSpecs = {{"train", 2026110601, 64}, {"validation", 2026110602, 24}, {"test", 2026110603, 64}};

solve[ic_, highPrecision_] := Module[{coefficients, state, end, times, sol},
  coefficients = If[highPrecision, {1/5, 3/10, 6/5}, {.2, .3, 1.2}];
  state = If[highPrecision, Rationalize[ic, 0], ic];
  end = If[highPrecision, Last[grid], N[Last[grid]]];
  times = If[highPrecision, N[grid, 30], N[grid]];
  sol = NDSolveValue[{
     u''[t] + coefficients[[1]] u'[t] - u[t] + u[t]^3 ==
       coefficients[[2]] Cos[coefficients[[3]] t + state[[3]]],
     u[0] == state[[1]], u'[0] == state[[2]]}, u, {t, 0, end},
     WorkingPrecision -> If[highPrecision, 30, MachinePrecision],
     AccuracyGoal -> If[highPrecision, 20, 12],
     PrecisionGoal -> If[highPrecision, 20, 12],
     Method -> If[highPrecision, "ExplicitRungeKutta", Automatic],
     MaxSteps -> Infinity];
  N[sol /@ times, MachinePrecision]
];

labelSequence[values_] := Rest[FoldList[
  If[#2 >= .4, 1, If[#2 <= -.4, -1, #1]] &, Sign[First[values]], values]];
rows = Flatten[Table[Module[{split, seed, count, initialConditions},
  {split, seed, count} = spec;
  SeedRandom[seed];
  initialConditions = Table[{RandomReal[{-1.5, 1.5}], RandomReal[{-1., 1.}],
    RandomReal[{0., 2 Pi}]}, {count}];
  MapIndexed[Function[{ic, idx}, Module[{values, reference, diagnostic},
    values = solve[ic, False];
    diagnostic = If[split == "test",
      reference = solve[ic, True];
      <|"maxPositionDifference" -> Max[Abs[values - reference]],
        "wellLabelsAgree" -> (labelSequence[values] == labelSequence[reference])|>,
      Null];
    <|"id" -> (split <> "-" <> ToString[First[idx]]), "split" -> split,
      "initial" -> ic, "position" -> values, "referenceCheck" -> diagnostic|>
  ]], initialConditions]
], {spec, partitionSpecs}], 1];

(* The exact random-feature draws from the original benchmark. *)
featureDraws = Table[
  SeedRandom[seed];
  <|"seed" -> seed, "weights" -> RandomVariate[NormalDistribution[0, 1/Sqrt[18]], {16, 18}],
    "biases" -> RandomVariate[NormalDistribution[0, .25], 16]|>,
  {seed, {7, 19, 43}}];

output = <|"kernel" -> $Version, "period" -> N[period], "sampleInterval" -> N[period/256],
  "partitionSpecs" -> partitionSpecs, "featureDraws" -> featureDraws, "trajectories" -> rows|>;
path = Export[FileNameJoin[{outDir, "fresh_trajectories.json"}], output, "RawJSON"];
heldOutChecks = Lookup[Select[rows, #["split"] == "test" &], "referenceCheck"];
<|"path" -> path, "trajectories" -> Length[rows], "testReferenceChecks" -> Length[heldOutChecks],
  "maxPositionDifference" -> Max[Lookup[heldOutChecks, "maxPositionDifference"]],
  "wellLabelsAgree" -> And @@ Lookup[heldOutChecks, "wellLabelsAgree"]|>
