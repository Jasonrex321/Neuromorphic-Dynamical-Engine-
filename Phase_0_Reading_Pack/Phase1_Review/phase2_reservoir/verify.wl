
(* Usage: WolframKernel -script verify.wl RUN *)
run = Last[$ScriptCommandLine];
manifest = Import[FileNameJoin[{run, "dataset.json"}], "RawJSON"];
amplitude = Rationalize[manifest["amplitude"], 10^-12];
grid = N[Range[0, 1536] (5 Pi/3)/256, 30];
originIndices = 1 + Range[256, 1280, 256];

windowLabels[position_] := Map[Function[index,
  Module[{start = position[[index]]},
    If[Abs[start] < 2/5, -1,
      Boole[Min[Sign[start] position[[index + Range[16, 256, 16]]]] <= -2/5]]
  ]], originIndices];

check[row_] := Module[{x, t, initial, sol, positions, julia, own, supplied},
  initial = Rationalize[row["initial"], 0];
  sol = NDSolveValue[{
    x''[t] + x'[t]/5 - x[t] + x[t]^3 ==
      amplitude Cos[(6/5) t + initial[[3]]],
    x[0] == initial[[1]], x'[0] == initial[[2]]
    }, x, {t, 0, Last[grid]}, WorkingPrecision -> 30,
    AccuracyGoal -> 20, PrecisionGoal -> 20, Method -> "ExplicitRungeKutta",
    MaxSteps -> Infinity];
  positions = sol /@ grid;
  julia = row["position"];
  own = windowLabels[positions];
  supplied = windowLabels[julia];
  <|"id" -> row["id"], "max_difference" -> N[Max[Abs[positions - julia]]],
    "labels_agree" -> (own === supplied), "labels" -> own|>
];

result = Association[Table[split -> Module[{path, rows},
    path = FileNameJoin[{run, split <> ".json"}];
    rows = Import[path, "RawJSON"];
    <|"sha256" -> FileHash[path, "SHA256", "HexString"], "rows" -> (check /@ rows)|>
  ], {split, Select[{"validation", "test"}, KeyExistsQ[manifest["partitions"], #] &]}]];
output = FileNameJoin[{run, "verification.json"}];
Export[output <> ".tmp", <|"kernel" -> $Version, "working_precision" -> 30,
  "amplitude" -> N[amplitude], "partitions" -> result,
  "verifier_sha256" -> FileHash[First[$ScriptCommandLine], "SHA256", "HexString"]|>, "RawJSON"];
RenameFile[output <> ".tmp", output, OverwriteTarget -> True];
Print["Verified ", Total[Length[#["rows"]] & /@ Values[result]], " trajectories."];
