(* Reintegrate all exploratory trajectories at higher precision and check labels. *)
outDir=DirectoryName[$InputFileName];
If[!ValueQ[microResults],Get[FileNameJoin[{outDir,"microbenchmarks.wl"}]]];
times30=N[Rationalize[Range[0,1536]*sampleDt,0],30];
refineTime=AbsoluteTiming[
 numericRows=Table[Module[{ic=Rationalize[initials[[j]],0],sol,ref,orig},
   sol=NDSolveValue[{u''[t]+u'[t]/5-u[t]+u[t]^3==3*Cos[6*t/5+ic[[3]]]/10,u[0]==ic[[1]],u'[0]==ic[[2]]},u,{t,0,Last[times30]},WorkingPrecision->30,AccuracyGoal->20,PrecisionGoal->20,Method->"ExplicitRungeKutta",MaxSteps->Infinity];
   ref=sol /@ times30;orig=microTrajectories[[j]]["x"];
   <|"id"->j,"maxPositionDifference"->N[Max[Abs[ref-orig]]],"sameWellLabels"->(wellLabels[ref,2/5]==wellLabels[orig,.4])|>
 ],{j,Length[initials]}];
][[1]];
recheckResults=<|"kernel"->$Version,"referenceSeconds"->refineTime,"trajectories"->Length[numericRows],"maxPositionDifference"->Max[Lookup[numericRows,"maxPositionDifference"]],"allWellLabelsAgree"->And@@Lookup[numericRows,"sameWellLabels"],"rows"->numericRows|>;
Export[FileNameJoin[{outDir,"numerical_recheck.json"}],recheckResults,"RawJSON"];
KeyDrop[recheckResults,"rows"]

