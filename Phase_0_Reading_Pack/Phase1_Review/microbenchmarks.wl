(* Small exploratory benchmarks. Each trajectory stays in one partition. *)
outDir=DirectoryName[$InputFileName];
If[!ValueQ[analyticResults],Get[FileNameJoin[{outDir,"assumption_checks.wl"}]]];
ClearAll[makeTrajectory,makeRecords,fitRidge,makeFeatures,scoreModel,fitCandidate];
period=N[2*Pi/(6/5)]; sampleDt=period/256.; stride=16; horizon=16; lags=Range[0,240,16]; wellThreshold=.4;
SeedRandom[20261105];
initials=Table[{RandomReal[{-1.5,1.5}],RandomReal[{-1.,1.}],RandomReal[{0.,2*Pi}]},{20}];
generationTiming=AbsoluteTiming[
 microTrajectories=Table[Module[{sol,ts,ini=initials[[j]]},
  sol=NDSolveValue[{u''[t]+.2*u'[t]-u[t]+u[t]^3==.3*Cos[1.2*t+ini[[3]]],u[0]==ini[[1]],u'[0]==ini[[2]]},u,{t,0,6*period},AccuracyGoal->11,PrecisionGoal->11,MaxSteps->Infinity];
  ts=Range[0,1536]*sampleDt;
  <|"id"->j,"x"->(sol /@ ts),"c"->Cos[1.2*ts+ini[[3]]],"s"->Sin[1.2*ts+ini[[3]]]|>
 ],{j,20}];
][[1]];
makeRecords[tra_,coreOnly_] := Flatten[Table[With[{xv=r["x"],cc=r["c"],ss=r["s"],id=r["id"],lab=wellLabels[r["x"],wellThreshold]},
 Table[<|"id"->id,"q"->Join[xv[[i-lags]],{cc[[i]],ss[[i]]}],"next"->Join[xv[[i+stride-lags]],{cc[[i+stride]],ss[[i+stride]]}],"target"->xv[[i+stride*Range[horizon]]],"initialWell"->lab[[i]],"truthWells"->lab[[i+stride*Range[horizon]]],"lastThree"->xv[[{i,i-1,i-2}]]|>,{i,Select[Range[257,Length[xv]-stride*horizon,stride],!coreOnly||Abs[xv[[#]]]>=wellThreshold&]}]],{r,tra}],1];
(* Do not drop barrier-region transitions while fitting; gate evaluation origins only. *)
trainRecords=makeRecords[microTrajectories[[1;;8]],False];
valRecords=makeRecords[microTrajectories[[9;;12]],True];
testRecords=makeRecords[microTrajectories[[13;;20]],True];
allTrainX=Flatten[Lookup[microTrajectories[[1;;8]],"x"]];
xMean=Mean[allTrainX]; xStd=StandardDeviation[allTrainX];
normQ[q_] := Join[(q[[1;;16]]-xMean)/xStd,q[[-2;;]]];
fitRidge[xm_,ym_,lam_] := LinearSolve[Transpose[xm].xm/Length[xm]+lam*IdentityMatrix[Dimensions[xm][[2]]],Transpose[xm].ym/Length[xm]];
rawHidden[q_,kind_,weights_,biases_] := Module[{z=weights.normQ[q]+biases},
 Switch[kind,"QT",qt[softplus[#]]& /@ z,"Sigmoid",sigmoid /@ z,"Cubic",((q[[1;;16]]-xMean)/xStd)^3,"Linear",{}]
];
makeFeatures[q_,kind_,weights_,biases_,hm_,hs_] := Join[{1.},(q[[1;;16]]-xMean)/xStd,If[kind=="Linear",{},(rawHidden[q,kind,weights,biases]-hm)/hs],q[[-2;;]]];
futureWells[xs_,initial_] := Rest[FoldList[If[#2>=wellThreshold,1,If[#2<=-wellThreshold,-1,#1]]&,initial,xs]];
scorePredictions[preds_,rr_] := Module[{truth,errors,predWell,trueWell,wellErr,byId,truthEvent,predEvent,miss,fa},
 truth=Lookup[rr,"target"];
 errors=MapThread[Mean[(#1-#2)^2]&,{preds,truth}];
 predWell=MapThread[futureWells,{preds,Lookup[rr,"initialWell"]}];
 (* Apply the same rule and grid to true and predicted positions. *)
 trueWell=MapThread[futureWells,{truth,Lookup[rr,"initialWell"]}];
 wellErr=MapThread[Function[{p,q},Mean[MapThread[Boole[#1!=#2]&,{p,q}]]],{predWell,trueWell}];
 truthEvent=MapThread[Boole[MemberQ[#1,-#2]]&,{trueWell,Lookup[rr,"initialWell"]}];
 predEvent=MapThread[Boole[MemberQ[#1,-#2]]&,{predWell,Lookup[rr,"initialWell"]}];
 byId=GroupBy[Transpose[{Lookup[rr,"id"],errors,wellErr,truthEvent,predEvent}],First];
 miss=Map[Mean[1-#[[All,5]]]&,Select[Map[Select[#,#[[4]]==1&]&,Values[byId]],Length[#]>0&]];
 fa=Map[Mean[#[[All,5]]]&,Select[Map[Select[#,#[[4]]==0&]&,Values[byId]],Length[#]>0&]];
 <|"rmse"->Sqrt[Mean[Map[Mean[#[[All,2]]]&,Values[byId]]]],"wellError"->N[Mean[Map[Mean[#[[All,3]]]&,Values[byId]]]],"eventBalancedError"->If[Length[miss]*Length[fa]>0,N[(Mean[miss]+Mean[fa])/2],Null],"eventMissRate"->If[Length[miss]>0,N[Mean[miss]],Null],"eventFalseAlarmRate"->If[Length[fa]>0,N[Mean[fa]],Null],"positiveWindows"->Total[truthEvent],"negativeWindows"->Length[truthEvent]-Total[truthEvent],"maxAbsPrediction"->Max[Abs[Flatten[preds]]]|>
];
scoreModel[model_,rr_] := Module[{preds,phi,pp},
 preds=Table[phi=makeFeatures[r["q"],model["kind"],model["W"],model["b"],model["hm"],model["hs"]];
   If[model["dynamics"]=="Direct",phi.model["B"],pp=NestList[#.model["B"]&,phi,horizon];xMean+xStd*pp[[2;;,2]]],{r,rr}];
 scorePredictions[preds,rr]
];
fitCandidate[kind_,dynamics_,seed_,lambda_] := Module[{weights,biases,hraw,hm,hs,xm,ym,bb,dim,phaseStep,model,fitSeconds},
 SeedRandom[seed]; weights=RandomVariate[NormalDistribution[0,1/Sqrt[18]],{16,18}]; biases=RandomVariate[NormalDistribution[0,.25],16];
 hraw=rawHidden[#["q"],kind,weights,biases]& /@ trainRecords;
 hm=If[kind=="Linear",{},Mean[hraw]];hs=If[kind=="Linear",{},Map[Max[#,10^-8]&,StandardDeviation[hraw]]];
 xm=makeFeatures[#["q"],kind,weights,biases,hm,hs]& /@ trainRecords;
 ym=If[dynamics=="Direct",Lookup[trainRecords,"target"],makeFeatures[#["next"],kind,weights,biases,hm,hs]& /@ trainRecords];
 fitSeconds=AbsoluteTiming[bb=fitRidge[xm,ym,lambda];][[1]];
 If[dynamics=="Koopman",dim=Length[First[xm]];bb[[All,1]]=UnitVector[dim,1];
   Do[bb[[All,j+1]]=UnitVector[dim,j],{j,2,16}];
   phaseStep=2*Pi*stride/256;
   bb[[All,-2]]=Cos[phaseStep]*UnitVector[dim,dim-1]-Sin[phaseStep]*UnitVector[dim,dim];
   bb[[All,-1]]=Sin[phaseStep]*UnitVector[dim,dim-1]+Cos[phaseStep]*UnitVector[dim,dim]];
 model=<|"kind"->kind,"dynamics"->dynamics,"seed"->seed,"lambda"->lambda,"W"->weights,"b"->biases,"hm"->hm,"hs"->hs,"B"->bb,"fitSeconds"->fitSeconds,"featureCount"->Length[First[xm]]|>;
 AssociateTo[model,"validation"->scoreModel[model,valRecords]];model
];
validationRank[m_] := {m["validation"]["eventBalancedError"],m["validation"]["rmse"]};
benchmarkTiming=AbsoluteTiming[
 modelRuns=Flatten[Table[
  candidates=Table[fitCandidate[kind,dyn,seed,lambda],{lambda,{10^-6,10^-4,10^-2}}];
  best=First[SortBy[candidates,validationRank]];
  <|"activation"->kind,"dynamics"->dyn,"seed"->seed,"lambda"->N[best["lambda"]],"featureCount"->best["featureCount"],"fitSeconds"->best["fitSeconds"],"validation"->best["validation"],"test"->scoreModel[best,testRecords]|>,
  {seed,{7,19,43}},{kind,{"Sigmoid","QT"}},{dyn,{"Koopman","Direct"}}],2];
 baselineRuns=Table[candidates=Table[fitCandidate[kind,"Koopman",7,lambda],{lambda,{10^-6,10^-4,10^-2}}];best=First[SortBy[candidates,validationRank]];<|"activation"->kind,"dynamics"->"Koopman","featureCount"->best["featureCount"],"lambda"->N[best["lambda"]],"validation"->best["validation"],"test"->scoreModel[best,testRecords]|>,{kind,{"Linear","Cubic"}}];
][[1]];
activationInputs=Range[-5.,5.,.01];
activationTiming=<|"qtSecondsPer1001"->First[RepeatedTiming[(qt[softplus[#]]& /@ activationInputs),.2]],"sigmoidSecondsPer1001"->First[RepeatedTiming[(sigmoid /@ activationInputs),.2]]|>;
persistenceScore=scorePredictions[ConstantArray[#["q"][[1]],16]& /@ testRecords,testRecords];
coarseLabelDisagreement=Count[(futureWells[#["target"],#["initialWell"]]!=#["truthWells"])& /@ testRecords,True];
physicsForecast[r_,fine_] := Module[{q=r["q"],past,ph,hh,v0,sol},
 past=If[fine,r["lastThree"],q[[1;;3]]]; hh=sampleDt*If[fine,1,stride];
 v0=({3,-4,1}.past)/(2*hh); ph=ArcTan[q[[-2]],q[[-1]]];
 sol=NDSolveValue[{u''[t]+.2*u'[t]-u[t]+u[t]^3==.3*Cos[1.2*t+ph],u[0]==q[[1]],u'[0]==v0},u,{t,0,period},AccuracyGoal->11,PrecisionGoal->11,MaxSteps->Infinity];
 sol /@ (sampleDt*stride*Range[horizon])
];
physicsRuns=Table[Module[{seconds,pred},seconds=AbsoluteTiming[pred=physicsForecast[#,fine]& /@ testRecords;][[1]];Join[<|"usingAllRecentSamples"->fine,"seconds"->seconds|>,scorePredictions[pred,testRecords]]],{fine,{False,True}}];
microResults=<|"kernel"->$Version,"initialConditions"->initials,"generationSeconds"->generationTiming,"benchmarkSeconds"->benchmarkTiming,"trainingTrajectories"->8,"validationTrajectories"->4,"testTrajectories"->8,"trainingPairs"->Length[trainRecords],"testOrigins"->Length[testRecords],"coreThreshold"->wellThreshold,"sampleInterval"->sampleDt,"rolloutStepSamples"->stride,"forecastSteps"->horizon,"coarseVsFineLabelDisagreementWindows"->coarseLabelDisagreement,"runs"->modelRuns,"baselines"->baselineRuns,"persistence"->persistenceScore,"physicsDiagnostic"->physicsRuns,"activationTiming"->activationTiming,"interpretation"->"Exploratory mathematical/implementation benchmark. New synthetic trajectories; fixed A=.3. Not a confirmatory experiment or evidence about optical illusions. Standardized random dictionaries are not the published deep QT-DNN."|>;
Export[FileNameJoin[{outDir,"microbenchmark_results.json"}],microResults,"RawJSON"];
<|"trainPairs"->Length[trainRecords],"testOrigins"->Length[testRecords],"coarseVsFineLabelDisagreementWindows"->coarseLabelDisagreement,"meanScores"->Map[Function[rs,AssociationMap[Mean[Lookup[Lookup[rs,"test"],#]]&,{"rmse","wellError","eventBalancedError"}]],GroupBy[Join[modelRuns,baselineRuns],#["activation"]<>" "<>#["dynamics"]&]],"persistence"->persistenceScore,"physicsDiagnostic"->physicsRuns,"activationTiming"->activationTiming,"generationSeconds"->generationTiming,"benchmarkSeconds"->benchmarkTiming|>

