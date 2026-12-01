(* Executable feasibility checks. Not proof of predictive superiority. *)
ClearAll[x,v,theta,alpha,beta,delta,amplitude,omega,tilt,en,kappa,t];
outDir=DirectoryName[$InputFileName];
potential=-alpha*x^2/2+beta*x^4/4;
flow={v,-delta*v+alpha*x-beta*x^3+amplitude*Cos[theta],omega};
generator[g_]:=Expand[D[g,x]*flow[[1]]+D[g,v]*flow[[2]]+D[g,theta]*flow[[3]]];
qtLower=1/(1+Sinh[kappa*Sqrt[1-en]]^2/(4*en*(1-en)));
qtUpper=1/(1+Sin[kappa*Sqrt[en-1]]^2/(4*en*(en-1)));
barrierValue=4/(4+kappa^2);
barrierSlope=4*kappa^2*(3+kappa^2)/(3*(4+kappa^2)^2);
ClearAll[qt,softplus,sigmoid,wellLabels];
qt[e_?NumericQ] := qt[e,1.];
qt[e_?NumericQ,b_?NumericQ] := Which[e<=0,0.,Abs[e-1]<10^-6,4/(4+b^2)+4*b^2*(3+b^2)/(3*(4+b^2)^2)*(e-1),e<1,1/(1+Sinh[b*Sqrt[1-e]]^2/(4*e*(1-e))),True,1/(1+Sin[b*Sqrt[e-1]]^2/(4*e*(e-1)))];
softplus[s_?NumericQ]:=Log[1+Exp[Clip[s,{-40.,40.}]]]/Log[2.];
sigmoid[s_?NumericQ]:=1./(1.+Exp[-Clip[s,{-40.,40.}]]);
wellLabels[xs_List,h_:0.25] := Rest[FoldList[If[#2>=h,1,If[#2<=-h,-1,#1]]&,Sign[First[xs]],xs]];
analyticSlope=D[qtLower,en];
slopeErrors=Table[With[{e=ee,b=1.,eps=10^-5},Abs[((qt[e+eps,b]-qt[e-eps,b])/(2*eps))-(If[e<1,analyticSlope,D[qtUpper,en]]/.{en->e,kappa->b})]],{ee,{.1,.3,.6,.9,1.1,2.,5.}}];
lowerArg=kappa*Sqrt[1-en]; upperArg=kappa*Sqrt[en-1];
paperLowerSlope=-(Sinh[lowerArg]^2/en+(Sinh[lowerArg]^2-lowerArg*Cosh[lowerArg]*Sinh[lowerArg])/(en-1))*qtLower^2/(4*en*(en-1));
paperUpperSlope=(Sin[upperArg]^2/en+(Sin[upperArg]^2-upperArg*Cos[upperArg]*Sin[upperArg])/(en-1))*qtUpper^2/(4*en*(en-1));
(* Independent initial states with identical position and forcing phase. *)
pair=NDSolveValue[{u''[t]+u'[t]/5-u[t]+u[t]^3==3*Cos[6*t/5]/10,u[0]==1/2,u'[0]==#},u,{t,0,2},WorkingPrecision->35,AccuracyGoal->24,PrecisionGoal->24]& /@ {-1,1};
rot[a_]:={{Cos[a],-Sin[a]},{Sin[a],Cos[a]}};
phaseError=Max[Abs[Flatten[N[Table[rot[2*Pi/256].{Cos[z],Sin[z]}-{Cos[z+2*Pi/256],Sin[z+2*Pi/256]},{z,{0,Pi/3,Pi,7*Pi/4}}]]]]];
(* Two full one-period binary histories at identical phase. *)
historyICs={{-1224800,-108664},{-921585,374632}}/10^6;
testPeriod=2*Pi/(6/5);
historySols=Table[NDSolveValue[{u''[t]+u'[t]/5-u[t]+u[t]^3==3*Cos[6*t/5]/10,u[0]==ic[[1]],u'[0]==ic[[2]]},u,{t,0,2*testPeriod},WorkingPrecision->35,AccuracyGoal->24,PrecisionGoal->24],{ic,historyICs}];
historyLabels=wellLabels[# /@ N[testPeriod*Range[0,512]/256,32],2/5]& /@ historySols;
historyFutureSwitch=Map[Length[DeleteDuplicates[#[[257;;513]]]]>1&,historyLabels];
eigAtWells=Eigenvalues[{{0,1},{-2,-1/5}}];
eigAtSaddle=Eigenvalues[{{0,1},{1,-1/5}}];
checks={
 VerificationTest[Factor[Discriminant[beta*x^3-alpha*x-tilt,x]],beta*(4*alpha^3-27*beta*tilt^2),TestID->"tilted-double-well-discriminant"],
 VerificationTest[FullSimplify[(potential/.x->0)-(potential/.x->Sqrt[alpha/beta]),alpha>0&&beta>0],alpha^2/(4*beta),TestID->"barrier-height"],
 VerificationTest[And@@Thread[{1/5,3/10}<2/(3*Sqrt[3])],True,TestID->"two-instantaneous-wells-for-both-pilot-amplitudes"],
 VerificationTest[(2/5)^3-2/5< -3/10 && (-2/5)^3+2/5>3/10 && (2/5)^2<1/3,True,TestID->"core-thresholds-bracket-moving-middle-root"],
 VerificationTest[And@@Thread[Re[eigAtWells]<0] && Min[eigAtSaddle]<0<Max[eigAtSaddle],True,TestID->"unforced-equilibrium-stability"],
 VerificationTest[generator[v^2/2+potential]//Expand,-delta*v^2+amplitude*v*Cos[theta],TestID->"energy-balance"],
 VerificationTest[FullSimplify[Det[{{1,0,0},{0,0,1},{D[generator[x],x],D[generator[x],v],D[generator[x],theta]}}]],-1,TestID->"position-plus-known-phase-local-observability"],
 VerificationTest[Sign[pair[[1]][1]]!=Sign[pair[[2]][1]],True,TestID->"instantaneous-position-and-label-insufficient"],
 VerificationTest[historyLabels[[1,2;;257]]==historyLabels[[2,2;;257]] && historyFutureSwitch=={False,True},True,TestID->"finite-binary-history-plus-phase-not-a-deterministic-state"],
 VerificationTest[Coefficient[generator[x^2*v],x,5],-beta,TestID->"cubic-polynomial-dictionary-not-exactly-closed"],
 VerificationTest[phaseError<10^-12,True,TestID->"forcing-phase-rotation"],
 VerificationTest[generator[Cos[theta]],-omega*Sin[theta],TestID->"cosine-only-phase-state-not-closed"],
 VerificationTest[FullSimplify[rot[a].rot[b]-rot[a+b]],ConstantArray[0,{2,2}],TestID->"phase-semigroup"],
 VerificationTest[Quiet[Limit[qtLower,en->0,Direction->"FromAbove",Assumptions->kappa>0]],0,TestID->"qt-zero-limit"],
 VerificationTest[Quiet[FullSimplify[Limit[qtLower,en->1,Direction->"FromBelow",Assumptions->kappa>0]-barrierValue]],0,TestID->"qt-lower-barrier-limit"],
 VerificationTest[Quiet[FullSimplify[Limit[qtUpper,en->1,Direction->"FromAbove",Assumptions->kappa>0]-barrierValue]],0,TestID->"qt-upper-barrier-limit"],
 VerificationTest[Quiet[FullSimplify[Limit[D[qtLower,en],en->1,Direction->"FromBelow",Assumptions->kappa>0]-barrierSlope]],0,TestID->"qt-lower-gradient-limit"],
 VerificationTest[Quiet[FullSimplify[Limit[D[qtUpper,en],en->1,Direction->"FromAbove",Assumptions->kappa>0]-barrierSlope]],0,TestID->"qt-upper-gradient-limit"],
 VerificationTest[barrierValue/.kappa->1/2,16/17,TestID->"qt-sigmoid-energy-range-is-sub-barrier"],
 VerificationTest[FullSimplify[analyticSlope-paperLowerSlope,0<en<1&&kappa>0],0,TestID->"paper-subbarrier-energy-derivative"],
 VerificationTest[FullSimplify[D[qtUpper,en]-paperUpperSlope,en>1&&kappa>0],0,TestID->"paper-above-barrier-energy-derivative"],
 VerificationTest[FullSimplify[SeriesCoefficient[qtLower,{kappa,0,2}],0<en<1],-1/(4*en),TestID->"thin-barrier-leading-rational-curve"],
 VerificationTest[Max[slopeErrors]<10^-7,True,TestID->"qt-finite-difference-gradient"],
 VerificationTest[And@@Flatten[Table[0<=qt[e,b]<=1+10^-12,{b,{.5,1.,2.}},{e,{0.,.01,.25,.75,1.,1.0001,2.,10.,100.}}]],True,TestID->"qt-probability-range"],
 VerificationTest[Abs[(qt[softplus[10^-4]]-qt[softplus[-10^-4]])/(2*10^-4)-(barrierSlope/.kappa->1)/(2*Log[2])]<10^-6,True,TestID->"qt-energy-mapping-chain-rule"],
 VerificationTest[wellLabels[{-.8,-.1,.1,-.1,.1,.8},.25],{-1,-1,-1,-1,-1,1},TestID->"hysteresis-rejects-zero-recrossings"],
 VerificationTest[wellLabels[{-.8,-.1,.8},.25],{-1,-1,1},TestID->"hysteresis-detects-a-real-switch"]
};
testReport=TestReport[checks];
analyticResults=<|"kernel"->$Version,"testCount"->Length[checks],"succeeded"->testReport["TestsSucceededCount"],"failed"->testReport["TestsFailedCount"],"samePositionDifferentFuture"->N[{pair[[1]][1],pair[[2]][1]},12],"sameBinaryHistoryDifferentFuture"-><|"initialConditions"->N[historyICs],"commonLabel"->First[historyLabels[[1,2;;257]]],"historySamples"->256,"switches"->historyFutureSwitch|>,"maxQTGradientError"->N[Max[slopeErrors]],"instantaneousTiltLimit"->N[2/(3*Sqrt[3])],"energyDerivative"->ToString[generator[v^2/2+potential],InputForm],"cubicClosureCounterexample"->ToString[generator[x^2*v],InputForm],"empiricalClaimsNotProved"->{"QT predictive superiority","finite delay sufficiency","optical illusion biological validity","large-data statistical power","true chaos in both pilot regimes"}|>;
Export[FileNameJoin[{outDir,"analytic_checks.json"}],analyticResults,"RawJSON"];
analyticResults

