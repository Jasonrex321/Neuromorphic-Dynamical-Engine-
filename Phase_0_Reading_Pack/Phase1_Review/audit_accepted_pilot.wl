(* Audits immutable paired exports. Uses only qualified prefixes and listed origins. *)
outDir=DirectoryName[$InputFileName];
If[!ValueQ[analyticResults],Get[FileNameJoin[{outDir,"assumption_checks.wl"}]]];
dataDir="X:/School/NN Project/DuffingNumIntegrate/data/accepted-pilot";
ClearAll[auditAccepted];
auditAccepted[file_String] := Module[{ds,ids,wc,wo,ws,tra,rows,lab,ev,windows,summary},
 ds=Import[file,"Datasets"];
 ids=Sort[StringReplace[Select[ds,StringEndsQ[#,"/position"]&],{"/trajectories/"->"","/position"->""}]];
 wc=Import[file,{"Datasets","/windows/case_id"}]; wo=Import[file,{"Datasets","/windows/origin"}]; ws=Import[file,{"Datasets","/windows/split"}];
 tra=Association@Table[id->Import[file,{"Datasets","/trajectories/"<>id<>"/position"}],{id,ids}];
 summary=Table[
   lab=AssociationMap[wellLabels[tra[#],h]&,ids];
   ev=AssociationMap[Flatten[Position[Differences[lab[#]],Except[0],{1}]]&,ids];
   rows=Table[<|"case"->id,"samples"->Length[tra[id]],"totalSwitches"->Length[ev[id]]|>,{id,ids}];
   windows=Table[With[{id=wc[[j]],o=wo[[j]]},<|"case"->id,"split"->ws[[j]],"origin"->o,
      "events"->({id,#}& /@ Select[ev[id],o+1<=#<=o+256&]),
      "endpointChange"->Boole[lab[id][[o+1]]!=lab[id][[o+257]]],
      "originInCore"->Boole[Abs[tra[id][[o+1]]]>=h]|>],{j,Length[wc]}];
   <|"threshold"->h,"trajectories"->rows,"summary"->Map[Function[rr,With[{events=DeleteDuplicates[Flatten[Lookup[rr,"events"],1]],coreRows=Select[rr,#["originInCore"]==1&]},
    <|"windows"->Length[rr],"windowsWithSwitch"->Count[Lookup[rr,"events"],Except[{}]],
      "endpointChanges"->Total[Lookup[rr,"endpointChange"]],"distinctEvents"->Length[events],
      "trajectoriesWithForecastEvents"->Length[DeleteDuplicates[First /@ events]],
      "coreOriginWindows"->Length[coreRows],
      "coreOriginWindowsWithSwitch"->Count[Lookup[coreRows,"events"],Except[{}]],
      "distinctEventsFromCoreOrigins"->Length[DeleteDuplicates[Flatten[Lookup[coreRows,"events"],1]]],
      "familyIds"->Sort[DeleteDuplicates[StringReplace[Lookup[rr,"case"],RegularExpression["_p[12]$"]->""]]]|>]],GroupBy[windows,#["split"]&]],"eventKeysByWindow"->Lookup[windows,"events"],"windowKeys"->Lookup[windows,{"case","split","origin"}]|>,
 {h,{0.1,0.25,0.4}}];
 <|"file"->FileNameTake[file],"thresholdAudits"->summary|>
];
audits=Table[auditAccepted[FileNameJoin[{dataDir,"training_"<>a<>"_"<>method<>".h5"}]],{a,{"a1","a2"}},{method,{"dp8","irkgl16"}}];
(* Both solvers are repeats of the same IVP, never independent units. *)
pairAgreement=Table[And@@Table[With[{l=audits[[i,1]]["thresholdAudits"][[j]],r=audits[[i,2]]["thresholdAudits"][[j]]},l["windowKeys"]==r["windowKeys"]&&l["eventKeysByWindow"]==r["eventKeysByWindow"]],{j,3}],{i,2}];
auditResults=<|"kernel"->$Version,"thresholdEventAgreementAcrossSolvers"->pairAgreement,"runs"->Flatten[audits,1]|>;
Export[FileNameJoin[{outDir,"accepted_pilot_audit.json"}],auditResults,"RawJSON"];
<|"solverAgreement"->pairAgreement,"dp8At040"->Table[<|"file"->audits[[i,1]]["file"],"summary"->audits[[i,1]]["thresholdAudits"][[3]]["summary"]|>,{i,2}]|>

