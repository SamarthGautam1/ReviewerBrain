"""Exploratory local matching of generated findings to historical review comments.

These are reference-comment matches, not correctness or bug-detection accuracy.
Historical review comments are partial and unverified.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, random, re, statistics, sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/"evaluations/inference/main_eval_50_examples_20261019_01"
AUTO=ROOT/"evaluations/automated_quantitative/automated_eval_20261020_04"
READINESS=ROOT/"evaluations/issue_quality/issue_quality_20261020_01/data_readiness_report.md"
OUT=ROOT/"evaluations/reference_matching/reference_match_20261020_01"
MODES=("base","base_rag","lora","lora_rag")
REVIEWERS=("thockin","ezyang")
THRESHOLDS=(.30,.40,.50,.60,.70)
PRIMARY=.60
MARGIN=.035
REPS=10000
SEED=20261020
COLORS={"base":"#4C78A8","base_rag":"#F58518","lora":"#54A24B","lora_rag":"#E45756"}
ACK=re.compile(r"^(?:thanks|thank you|good catch|nice catch|ouch|lgtm|sgtm|agree|nit|\+1|acknowledged|man, i can.t believe this passes lint)[.! ]*$",re.I)
CUE=re.compile(r"\b(?:should|shouldn't|must|need|needs|please|prefer|instead|incorrect|wrong|bug|fails?|missing|change|use|avoid|remove|add|return|decode|check|handle|could|would|not work|out of date|doesn't match|don't match|why|explain|comment|describe|specify|recommend|suggest|help|nervous|risk|error|break|guard|validate|support|document)\b",re.I)
NO_FINDING=re.compile(r"^(?:no issues?(?: found)?|nothing to (?:review|report)|looks? good|lgtm|no concerns?)[.! ]*$",re.I)
PATH_RE=re.compile(r"(?<![\w])(?:[\w.-]+/)*[\w.-]+\.(?:py|go|cc|cpp|c|h|hpp|rs|java|ts|tsx|js|jsx|yaml|yml|json)(?![\w])",re.I)
LINE_RE=re.compile(r"(?:\bline\s+|\bL)(\d+)\b|:(\d+)(?::\d+)?")
SEVERITY=re.compile(r"\b(critical|high|medium|low)\s+(?:severity|priority|risk)\b|\bseverity\s*[:=]\s*(critical|high|medium|low)\b",re.I)

def read_json(path): return json.loads(Path(path).read_text(encoding="utf-8"))

def read_jsonl(path):
    rows,errors=[],[]
    with Path(path).open(encoding="utf-8") as f:
        for n,line in enumerate(f,1):
            try:
                row=json.loads(line)
                if not isinstance(row,dict): raise ValueError("record is not an object")
                rows.append(row)
            except (json.JSONDecodeError,ValueError) as exc: errors.append({"line":n,"error":str(exc)})
    return rows,errors

def write_csv(path,rows,fields=None):
    rows=list(rows)
    if not rows and fields is None:
        Path(path).write_text("",encoding="utf-8"); return
    with Path(path).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]),extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

def words(text): return re.findall(r"[a-z0-9_]+",str(text or "").lower())

def normalized(text):
    tick=chr(96); fence=tick*3
    value=re.sub(re.escape(fence)+r".*?"+re.escape(fence)," ",str(text or ""),flags=re.S).replace(tick," ")
    return " ".join(words(value))

def extract_units(text):
    """Extract Markdown list items or sentence-level prose finding candidates."""
    if not isinstance(text,str) or not text.strip() or NO_FINDING.fullmatch(text.strip()): return []
    units=[]; current=None; fenced=False; fence=chr(96)*3
    for line in text.splitlines():
        if line.strip().startswith(fence):
            fenced=not fenced
            if current is not None: current+=" "+line.strip()
            continue
        match=None if fenced else re.match(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)(.+?)\s*$",line)
        if match:
            if current: units.append(current.strip())
            current=match.group(1).strip()
        elif current is not None and line.strip(): current+=" "+line.strip()
    if current: units.append(current.strip())
    if units: return [u for u in units if normalized(u)]
    prose=re.sub(re.escape(fence)+r".*?"+re.escape(fence)," ",text,flags=re.S)
    for paragraph in re.split(r"\n\s*\n",prose):
        p=paragraph.strip()
        if not p or (p.endswith(":") and len(words(p))<8): continue
        units.extend(x.strip() for x in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])",p) if normalized(x))
    return units

def classify_reference(text):
    """Filter issue-shaped comment text; never validates technical correctness."""
    t=str(text or "").strip(); n=len(words(t))
    if not t: return "missing_comment"
    if ACK.fullmatch(t): return "generic_acknowledgement"
    if n<8: return "short_or_fragmentary"
    if CUE.search(t): return "issue_shaped_actionable_text"
    if t.endswith("?") or re.search(r"\b(?:i think|i wonder|a thought|maybe)\b",t,re.I):
        return "discussion_or_question_without_action_cue"
    return "non_actionable_or_non_issue_comment"

def extract_location(text):
    p=PATH_RE.search(str(text or "")); line=LINE_RE.search(str(text or ""))
    return (p.group(0).replace("\\","/").lower() if p else "",
            next((v for v in line.groups() if v), "") if line else "")

def similarity(candidate,reference,candidate_file="",reference_file=""):
    a,b=normalized(candidate),normalized(reference)
    if a and a==b: return 1.0,"exact_normalized",True
    ta,tb=set(words(a)),set(words(b))
    jac=len(ta&tb)/len(ta|tb) if ta|tb else 0.0
    score=.5*jac+.5*SequenceMatcher(None,a,b).ratio()
    path,_=extract_location(candidate); ref=str(reference_file or "").replace("\\","/").lower()
    same=bool(path and ref and (path==ref or path.endswith("/"+ref)))
    ref_path,ref_line=extract_location(reference)
    same_line=bool(same and ref_line and extract_location(candidate)[1] and ref_line==extract_location(candidate)[1])
    if same: score=min(1.0,score+.10)
    if same_line: score=min(1.0,score+.10)
    return score,("file_line_lexical" if same_line else "location_lexical" if same else "lexical"),same

def assign_one_to_one(candidates,references,threshold=PRIMARY,margin=MARGIN):
    """Maximum-total-similarity one-to-one assignment with deterministic ties."""
    if not candidates or not references: return []
    scores=[[similarity(c["finding_text"],r["reference_text"],c.get("query_file"),r.get("reference_file"))[0]
             for r in references] for c in candidates]
    @lru_cache(None)
    def solve(i,used):
        if i==len(candidates): return 0.0,()
        best_score,tail=solve(i+1,used); best=((i,None),)+tail
        for j in range(len(references)):
            if used&(1<<j): continue
            rest,pairs=solve(i+1,used|(1<<j)); total=scores[i][j]+rest
            if total>best_score: best_score,best=total,((i,j),)+pairs
        return best_score,best
    _,pairs=solve(0,0); out=[]
    for ci,ri in pairs:
        if ri is None: continue
        score,kind,path=similarity(candidates[ci]["finding_text"],references[ri]["reference_text"],
                                   candidates[ci].get("query_file"),references[ri].get("reference_file"))
        exact=normalized(candidates[ci]["finding_text"])==normalized(references[ri]["reference_text"])
        status="matched" if exact or score>=threshold+margin else "uncertain" if score>=threshold-margin else "unmatched"
        out.append({"candidate_index":ci,"reference_index":ri,"score":score,
                    "match_type":kind,"location_match":path,"status":status})
    return out

def score_query(candidates,references,threshold=PRIMARY):
    findings=[x for x in candidates if not x.get("duplicate_of")]
    matches=assign_one_to_one(findings,references,threshold)
    cm={x["candidate_index"]:x for x in matches}; rm={x["reference_index"]:x for x in matches}
    tp=sum(x["status"]=="matched" for x in matches)
    uncertain=sum(x["status"]=="uncertain" for x in matches)
    fp=sum(i not in cm or cm[i]["status"]=="unmatched" for i in range(len(findings)))
    fn=sum(i not in rm or rm[i]["status"]=="unmatched" for i in range(len(references)))
    pd,rd=tp+fp,tp+fn; p=tp/pd if pd else None; r=tp/rd if rd else None
    f=2*p*r/(p+r) if p is not None and r is not None and p+r else (0.0 if p==0 or r==0 else None)
    return {"candidate_findings":len(findings),"reference_issues":len(references),
            "tp_reference_matches":tp,"fp_unmatched_to_available_references":fp,
            "fn_unmatched_reference_comments":fn,"uncertain_candidate_reference_pairs":uncertain,
            "scorable_candidate_denominator":len(findings)-uncertain,
            "scorable_reference_denominator":len(references)-uncertain,
            "precision_reference_match":p,"recall_reference_match":r,"f1_reference_match":f,
            "assignments":matches}

def load_data():
    audit=read_json(AUTO/"validation_report.json")
    if audit.get("status")!="passed": raise ValueError("source automated-evaluation validation did not pass")
    selected_rows=read_json(SOURCE/"selected_query_manifest.json")["selection"]["selected_queries"]
    selected={str(x["query_id"]):x for x in selected_rows}
    held,held_errors=read_jsonl(ROOT/"evaluations/heldout/eval_heldout_queries.jsonl")
    if held_errors: raise ValueError("held-out query JSONL contains malformed records")
    held_by={str(x.get("query_id")):x for x in held}
    by_mode={}; parse_errors=[]
    for mode in MODES:
        rows,errors=read_jsonl(SOURCE/mode/"generations.jsonl")
        by_mode[mode]=rows
        parse_errors.extend({"mode":mode,**e} for e in errors)
    if parse_errors: raise ValueError(f"generation JSONL parse errors: {len(parse_errors)}")
    counts=Counter((str(r.get("query_id")),r.get("mode")) for mode in MODES for r in by_mode[mode])
    expected={(q,m) for q in selected for m in MODES}
    if len(selected)!=50 or set(counts)!=expected or any(n!=1 for n in counts.values()):
        raise ValueError("generation rows do not align one-to-one with the 50-query manifest")
    refs={}; coverage=[]
    for qid in sorted(selected):
        row=next(r for r in by_mode["base"] if str(r.get("query_id"))==qid)
        h=held_by.get(qid)
        if h is None or h.get("query_review_comment")!=row.get("ground_truth_comment"):
            raise ValueError(f"historical comment does not join to held-out query: {qid}")
        comment=str(row.get("ground_truth_comment") or "")
        reviewer=row.get("reviewer")
        cls=classify_reference(comment)
        usable=cls=="issue_shaped_actionable_text"
        if usable:
            refs[qid]=[{"query_id":qid,"reviewer":reviewer,"reference_id":qid+":R1",
                        "reference_text":comment,"reference_file":row.get("file",""),
                        "reference_source":"historical target review comment"}]
        coverage.append({"query_id":qid,"reviewer":reviewer,"pr_number":row.get("pr_number"),
                         "historical_comment_present":bool(comment.strip()),"comment_word_count":len(words(comment)),
                         "reference_classification":cls,"issue_like_reference_eligible":usable,
                         "reference_issue_count":int(usable),"authoritative_verified_issue_count":0,
                         "reference_source":"historical target review comment"})
    return selected,by_mode,refs,coverage

def extract_all(by_mode):
    all_rows=[]; candidates=defaultdict(list); malformed=[]
    for mode in MODES:
        for row in by_mode[mode]:
            qid=str(row.get("query_id","")); text=row.get("generated_comment")
            if not isinstance(text,str) or not text.strip():
                malformed.append({"query_id":qid,"mode":mode,"reason":"missing or empty generated_comment"})
                continue
            seen={}
            for i,unit in enumerate(extract_units(text),1):
                norm=normalized(unit)
                if not norm:
                    malformed.append({"query_id":qid,"mode":mode,"reason":f"empty extracted unit {i}"})
                    continue
                path,line=extract_location(unit)
                key=(norm,path,line); duplicate_of=seen.get(key,"")
                if not duplicate_of: seen[key]=i
                sev=SEVERITY.search(unit)
                record={"query_id":qid,"reviewer":row.get("reviewer"),"mode":mode,
                        "finding_index":i,"finding_text":unit,"location_path":path,
                        "location_line":line,"claimed_severity":(sev.group(1) or sev.group(2)).lower() if sev else "",
                        "duplicate_of":duplicate_of,"query_file":row.get("file",""),
                        "done_reason":(row.get("meta") or {}).get("done_reason","")}
                all_rows.append(record)
                if not duplicate_of: candidates[(qid,mode)].append(record)
    return all_rows,candidates,malformed

def metrics_for_threshold(candidate_by,refs_by,selected,threshold):
    per_query=[]; match_by_key={}
    for qid in sorted(refs_by):
        refs=refs_by[qid]
        for mode in MODES:
            candidates=candidate_by.get((qid,mode),[])
            scored=score_query(candidates,refs,threshold)
            per_query.append({"query_id":qid,"reviewer":selected[qid]["reviewer"],"mode":mode,
                              "threshold":threshold,**{k:v for k,v in scored.items() if k!="assignments"}})
            for match in scored["assignments"]:
                match_by_key[(qid,mode,match["candidate_index"])]=(refs[match["reference_index"]],match)
    return per_query,match_by_key

def aggregate(rows,keys):
    groups=defaultdict(list)
    for row in rows: groups[tuple(row[k] for k in keys)].append(row)
    out=[]
    for key,group in sorted(groups.items()):
        tp=sum(x["tp_reference_matches"] for x in group)
        fp=sum(x["fp_unmatched_to_available_references"] for x in group)
        fn=sum(x["fn_unmatched_reference_comments"] for x in group)
        pd,rd=tp+fp,tp+fn
        p=tp/pd if pd else None; r=tp/rd if rd else None
        f=2*p*r/(p+r) if p is not None and r is not None and p+r else (0.0 if p==0 or r==0 else None)
        outrow=dict(zip(keys,key))
        outrow.update({"eligible_queries":len(group),"reference_comments":sum(x["reference_issues"] for x in group),
                       "candidate_findings":sum(x["candidate_findings"] for x in group),
                       "tp_reference_matches":tp,"fp_unmatched_to_available_references":fp,
                       "fn_unmatched_reference_comments":fn,
                       "uncertain_pairs":sum(x["uncertain_candidate_reference_pairs"] for x in group),
                       "micro_precision_reference_match":p,"micro_recall_reference_match":r,"micro_f1_reference_match":f,
                       "macro_precision_reference_match":statistics.mean([x["precision_reference_match"] for x in group if x["precision_reference_match"] is not None]) if any(x["precision_reference_match"] is not None for x in group) else None,
                       "macro_recall_reference_match":statistics.mean([x["recall_reference_match"] for x in group if x["recall_reference_match"] is not None]) if any(x["recall_reference_match"] is not None for x in group) else None,
                       "macro_f1_reference_match":statistics.mean([x["f1_reference_match"] for x in group if x["f1_reference_match"] is not None]) if any(x["f1_reference_match"] is not None for x in group) else None,
                       "precision_denominator_tp_plus_unmatched_findings":pd,
                       "recall_denominator_tp_plus_unmatched_references":rd})
        out.append(outrow)
    return out

def bootstrap_ci(values,seed):
    rng=random.Random(seed); n=len(values)
    if not n: return None,None
    boot=sorted(statistics.mean(values[rng.randrange(n)] for _ in values) for _ in range(REPS))
    return boot[int(.025*REPS)],boot[min(REPS-1,int(.975*REPS))]

def metric_interval(rows,metric,seed,*,micro=False):
    strata={rv:[x for x in rows if x["reviewer"]==rv] for rv in REVIEWERS}
    if not all(strata[rv] for rv in REVIEWERS): return None,None
    rng=random.Random(seed); samples=[]
    for _ in range(REPS):
        chosen={rv:[strata[rv][rng.randrange(len(strata[rv]))] for _ in strata[rv]] for rv in REVIEWERS}
        if micro:
            tp=sum(x["tp_reference_matches"] for rs in chosen.values() for x in rs)
            fp=sum(x["fp_unmatched_to_available_references"] for rs in chosen.values() for x in rs)
            fn=sum(x["fn_unmatched_reference_comments"] for rs in chosen.values() for x in rs)
            p=tp/(tp+fp) if tp+fp else None; r=tp/(tp+fn) if tp+fn else None
            value={"micro_precision_reference_match":p,"micro_recall_reference_match":r,
                   "micro_f1_reference_match":(2*p*r/(p+r) if p is not None and r is not None and p+r else (0.0 if p==0 or r==0 else None))}[metric]
        else:
            vals=[x[metric] for rs in chosen.values() for x in rs if x[metric] is not None]
            value=statistics.mean(vals) if vals else None
        if value is not None: samples.append(value)
    samples.sort()
    return (samples[int(.025*len(samples))],samples[min(len(samples)-1,int(.975*len(samples)))]) if samples else (None,None)

def add_intervals(aggregated,per_query):
    for row in aggregated:
        mode=row["mode"]; reviewer=row.get("reviewer","all")
        subset=[x for x in per_query if x["mode"]==mode and (reviewer=="all" or x["reviewer"]==reviewer)]
        for j,metric in enumerate(("precision_reference_match","recall_reference_match","f1_reference_match")):
            micro="all"==reviewer
            key=f"{'micro' if micro else 'macro'}_{metric}"
            seed=SEED+MODES.index(mode)*53+j+(200 if reviewer=="all" else REVIEWERS.index(reviewer)*1000)
            lo,hi=metric_interval(subset,key,seed,micro=micro)
            row[key+"_ci_low"]=lo; row[key+"_ci_high"]=hi
    return aggregated

def paired_comparisons(per_query):
    by={(x["query_id"],x["mode"]):x for x in per_query}; out=[]
    metrics=("precision_reference_match","recall_reference_match","f1_reference_match")
    for ia,a in enumerate(MODES):
        for b in MODES[ia+1:]:
            for j,metric in enumerate(metrics):
                strata={}
                for reviewer in REVIEWERS:
                    diffs=[]
                    for qid in sorted(q for q,m in by if m==a and by[(q,a)]["reviewer"]==reviewer and (q,b) in by):
                        va,vb=by[(qid,a)][metric],by[(qid,b)][metric]
                        if va is not None and vb is not None: diffs.append(vb-va)
                    strata[reviewer]=diffs
                    if diffs:
                        seed=SEED+MODES.index(a)*19+MODES.index(b)*7+j+(0 if reviewer==REVIEWERS[0] else 1000)
                        lo,hi=bootstrap_ci(diffs,seed); sd=statistics.stdev(diffs) if len(diffs)>1 else 0
                        out.append({"reviewer":reviewer,"mode_a":a,"mode_b":b,"metric":metric,
                                    "paired_queries":len(diffs),"mean_difference_b_minus_a":statistics.mean(diffs),
                                    "paired_dz":statistics.mean(diffs)/sd if sd else None,
                                    "bootstrap_95_low":lo,"bootstrap_95_high":hi,"seed":seed,"bootstrap_replicates":REPS})
                if all(strata[x] for x in REVIEWERS):
                    seed=SEED+MODES.index(a)*19+MODES.index(b)*7+j+2000
                    rng=random.Random(seed); boot=[]
                    for _ in range(REPS):
                        boot.append(statistics.mean(statistics.mean(v[rng.randrange(len(v))] for _ in v)
                                                    for v in (strata[x] for x in REVIEWERS)))
                    boot.sort(); pooled=[d for x in REVIEWERS for d in strata[x]]
                    mean=statistics.mean(statistics.mean(strata[x]) for x in REVIEWERS)
                    sd=statistics.stdev(pooled) if len(pooled)>1 else 0
                    out.append({"reviewer":"all_equal_reviewer_weight","mode_a":a,"mode_b":b,"metric":metric,
                                "paired_queries":len(pooled),"mean_difference_b_minus_a":mean,
                                "paired_dz":mean/sd if sd else None,
                                "bootstrap_95_low":boot[int(.025*REPS)],"bootstrap_95_high":boot[min(REPS-1,int(.975*REPS))],
                                "seed":seed,"bootstrap_replicates":REPS})
    return out

def coverage_summary(rows):
    out=[]
    for rv in (*REVIEWERS,"all"):
        group=[x for x in rows if rv=="all" or x["reviewer"]==rv]
        eligible=sum(x["issue_like_reference_eligible"] for x in group)
        out.append({"reviewer":rv,"heldout_queries":len(group),"historical_comments_present":sum(x["historical_comment_present"] for x in group),
                    "issue_shaped_comment_candidate_queries":eligible,"heuristic_reference_candidate_count":eligible,
                    "queries_without_issue_shaped_comment_candidate":len(group)-eligible,"authoritative_reference_queries":0,
                    "authoritative_issue_labels":0,"issue_like_comment_coverage":eligible/len(group) if group else None,
                    "reference_source_type":"historical target review comment",
                    "limitation":"Heuristic text candidate only; unverified and non-exhaustive."})
    return out

def sensitivity(candidate_by,refs_by,selected):
    rows=[]
    for threshold in THRESHOLDS:
        per,_=metrics_for_threshold(candidate_by,refs_by,selected,threshold)
        for agg in aggregate(per,["mode"]): rows.append({"threshold":threshold,**agg})
    return rows

def rankings(rows):
    out={}
    for threshold in THRESHOLDS:
        subset=[r for r in rows if r["threshold"]==threshold]
        values={r["micro_f1_reference_match"] for r in subset}
        if len(values)<=1: out[threshold]={"status":"all_tied_or_undefined","modes":list(MODES)}
        else:
            subset.sort(key=lambda r:(r["micro_f1_reference_match"] is not None,r["micro_f1_reference_match"] or -1),reverse=True)
            out[threshold]={"status":"exploratory_proxy_order_only","modes":[r["mode"] for r in subset]}
    return out

def input_hashes():
    paths=[SOURCE/"manifest.json",SOURCE/"selected_query_manifest.json",SOURCE/"validation_audit.json",
           SOURCE/"recovery_summary.json",SOURCE/"recovery_metadata_note.md",
           AUTO/"validation_report.json",READINESS,ROOT/"evaluations/heldout/eval_heldout_queries.jsonl"]
    paths += [SOURCE/m/"generations.jsonl" for m in MODES]
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

def write_figures(coverage, mode_rows, reviewer_rows, per_query, paired, sensitivity_rows):
    OUT.mkdir(parents=True,exist_ok=True)
    modes=list(MODES)
    fig,axs=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    for ax,metric,title in zip(axs,("micro_precision_reference_match","micro_recall_reference_match","micro_f1_reference_match"),("Precision","Recall","F1")):
        vals=[next(x for x in mode_rows if x["mode"]==m).get(metric) for m in modes]
        los=[next(x for x in mode_rows if x["mode"]==m).get(metric+"_ci_low") for m in modes]
        his=[next(x for x in mode_rows if x["mode"]==m).get(metric+"_ci_high") for m in modes]
        err=[[max(0,(v or 0)-(l or 0)) for v,l in zip(vals,los)],[max(0,(h or 0)-(v or 0)) for v,h in zip(vals,his)]]
        ax.bar(range(4),[v or 0 for v in vals],color=[COLORS[m] for m in modes]); ax.errorbar(range(4),[v or 0 for v in vals],yerr=err,fmt="none",ecolor="black",capsize=3)
        ax.set_xticks(range(4),modes,rotation=25,ha="right"); ax.set_ylim(0,1); ax.set_title(title); ax.grid(axis="y",alpha=.2)
    fig.suptitle("Reference-comment match metrics (not review correctness)"); fig.savefig(OUT/"reference_match_metrics.png",dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4),constrained_layout=True)
    for key,label in (("tp_reference_matches","Matched"),("fp_unmatched_to_available_references","Unmatched findings"),("fn_unmatched_reference_comments","Unmatched reference comments")):
        ax.plot(modes,[next(x for x in mode_rows if x["mode"]==m)[key] for m in modes],marker="o",label=label)
    ax.set_xticks(range(4),modes,rotation=20); ax.set_ylabel("Count across eligible queries"); ax.legend(); ax.grid(alpha=.2); fig.savefig(OUT/"reference_match_counts.png",dpi=180); plt.close(fig)
    metric="macro_f1_reference_match"; matrix=[]
    for rv in REVIEWERS:
        matrix.append([next(x for x in reviewer_rows if x["reviewer"]==rv and x["mode"]==m).get(metric) for m in modes])
    fig,ax=plt.subplots(figsize=(7,3.5),constrained_layout=True); im=ax.imshow([[v if v is not None else float("nan") for v in row] for row in matrix],vmin=0,vmax=1,cmap="viridis")
    for i,row in enumerate(matrix):
        for j,v in enumerate(row): ax.text(j,i,"NA" if v is None else f"{v:.2f}",ha="center",va="center",color="white" if v is not None and v<.55 else "black")
    ax.set_xticks(range(4),modes,rotation=20); ax.set_yticks(range(2),REVIEWERS); ax.set_title("Reviewer × mode macro reference-match F1"); fig.colorbar(im,ax=ax); fig.savefig(OUT/"reviewer_mode_reference_heatmap.png",dpi=180); plt.close(fig)
    rows=[x for x in paired if x["reviewer"]=="all_equal_reviewer_weight" and x["metric"]=="f1_reference_match"]
    fig,ax=plt.subplots(figsize=(9,5),constrained_layout=True); y=range(len(rows)); vals=[x["mean_difference_b_minus_a"] for x in rows]
    ax.errorbar(vals,y,xerr=[[v-x["bootstrap_95_low"] for v,x in zip(vals,rows)],[x["bootstrap_95_high"]-v for v,x in zip(vals,rows)]],fmt="o",capsize=3)
    ax.axvline(0,color="black",lw=1); ax.set_yticks(list(y),[f"{x['mode_b']} − {x['mode_a']}" for x in rows]); ax.set_xlabel("Paired F1 difference (B − A), 95% query bootstrap CI"); fig.savefig(OUT/"paired_reference_f1_differences.png",dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4),constrained_layout=True)
    for m in modes:
        rs=[x for x in sensitivity_rows if x["mode"]==m]; ax.plot([x["threshold"] for x in rs],[x["micro_f1_reference_match"] or 0 for x in rs],marker="o",label=m,color=COLORS[m])
    ax.set_xlabel("Similarity threshold"); ax.set_ylabel("Micro reference-match F1"); ax.set_ylim(0,1); ax.legend(); ax.grid(alpha=.2); fig.savefig(OUT/"reference_threshold_sensitivity.png",dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4),constrained_layout=True); rs=[x for x in coverage if x["reviewer"] in REVIEWERS]
    ax.bar([x["reviewer"] for x in rs],[x["issue_shaped_comment_candidate_queries"] for x in rs],color="#4C78A8"); ax.set_ylabel("Queries with issue-shaped historical comment"); ax.set_ylim(0,max(x["heldout_queries"] for x in rs));
    for i,x in enumerate(rs): ax.text(i,x["issue_shaped_comment_candidate_queries"],f"{x['issue_shaped_comment_candidate_queries']}/{x['heldout_queries']}",ha="center",va="bottom")
    fig.savefig(OUT/"reference_coverage_by_reviewer.png",dpi=180); plt.close(fig)

def write_report(manifest, coverage, modes, reviewers, sensitivity_rows, comparisons, malformed):
    def fmt(v): return "NA" if v is None else f"{v:.3f}"
    lines=["# Automated reference-comment matching evaluation", "",
           "## Scope and interpretation", "",
           "This is a deterministic lexical comparison against historical target review comments. It does not measure objective review correctness. The source readiness audit found no authoritative, independently verified, exhaustive issue labels. Historical comments are partial and unverified; an unmatched generated finding is only unmatched to the available reference comment, and an unmatched comment is not proof of a real missed bug.", "",
           "The rule below identifies issue-shaped comment text by a length/action-cue heuristic. It does not validate that the comment is correct or a defect. This analysis therefore labels the 33 resulting rows as heuristic reference-comment candidates, not verified issue labels. Seventeen queries without such a candidate are excluded from reference metrics; they are never assigned zero recall.", "",
           "The failed Qwen judge was not read or used. No human ratings, severity ratings, false-positive verification, localization, or actionability labels are available. No causal claim about LoRA or RAG is supported because mode prompts differ.", "",
           "## Data coverage", "",
           "| Reviewer | Held-out queries | Heuristic reference-comment candidates | Excluded queries | Verified issue labels |", "|---|---:|---:|---:|---:|"]
    for x in coverage:
        if x["reviewer"]!="all": lines.append(f"| {x['reviewer']} | {x['heldout_queries']} | {x['issue_shaped_comment_candidate_queries']} | {x['queries_without_issue_shaped_comment_candidate']} | 0 |")
    x=next(x for x in coverage if x["reviewer"]=="all")
    lines.append(f"| **All** | **{x['heldout_queries']}** | **{x['issue_shaped_comment_candidate_queries']}** | **{x['queries_without_issue_shaped_comment_candidate']}** | **0** |")
    lines += ["", "Historical review comments and the held-out query artifact were joined by query ID and text. The selected-query manifest and 4×50 generation records align one-to-one. Cleaned corpus labels such as `is_code_related` and `led_to_code_change` describe corpus/comment properties; they are not independently verified issue labels. PR diffs and context support expert inspection but do not provide exhaustive issue inventories.", "",
              "## Method", "",
              f"Generated review text was split into Markdown list items or sentence-like prose units. Exact normalized text receives an automatic match. Other pairs use a deterministic score: 0.5 token-set Jaccard + 0.5 character sequence similarity, plus 0.10 when a file path named in the finding matches the historical comment's file and another 0.10 for an explicitly matching line number. One-to-one maximum-total-score assignment is applied within each query and mode. The primary threshold is {PRIMARY:.2f}; pairs within ±{MARGIN:.3f} are uncertain and excluded from the TP/FP/FN denominators. Matching thresholds evaluated: {', '.join(f'{t:.2f}' for t in THRESHOLDS)}. Duplicate normalized findings at the same extracted location are excluded after their first occurrence.", "",
              "TP means a deterministic text match to a heuristic historical-comment candidate. FP is explicitly `unmatched to available references`, not verified false. FN is an unmatched historical comment candidate, not a confirmed missed bug. Precision denominator = TP + unmatched distinct findings; recall denominator = TP + unmatched reference comments. Macro metrics average only defined per-query ratios; micro metrics sum counts. Zero denominators are undefined. Bootstrap intervals resample queries within reviewer strata, with fixed seed and 10,000 replicates. Paired contrasts use identical eligible queries and equal reviewer weighting for pooled contrasts.", "",
              f"Malformed outputs recorded: {malformed}. See `malformed_outputs.csv`. Claimed severity is extracted for descriptive inspection only and never treated as verified severity.", "",
              "## Primary results at threshold 0.60", "",
              "| Mode | Eligible queries | TP | Unmatched findings | Unmatched comment candidates | Precision | Recall | F1 | Micro F1 95% query-bootstrap CI |", "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for x in modes:
        lo,hi=x.get("micro_f1_reference_match_ci_low"),x.get("micro_f1_reference_match_ci_high")
        ci="NA" if lo is None else f"[{lo:.3f}, {hi:.3f}]"
        lines.append(f"| {x['mode']} | {x['eligible_queries']} | {x['tp_reference_matches']} | {x['fp_unmatched_to_available_references']} | {x['fn_unmatched_reference_comments']} | {fmt(x['micro_precision_reference_match'])} | {fmt(x['micro_recall_reference_match'])} | {fmt(x['micro_f1_reference_match'])} | {ci} |")
    lines += ["", "These zero matches at the primary threshold are an observed limitation of this lexical proxy, not evidence that generated findings are invalid. Therefore these values must not be used as quality rankings or as bug-detection accuracy. At thresholds below 0.40, a small number of lexical matches appear; those are still unverified and sensitive to the threshold.", "",
              "## Threshold sensitivity", "",
              "| Threshold | Mode | TP | Unmatched findings | Unmatched comments | Precision | Recall | F1 |", "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for x in sensitivity_rows:
        lines.append(f"| {x['threshold']:.2f} | {x['mode']} | {x['tp_reference_matches']} | {x['fp_unmatched_to_available_references']} | {x['fn_unmatched_reference_comments']} | {fmt(x['micro_precision_reference_match'])} | {fmt(x['micro_recall_reference_match'])} | {fmt(x['micro_f1_reference_match'])} |")
    lines += ["", "At 0.30, `lora` receives two lexical matches; other modes receive none. At thresholds 0.40–0.70, all modes have zero matches and identical zero F1, so their ranking is undefined. This instability reinforces that threshold results are exploratory text-overlap measurements only.", "",
              "## Paired comparisons and figures", "",
              "Paired metric estimates and 95% query-bootstrap intervals are in `paired_metric_comparisons.csv`; per-reviewer and per-mode estimates are in `metrics_by_reviewer_mode.csv`. With zero primary matches, these contrasts do not support claims about reviewer quality.", "",
              "Figures (all from observed values): `reference_match_metrics.png`, `reference_match_counts.png`, `reviewer_mode_reference_heatmap.png`, `paired_reference_f1_differences.png`, `reference_threshold_sensitivity.png`, `reference_coverage_by_reviewer.png`.", "",
              "## Reproduction and provenance", "",
              "Run from the repository root: `python scripts/evaluation/reference_match_metrics.py`. Optional CLI settings are `--primary-threshold`, `--thresholds`, `--uncertainty-margin`, `--seed`, `--bootstrap-replicates`, and `--output`. The default writes to `evaluations/reference_matching/reference_match_20261020_01/`. It reads local generation JSONL, query manifest, held-out query JSONL, the prior automated bundle validation report, and the readiness report. `run_manifest.json` records SHA-256 hashes. It does not read private unblinding files, annotation packets, judge caches, or human rating sheets, and performs no inference or network calls.", "",
              "Prior evaluation bundles and generation artifacts remain unmodified.", ""]
    (OUT/"final_research_report.md").write_text("\n".join(lines),encoding="utf-8")
    (OUT/"README.md").write_text("# Reproduce this analysis\n\nFrom repository root, run:\n\n```powershell\npython scripts/evaluation/reference_match_metrics.py\n```\n\nThe analysis is local and deterministic (bootstrap seed 20261020). It writes the reference coverage, per-finding match records, per-query and aggregate metrics, threshold sensitivity, paired comparisons, figures, and a hash manifest here. Interpret every score as a match to partial historical comment text, not correctness. See `final_research_report.md`.\n",encoding="utf-8")

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    selected,by_mode,refs,coverage=load_data()
    all_findings,candidate_by,malformed=extract_all(by_mode)
    per,match_by=metrics_for_threshold(candidate_by,refs,selected,PRIMARY)
    modes=add_intervals(aggregate(per,["mode"]),per)
    reviewers=add_intervals(aggregate(per,["reviewer","mode"]),per)
    comparisons=paired_comparisons(per); sens=sensitivity(candidate_by,refs,selected)
    finding_matches=[]
    for row in all_findings:
        key=(row["query_id"],row["mode"])
        deduped=candidate_by.get(key,[])
        candidate_index=next((i for i,x in enumerate(deduped) if x is row),None)
        ref_match=match_by.get((key[0],key[1],candidate_index)) if candidate_index is not None else None
        eligible=key[0] in refs
        if row["duplicate_of"]: status="duplicate_excluded"; score=""; ref_text=""; typ=""
        elif not eligible: status="not_evaluated_no_usable_reference"; score=""; ref_text=""; typ=""
        elif ref_match:
            ref,match=ref_match; status=match["status"]
            if status=="unmatched": status="unmatched_to_available_references"
            score=match["score"]; ref_text=ref["reference_text"]; typ=match["match_type"]
        else: status="unmatched_to_available_references"; score=""; ref_text=""; typ=""
        finding_matches.append({**row,"primary_threshold":PRIMARY,"match_status":status,"similarity":score,"match_type":typ,"matched_reference_text":ref_text})
    cov=coverage_summary(coverage)
    write_csv(OUT/"reference_coverage.csv",cov)
    write_csv(OUT/"finding_matches.csv",finding_matches)
    write_csv(OUT/"generated_findings.csv",all_findings)
    write_csv(OUT/"malformed_outputs.csv",malformed,fields=(list(malformed[0]) if malformed else ["query_id","mode","reason"]))
    write_csv(OUT/"per_query_metrics.csv",per)
    write_csv(OUT/"metrics_by_mode.csv",modes)
    write_csv(OUT/"metrics_by_reviewer_mode.csv",reviewers)
    write_csv(OUT/"threshold_sensitivity.csv",sens)
    write_csv(OUT/"paired_metric_comparisons.csv",comparisons)
    write_figures(cov,modes,reviewers,per,comparisons,sens)
    hashes=input_hashes()
    manifest={"status":"completed","created_utc":datetime.now(timezone.utc).isoformat(),"script":"scripts/evaluation/reference_match_metrics.py","primary_threshold":PRIMARY,"thresholds":THRESHOLDS,"uncertainty_margin":MARGIN,"bootstrap_replicates":REPS,"seed":SEED,"input_sha256":hashes,"source_validation_status":"passed","eligible_queries":sum(x["issue_like_reference_eligible"] for x in coverage),"total_queries":len(coverage),"authoritative_issue_labels":0,"failed_qwen_judge_used":False,"private_unblinding_files_read":False}
    (OUT/"run_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    write_report(manifest,cov,modes,reviewers,sens,comparisons,len(malformed))
    return {"coverage":cov,"mode_metrics":modes,"reviewer_metrics":reviewers,"sensitivity":sens,"rankings":rankings(sens),"malformed":len(malformed),"out":str(OUT)}

def main():
    global OUT
    global PRIMARY,THRESHOLDS,MARGIN,SEED,REPS
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,default=OUT)
    ap.add_argument("--primary-threshold",type=float,default=PRIMARY)
    ap.add_argument("--thresholds",type=float,nargs="+",default=list(THRESHOLDS))
    ap.add_argument("--uncertainty-margin",type=float,default=MARGIN)
    ap.add_argument("--seed",type=int,default=SEED)
    ap.add_argument("--bootstrap-replicates",type=int,default=REPS)
    args=ap.parse_args()
    if not 0<=args.primary_threshold<=1 or any(not 0<=v<=1 for v in args.thresholds): ap.error("thresholds must be between 0 and 1")
    if args.uncertainty_margin<0 or args.bootstrap_replicates<1: ap.error("margin must be non-negative and bootstrap replicates positive")
    OUT=args.output; PRIMARY=args.primary_threshold; THRESHOLDS=tuple(sorted(set(args.thresholds)))
    MARGIN=args.uncertainty_margin; SEED=args.seed; REPS=args.bootstrap_replicates
    result=run()
    print(json.dumps({"output":result["out"],"coverage":result["coverage"],"mode_metrics":[
        {k:r.get(k) for k in ("mode","eligible_queries","candidate_findings","tp_reference_matches","fp_unmatched_to_available_references","fn_unmatched_reference_comments","micro_precision_reference_match","micro_recall_reference_match","micro_f1_reference_match","micro_f1_reference_match_ci_low","micro_f1_reference_match_ci_high")}
        for r in result["mode_metrics"]],"rankings":result["rankings"],"malformed_outputs":result["malformed"]},indent=2))

if __name__=="__main__": main()
