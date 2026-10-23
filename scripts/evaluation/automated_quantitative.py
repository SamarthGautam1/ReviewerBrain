"""Analyze frozen main-evaluation records without quality labels or inference."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "evaluations" / "inference" / "main_eval_50_examples_20261019_01"
OUT = ROOT / "evaluations" / "automated_quantitative" / "automated_eval_20261020_04"
MODES = ("base", "base_rag", "lora", "lora_rag")
REVIEWERS = ("thockin", "ezyang")
SEED = 20261020
REPS = 10000
METRICS = ("latency_s", "prompt_tokens", "generated_tokens", "prompt_processing_ms",
           "generation_ms", "output_words")
COLORS = {"base": "#4C78A8", "base_rag": "#F58518", "lora": "#54A24B", "lora_rag": "#E45756"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    rows, errors = [], []
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                errors.append({"line": line_no, "error": "blank line"})
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("record must be an object")
                rows.append(row)
            except (json.JSONDecodeError, ValueError) as exc:
                errors.append({"line": line_no, "error": str(exc)})
    return rows, errors


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def word_count(text):
    return len(re.findall(r"\b\w+\b", text or ""))


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    pos = (len(ordered) - 1) * p
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] if lo == hi else ordered[lo] * (hi - pos) + ordered[hi] * (pos - lo)


def metric_value(row, metric):
    meta = row.get("meta") or {}
    timing = meta.get("server_timings") or {}
    return {
        "latency_s": meta.get("latency_s"),
        "prompt_tokens": meta.get("prompt_eval_count"),
        "generated_tokens": meta.get("eval_count"),
        "prompt_processing_ms": timing.get("prompt_ms"),
        "generation_ms": timing.get("predicted_ms"),
        "output_words": word_count(row.get("generated_comment", "")),
    }[metric]


def extract_units(text):
    """Extract explicit Markdown list items as conservative finding-like units."""
    units = []
    for line in (text or "").splitlines():
        match = re.match(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)(.+?)\s*$", line)
        if match:
            body = match.group(1).strip()
            if body:
                units.append(body)
    return units


def normalized_tokens(text):
    return re.findall(r"[a-z0-9_]+", (text or "").lower())


def overlap_ratio(output, target):
    """Multiset token recall against historical text; a lexical proxy only."""
    from collections import Counter
    a, b = Counter(normalized_tokens(output)), Counter(normalized_tokens(target))
    denom = sum(b.values())
    return sum((a & b).values()) / denom if denom else None


def summarize(group, reviewer="all", mode="all"):
    rows = list(group)
    outputs = [r.get("generated_comment") or "" for r in rows]
    lat = [metric_value(r, "latency_s") for r in rows]
    generated = [metric_value(r, "generated_tokens") for r in rows]
    prompt = [metric_value(r, "prompt_tokens") for r in rows]
    ptime = [metric_value(r, "prompt_processing_ms") for r in rows]
    gtime = [metric_value(r, "generation_ms") for r in rows]
    lengths = [word_count(t) for t in outputs]
    findings = [extract_units(t) for t in outputs]
    flat = [x for part in findings for x in part]
    unique_flat = [set(re.sub(r"\W+", " ", x.lower()).strip() for x in part) for part in findings]
    exact_pairs = near_pairs = 0
    for units in findings:
        for a, b in itertools.combinations(units, 2):
            if re.sub(r"\W+", " ", a.lower()).strip() == re.sub(r"\W+", " ", b.lower()).strip():
                exact_pairs += 1
            elif SequenceMatcher(None, a.lower(), b.lower()).ratio() >= .90:
                near_pairs += 1
    location_pat = re.compile(r"(?:\b[\w./-]+\.(?:py|go|cc|cpp|h|hpp|rs|java|ts|js)\b|\bline\s+\d+|:\d+(?::\d+)?\b)", re.I)
    target_overlap = [overlap_ratio(r.get("generated_comment", ""), r.get("ground_truth_comment", ""))
                      for r in rows]
    target_overlap = [x for x in target_overlap if x is not None]
    out = {"reviewer": reviewer, "mode": mode, "n_records": len(rows),
           "nonempty_outputs": sum(bool(t.strip()) for t in outputs),
           "nonempty_rate": sum(bool(t.strip()) for t in outputs) / len(rows) if rows else None,
           "mean_latency_s": statistics.mean(lat) if lat else None,
           "median_latency_s": statistics.median(lat) if lat else None,
           "sd_latency_s": statistics.stdev(lat) if len(lat) > 1 else 0 if lat else None,
           "min_latency_s": min(lat) if lat else None, "max_latency_s": max(lat) if lat else None,
           "q1_latency_s": percentile(lat, .25), "q3_latency_s": percentile(lat, .75),
           "iqr_latency_s": percentile(lat, .75) - percentile(lat, .25) if lat else None,
           "mean_prompt_processing_ms": statistics.mean(ptime) if ptime else None,
           "mean_generation_ms": statistics.mean(gtime) if gtime else None,
           "mean_prompt_tokens": statistics.mean(prompt) if prompt else None,
           "mean_generated_tokens": statistics.mean(generated) if generated else None,
           "mean_output_words": statistics.mean(lengths) if lengths else None,
           "median_output_words": statistics.median(lengths) if lengths else None,
           "sd_output_words": statistics.stdev(lengths) if len(lengths) > 1 else 0 if lengths else None,
           "min_output_words": min(lengths) if lengths else None,
           "max_output_words": max(lengths) if lengths else None,
           "q1_output_words": percentile(lengths, .25), "q3_output_words": percentile(lengths, .75),
           "mean_prompt_tokens_per_s": statistics.mean([metric_value(r, "prompt_tokens") * 1000 / metric_value(r, "prompt_processing_ms") for r in rows if metric_value(r, "prompt_processing_ms")]),
           "mean_generated_tokens_per_s": statistics.mean([metric_value(r, "generated_tokens") * 1000 / metric_value(r, "generation_ms") for r in rows if metric_value(r, "generation_ms")]),
           "markdown_list_output_rate": sum(bool(x) for x in findings) / len(rows) if rows else None,
           "list_item_findings": len(flat), "list_findings_per_review": len(flat) / len(rows) if rows else None,
           "unique_list_items_exact": sum(len(x) for x in unique_flat),
           "reviews_with_exact_duplicate_units": sum(len(part) != len(unique) for part, unique in zip(findings, unique_flat)),
           "exact_duplicate_review_rate": sum(len(part) != len(unique) for part, unique in zip(findings, unique_flat)) / len(rows) if rows else None,
           "near_duplicate_unit_pairs_ge_0_90_per_review": near_pairs / len(rows) if rows else None,
           "location_pattern_output_rate": sum(bool(location_pat.search(t)) for t in outputs) / len(rows) if rows else None,
           "exact_duplicate_unit_pairs": exact_pairs, "near_duplicate_unit_pairs_ge_0_90": near_pairs,
           "historical_comment_token_recall_proxy_mean": statistics.mean(target_overlap) if target_overlap else None,
           "historical_comment_overlap_denominator": len(target_overlap)}
    return out


def bootstrap_paired(a_by_q, b_by_q, selected_by_id, seed=SEED, reps=REPS):
    strata = {}
    for reviewer in REVIEWERS:
        ids = sorted(q for q in a_by_q.keys() & b_by_q.keys()
                     if selected_by_id.get(q, {}).get("reviewer") == reviewer)
        strata[reviewer] = [b_by_q[q] - a_by_q[q] for q in ids]
    if not all(strata.values()):
        return None
    pooled = [d for values in strata.values() for d in values]
    mean = statistics.mean(statistics.mean(x) for x in strata.values())
    sd = statistics.stdev(pooled) if len(pooled) > 1 else 0
    rng = random.Random(seed)
    boot = sorted(statistics.mean(statistics.mean(vals[rng.randrange(len(vals))] for _ in vals)
                                  for vals in strata.values()) for _ in range(reps))
    a_mean = None
    return {"n_pairs": len(pooled), "mean_delta_b_minus_a": mean,
            "median_delta": statistics.median(pooled),
            "paired_standardized_effect_dz": mean / sd if sd else None,
            "relative_change_pct": None,
            "bootstrap_95_ci_low": boot[int(.025 * reps)],
            "bootstrap_95_ci_high": boot[min(reps - 1, int(.975 * reps))],
            "bootstrap_replicates": reps, "seed": seed}


def validation(source=SOURCE):
    source = Path(source)
    errors, checks = [], {}
    manifest_path, selected_path = source / "manifest.json", source / "selected_query_manifest.json"
    manifest, selected = read_json(manifest_path), read_json(selected_path)
    query_ids = [str(x) for x in manifest.get("sample", {}).get("query_ids", [])]
    selected_rows = selected.get("selection", {}).get("selected_queries", [])
    selected_by_id = {str(r.get("query_id")): r for r in selected_rows}
    if len(query_ids) != 50 or len(set(query_ids)) != 50:
        errors.append("manifest query IDs must contain 50 unique values")
    if set(query_ids) != set(selected_by_id):
        errors.append("run manifest and selected-query manifest IDs differ")
    records, errors_by_mode = [], {}
    for mode in MODES:
        path = source / mode / "generations.jsonl"
        rows, parse_errors = read_jsonl(path) if path.exists() else ([], [{"line": 0, "error": "file missing"}])
        errors_by_mode[mode] = parse_errors
        if len(rows) != 50:
            errors.append(f"{mode}: expected 50 records, found {len(rows)}")
        if parse_errors:
            errors.append(f"{mode}: {len(parse_errors)} JSONL parse errors")
        records.extend(rows)
    combos, duplicates, missing, unexpected = validate_record_set(query_ids, records)
    if duplicates: errors.append(f"{len(duplicates)} duplicate query/mode combinations")
    if missing: errors.append(f"{len(missing)} missing query/mode combinations")
    if unexpected: errors.append(f"{len(unexpected)} unexpected query/mode combinations")
    held_rows, held_errors = read_jsonl(ROOT / "evaluations/heldout/eval_heldout_queries.jsonl")
    held_by_id = {str(row.get("query_id")): row for row in held_rows}
    held_prs = defaultdict(set)
    for held in held_rows:
        held_prs[held.get("reviewer")].add(held.get("query_pr_number"))
    output_issues, metadata_issues, retrieval_issues = [], [], []
    for r in records:
        mode, qid = r.get("mode"), str(r.get("query_id", ""))
        sel = selected_by_id.get(qid, {})
        if mode not in MODES or r.get("reviewer") != sel.get("reviewer") or r.get("pr_number") != sel.get("pr_number"):
            output_issues.append({"query_id": qid, "mode": mode, "issue": "selected manifest join mismatch"})
        held = held_by_id.get(qid)
        if (held is None or held.get("reviewer") != r.get("reviewer") or
                held.get("query_pr_number") != r.get("pr_number") or
                held.get("query_review_comment") != r.get("ground_truth_comment")):
            output_issues.append({"query_id": qid, "mode": mode, "issue": "held-out artifact join mismatch"})
        comment, meta = r.get("generated_comment"), r.get("meta") or {}
        if not isinstance(comment, str) or not comment.strip() or r.get("error"):
            output_issues.append({"query_id": qid, "mode": mode, "issue": "empty output or recorded error"})
        if not isinstance(meta.get("latency_s"), (int, float)) or meta.get("latency_s", 0) <= 0:
            metadata_issues.append({"query_id": qid, "mode": mode, "field": "latency_s"})
        for k in ("prompt_eval_count", "eval_count"):
            if not isinstance(meta.get(k), int) or isinstance(meta.get(k), bool) or meta.get(k) < 0:
                metadata_issues.append({"query_id": qid, "mode": mode, "field": k})
        timing = meta.get("server_timings") or {}
        for k in ("prompt_ms", "predicted_ms"):
            if not isinstance(timing.get(k), (int, float)) or timing.get(k) < 0:
                metadata_issues.append({"query_id": qid, "mode": mode, "field": f"server_timings.{k}"})
        uses_rag = mode in ("base_rag", "lora_rag")
        retrieved = r.get("retrieved")
        if uses_rag:
            retrieved = retrieved or []
            if not isinstance(retrieved, list) or len(retrieved) > 3:
                retrieval_issues.append({"query_id": qid, "mode": mode, "issue": "retrieval shape or top-k violation"})
            for e in retrieved if isinstance(retrieved, list) else []:
                if not isinstance(e, dict):
                    retrieval_issues.append({"query_id": qid, "mode": mode, "issue": "evidence row is not an object"})
                    continue
                if not isinstance(e.get("cos"), (float, int)) or not math.isfinite(e["cos"]) or not .5 <= e["cos"] <= 1:
                    retrieval_issues.append({"query_id": qid, "mode": mode, "issue": "similarity outside [0.5,1]"})
                if (e.get("pr_number") == r.get("pr_number") or
                        e.get("pr_number") in held_prs.get(r.get("reviewer"), set()) or
                        not str(e.get("doc_id", "")).startswith(str(r.get("reviewer")) + ":") or
                        not e.get("document") or not isinstance(e.get("pr_number"), int) or
                        (r.get("ground_truth_comment") and e.get("comment") == r.get("ground_truth_comment"))):
                    retrieval_issues.append({"query_id": qid, "mode": mode, "issue": "query/held-out PR, target comment, reviewer, or evidence mismatch"})
        elif retrieved not in (None, []):
            retrieval_issues.append({"query_id": qid, "mode": mode, "issue": "unexpected retrieval in non-RAG mode"})
    if output_issues: errors.append(f"{len(output_issues)} output/join issues")
    if metadata_issues: errors.append(f"{len(metadata_issues)} metadata issues")
    if retrieval_issues: errors.append(f"{len(retrieval_issues)} retrieval issues")
    reviewer_counts = {rv: sum(sel.get("reviewer") == rv for sel in selected_rows) for rv in REVIEWERS}
    reviewer_prs = {rv: len({sel.get("pr_number") for sel in selected_rows if sel.get("reviewer") == rv}) for rv in REVIEWERS}
    if reviewer_counts != {rv: 25 for rv in REVIEWERS} or reviewer_prs != {rv: 25 for rv in REVIEWERS}:
        errors.append("selected manifest must have 25 distinct PRs per reviewer")
    original_audit = read_json(source / "validation_audit.json")
    final_audit_path = ROOT / "evaluations/finalization/main_eval_50_examples_20261019_01/validation_report.json"
    prior_audit = read_json(final_audit_path)
    original_audit_passed = original_audit.get("fully_valid_200_outputs") is True
    if not original_audit_passed or prior_audit.get("status") != "passed":
        errors.append("a previously recorded audit is not passed")
    summary_rows = read_csv(source / "results_summary_by_reviewer_mode.csv")
    grouped = defaultdict(list)
    for row in records:
        grouped[(row.get("reviewer"), row.get("mode"))].append(row)
    summary_issues = []
    summary_getters = {
        "n_records": lambda r: 1,
        "mean_latency_s": lambda r: metric_value(r, "latency_s"),
        "mean_prompt_tokens": lambda r: metric_value(r, "prompt_tokens"),
        "mean_generated_tokens": lambda r: metric_value(r, "generated_tokens"),
        "mean_prompt_processing_ms": lambda r: metric_value(r, "prompt_processing_ms"),
        "mean_generation_ms": lambda r: metric_value(r, "generation_ms"),
        "mean_output_words": lambda r: metric_value(r, "output_words"),
    }
    for row in summary_rows:
        group = grouped.get((row.get("reviewer"), row.get("mode")), [])
        for field, getter in summary_getters.items():
            try:
                expected_value = len(group) if field == "n_records" else statistics.mean(getter(r) for r in group)
                if abs(float(row[field]) - expected_value) > .011:
                    summary_issues.append({"reviewer": row.get("reviewer"), "mode": row.get("mode"), "field": field})
            except (KeyError, TypeError, ValueError, statistics.StatisticsError):
                summary_issues.append({"reviewer": row.get("reviewer"), "mode": row.get("mode"), "field": field})
    if len(summary_rows) != 8:
        summary_issues.append({"issue": "expected eight summary rows"})
    if held_errors:
        errors.append(f"{len(held_errors)} held-out JSONL parse errors")
    if summary_issues:
        errors.append(f"{len(summary_issues)} source summary inconsistencies")
    prior_manifest_path = final_audit_path.parent / "run_manifest.json"
    prior_hashes = read_json(prior_manifest_path).get("source_files_sha256", {})
    ignored_hash_names = {"blinded_human_rating_sheet.csv", "human_rating_rubric.txt"}
    compared_hashes = {}
    hash_mismatches = []
    for rel, expected_hash in prior_hashes.items():
        if Path(rel).name in ignored_hash_names:
            continue
        path = ROOT / rel
        if not path.exists():
            hash_mismatches.append({"path": rel, "issue": "missing"})
            continue
        actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        compared_hashes[rel] = actual_hash
        if actual_hash != expected_hash:
            hash_mismatches.append({"path": rel, "issue": "hash mismatch"})
    if hash_mismatches:
        errors.append(f"{len(hash_mismatches)} previous source hash mismatches")
    checks.update({"query_ids": len(query_ids), "unique_query_ids": len(set(query_ids)),
                   "records": len(records), "expected_records": 200,
                   "unique_query_mode_pairs": len(combos), "expected_pairs": 200,
                   "per_mode_counts": dict(Counter(r.get("mode") for r in records)),
                   "reviewer_query_counts": reviewer_counts, "reviewer_distinct_pr_counts": reviewer_prs,
                   "duplicate_pairs": duplicates, "missing_pairs": missing,
                   "unexpected_pairs": unexpected, "jsonl_errors_by_mode": errors_by_mode,
                   "output_issues": output_issues, "metadata_issues": metadata_issues,
                   "retrieval_issues": retrieval_issues, "heldout_artifact_errors": held_errors,
                   "source_summary_issues": summary_issues,
                   "original_run_audit_status": "passed" if original_audit_passed else "failed",
                   "previous_finalization_audit_status": prior_audit.get("status"),
                   "original_audit_counts": original_audit.get("counts", {}),
                   "prior_audit_counts": prior_audit.get("counts", {}),
                   "previous_finalization_source_hashes_compared": len(compared_hashes),
                   "previous_finalization_source_hash_mismatches": hash_mismatches})
    return {"status": "passed" if not errors else "failed", "errors": errors,
            "checks": checks}, records, selected_by_id, manifest


def validate_record_set(query_ids, records):
    counts = Counter((str(r.get("query_id")), r.get("mode")) for r in records)
    expected = {(str(q), mode) for q in query_ids for mode in MODES}
    duplicates = [{"query_id": q, "mode": m, "count": n}
                  for (q, m), n in counts.items() if n != 1]
    return counts, duplicates, sorted(expected - set(counts)), sorted(set(counts) - expected)


def summaries(records):
    result = []
    for mode in MODES:
        result.append(summarize([r for r in records if r.get("mode") == mode], mode=mode))
        for reviewer in REVIEWERS:
            result.append(summarize([r for r in records if r.get("mode") == mode and r.get("reviewer") == reviewer], reviewer, mode))
    return result


def retrieval_summaries(records):
    rows = []
    for reviewer in (*REVIEWERS, "all"):
        for mode in ("base_rag", "lora_rag"):
            group = [r for r in records if r.get("mode") == mode and (reviewer == "all" or r.get("reviewer") == reviewer)]
            counts = [len(r.get("retrieved") or []) for r in group]
            scores = [float(d["cos"]) for r in group for d in (r.get("retrieved") or [])]
            rows.append({"reviewer": reviewer, "mode": mode, "query_count": len(group),
                         "queries_with_evidence": sum(c > 0 for c in counts),
                         "coverage_rate": sum(c > 0 for c in counts) / len(group) if group else None,
                         "empty_retrieval_count": sum(c == 0 for c in counts),
                         "mean_evidence_count_per_query": statistics.mean(counts) if counts else None,
                         "median_evidence_count_per_query": statistics.median(counts) if counts else None,
                         "evidence_count_q1": percentile(counts, .25), "evidence_count_q3": percentile(counts, .75),
                         "max_evidence_count": max(counts, default=None), "evidence_items": len(scores),
                         "mean_cosine_similarity_per_item": statistics.mean(scores) if scores else None,
                         "median_cosine_similarity_per_item": statistics.median(scores) if scores else None,
                         "sd_cosine_similarity_per_item": statistics.stdev(scores) if len(scores) > 1 else None,
                         "min_cosine_similarity_per_item": min(scores, default=None),
                         "max_cosine_similarity_per_item": max(scores, default=None)})
    return rows


def text_agreement(records):
    by = {(str(r["query_id"]), r["mode"]): r for r in records}
    rows = []
    for i, mode_a in enumerate(MODES):
        for mode_b in MODES[i + 1:]:
            sims, jaccards = [], []
            for query_id in sorted({q for q, m in by if m == mode_a} & {q for q, m in by if m == mode_b}):
                a = by[(query_id, mode_a)].get("generated_comment", "")
                b = by[(query_id, mode_b)].get("generated_comment", "")
                sims.append(SequenceMatcher(None, a.lower(), b.lower()).ratio())
                ta, tb = set(normalized_tokens(a)), set(normalized_tokens(b))
                jaccards.append(len(ta & tb) / len(ta | tb) if ta | tb else None)
            jaccards = [x for x in jaccards if x is not None]
            rows.append({"mode_a": mode_a, "mode_b": mode_b, "paired_queries": len(sims),
                         "mean_sequence_similarity": statistics.mean(sims) if sims else None,
                         "mean_token_jaccard": statistics.mean(jaccards) if jaccards else None,
                         "interpretation": "Text agreement only; not correctness or quality."})
    return rows


def paired_comparisons(records, selected_by_id):
    by = {(str(r["query_id"]), r["mode"]): r for r in records}
    output = []
    for ia, a in enumerate(MODES):
        for b in MODES[ia + 1:]:
            for metric in METRICS:
                diffs_by_reviewer = defaultdict(list)
                maps = {}
                for reviewer in REVIEWERS:
                    av, bv = {}, {}
                    for qid, sel in selected_by_id.items():
                        if sel.get("reviewer") != reviewer or (qid, a) not in by or (qid, b) not in by:
                            continue
                        x, y = metric_value(by[qid, a], metric), metric_value(by[qid, b], metric)
                        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                            av[qid], bv[qid] = x, y
                            diffs_by_reviewer[reviewer].append(y - x)
                    maps[reviewer] = (av, bv)
                    if av:
                        d = [bv[q] - av[q] for q in av]
                        sd = statistics.stdev(d) if len(d) > 1 else 0
                        result = {"reviewer": reviewer, "mode_a": a, "mode_b": b, "metric": metric,
                                  "n_pairs": len(d), "mean_delta_b_minus_a": statistics.mean(d),
                                  "median_delta": statistics.median(d),
                                  "paired_standardized_effect_dz": statistics.mean(d) / sd if sd else None,
                                  "relative_change_pct": statistics.mean(d) / statistics.mean([av[q] for q in av]) * 100 if statistics.mean([av[q] for q in av]) else None,
                                  "bootstrap_replicates": REPS, "seed": SEED + MODES.index(a) * 31 + MODES.index(b) * 7 + METRICS.index(metric) + (0 if reviewer == REVIEWERS[0] else 1000)}
                        rng = random.Random(result["seed"])
                        boot = sorted(statistics.mean(d[rng.randrange(len(d))] for _ in d) for _ in range(REPS))
                        result["bootstrap_95_ci_low"] = boot[int(.025 * REPS)]
                        result["bootstrap_95_ci_high"] = boot[min(REPS - 1, int(.975 * REPS))]
                        output.append(result)
                if all(diffs_by_reviewer.get(rv) for rv in REVIEWERS):
                    pooled = [x for rv in REVIEWERS for x in diffs_by_reviewer[rv]]
                    means = [statistics.mean(diffs_by_reviewer[rv]) for rv in REVIEWERS]
                    mean = statistics.mean(means)
                    sd = statistics.stdev(pooled)
                    seed = SEED + MODES.index(a) * 31 + MODES.index(b) * 7 + METRICS.index(metric) + 2000
                    rng = random.Random(seed)
                    boot = sorted(statistics.mean(statistics.mean(vals[rng.randrange(len(vals))] for _ in vals)
                                                  for vals in (diffs_by_reviewer[rv] for rv in REVIEWERS))
                                  for _ in range(REPS))
                    all_a = [v for rv in REVIEWERS for v in maps[rv][0].values()]
                    output.append({"reviewer": "all_equal_reviewer_weight", "mode_a": a, "mode_b": b,
                                   "metric": metric, "n_pairs": len(pooled), "mean_delta_b_minus_a": mean,
                                   "median_delta": statistics.median(pooled),
                                   "paired_standardized_effect_dz": mean / sd if sd else None,
                                   "relative_change_pct": mean / statistics.mean(all_a) * 100 if statistics.mean(all_a) else None,
                                   "bootstrap_95_ci_low": boot[int(.025 * REPS)],
                                   "bootstrap_95_ci_high": boot[min(REPS - 1, int(.975 * REPS))],
                                   "bootstrap_replicates": REPS, "seed": seed})
    return output


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def input_hashes():
    paths = [SOURCE / "manifest.json", SOURCE / "selected_query_manifest.json",
             SOURCE / "validation_audit.json", SOURCE / "results_summary_by_reviewer_mode.csv",
             SOURCE / "retrieval_summary.csv", SOURCE / "retrieval_diagnostics.csv",
             SOURCE / "recovery_summary.json", SOURCE / "recovery_metadata_note.md",
             ROOT / "evaluations/heldout/eval_heldout_queries.jsonl",
             ROOT / "data/processed/combined_clean.jsonl"]
    paths += [SOURCE / mode / "generations.jsonl" for mode in MODES]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def figures(records, retrieval, paired):
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 120, "savefig.dpi": 300})
    groups = [[metric_value(r, "latency_s") for r in records if r.get("mode") == m] for m in MODES]
    fig, ax = plt.subplots(figsize=(8, 4.8)); bp = ax.boxplot(groups, patch_artist=True, showfliers=False)
    for patch, mode in zip(bp["boxes"], MODES): patch.set_facecolor(COLORS[mode]); patch.set_alpha(.8)
    ax.set_xticks(range(1, 5), MODES); ax.set_ylabel("Client latency (s)"); ax.set_title("Inference latency by system mode (n=50 each)"); ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(OUT / "latency_distributions.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for mode in MODES:
        rs = [r for r in records if r.get("mode") == mode]
        x = [metric_value(r, "prompt_processing_ms") / 1000 for r in rs]
        y = [metric_value(r, "generation_ms") / 1000 for r in rs]
        ax.scatter(x, y, s=24, alpha=.62, label=mode, color=COLORS[mode])
    ax.set_xlabel("Prompt processing (s)"); ax.set_ylabel("Generation (s)"); ax.set_title("Server-reported phase timings"); ax.legend(frameon=False); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(OUT / "prompt_vs_generation_time.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, metric, title in zip(axes, ("prompt_tokens", "generated_tokens", "output_words"), ("Prompt tokens", "Generated tokens", "Output words")):
        vals = [[metric_value(r, metric) for r in records if r.get("mode") == m] for m in MODES]
        bp = ax.boxplot(vals, patch_artist=True, showfliers=False)
        for patch, mode in zip(bp["boxes"], MODES): patch.set_facecolor(COLORS[mode]); patch.set_alpha(.8)
        ax.set_xticks(range(1,5), MODES, rotation=25, ha="right"); ax.set_title(title); ax.grid(axis="y", alpha=.2)
    fig.suptitle("Token and output-length distributions"); fig.tight_layout(); fig.savefig(OUT / "token_and_length_distributions.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    rag_modes = ("base_rag", "lora_rag")
    x = list(range(len(REVIEWERS))); width = .34
    for j, mode in enumerate(rag_modes):
        vals = [100 * next(r["coverage_rate"] for r in retrieval if r["reviewer"] == rv and r["mode"] == mode) for rv in REVIEWERS]
        axes[0].bar([v + (j-.5)*width for v in x], vals, width, label=mode, color=COLORS[mode])
        evidence = [next(r["mean_evidence_count_per_query"] for r in retrieval if r["reviewer"] == rv and r["mode"] == mode) for rv in REVIEWERS]
        axes[1].bar([v + (j-.5)*width for v in x], evidence, width, label=mode, color=COLORS[mode])
    axes[0].set_ylabel("Queries with ≥1 result (%)"); axes[0].set_ylim(0,105); axes[1].set_ylabel("Mean evidence items / query")
    for ax in axes: ax.set_xticks(x, REVIEWERS); ax.grid(axis="y", alpha=.2); ax.legend(frameon=False)
    fig.suptitle("Retrieval coverage and evidence count"); fig.tight_layout(); fig.savefig(OUT / "retrieval_coverage_evidence.png"); plt.close(fig)

    rag_records = [r for r in records if r.get("mode") in ("base_rag", "lora_rag")]
    evidence = [len(r.get("retrieved") or []) for r in rag_records]
    similarities = [d["cos"] for r in rag_records for d in (r.get("retrieved") or [])]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4))
    axes[0].hist(evidence, bins=[-.5,.5,1.5,2.5,3.5], color="#72B7B2", edgecolor="white"); axes[0].set_xticks([0,1,2,3]); axes[0].set_xlabel("Evidence items per RAG query"); axes[0].set_ylabel("Query-mode records")
    axes[1].hist(similarities, bins=12, color="#B279A2", edgecolor="white"); axes[1].set_xlabel("Cosine retrieval similarity"); axes[1].set_ylabel("Retrieved evidence items")
    fig.suptitle("Evidence-count and retrieval-proximity distributions"); fig.tight_layout(); fig.savefig(OUT / "retrieval_distributions.png"); plt.close(fig)

    pairs = [r for r in paired if r["metric"] == "latency_s" and r["reviewer"] == "all_equal_reviewer_weight"]
    labels = [f"{r['mode_b']} − {r['mode_a']}" for r in pairs]; means = [r["mean_delta_b_minus_a"] for r in pairs]
    low = [m-r["bootstrap_95_ci_low"] for m,r in zip(means,pairs)]; high = [r["bootstrap_95_ci_high"]-m for m,r in zip(means,pairs)]
    fig, ax = plt.subplots(figsize=(8, 4.7)); y = list(range(len(pairs)))
    ax.errorbar(means, y, xerr=[low,high], fmt="o", capsize=3, color="#4C78A8"); ax.axvline(0, color="black", lw=.8)
    ax.set_yticks(y, labels); ax.invert_yaxis(); ax.set_xlabel("Paired latency difference (s), B − A"); ax.set_title("Paired mode latency differences (stratified query bootstrap)"); ax.grid(axis="x", alpha=.2)
    fig.tight_layout(); fig.savefig(OUT / "paired_latency_differences.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, metric, title in zip(axes, ("prompt_tokens", "output_words"), ("Prompt tokens", "Output words")):
        ps = [r for r in paired if r["metric"] == metric and r["reviewer"] == "all_equal_reviewer_weight"]
        labels = [f"{r['mode_b']} − {r['mode_a']}" for r in ps]; means = [r["mean_delta_b_minus_a"] for r in ps]
        lo = [m-r["bootstrap_95_ci_low"] for m,r in zip(means,ps)]; hi = [r["bootstrap_95_ci_high"]-m for m,r in zip(means,ps)]
        y = list(range(len(ps))); ax.errorbar(means,y,xerr=[lo,hi],fmt="o",capsize=2); ax.axvline(0,color="black",lw=.8); ax.set_yticks(y,labels,fontsize=7); ax.invert_yaxis(); ax.set_title(title); ax.set_xlabel("Paired B − A"); ax.grid(axis="x",alpha=.2)
    fig.suptitle("Paired token and output-length differences"); fig.tight_layout(); fig.savefig(OUT / "paired_token_length_differences.png"); plt.close(fig)

    heatmetrics = ("latency_s", "prompt_tokens", "generated_tokens", "output_words")
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.8))
    for ax, metric in zip(axes, heatmetrics):
        matrix = [[statistics.mean(metric_value(r, metric) for r in records if r.get("reviewer")==rv and r.get("mode")==m) for m in MODES] for rv in REVIEWERS]
        im=ax.imshow(matrix,aspect="auto",cmap="YlGnBu"); ax.set_xticks(range(4),MODES,rotation=35,ha="right"); ax.set_yticks(range(2),REVIEWERS); ax.set_title(metric.replace("_"," "))
        for i,row in enumerate(matrix):
            for j,val in enumerate(row): ax.text(j,i,f"{val:.1f}",ha="center",va="center",fontsize=7)
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.75,label="Mean"); fig.suptitle("Reviewer-by-mode descriptive measurements"); fig.savefig(OUT / "reviewer_mode_heatmaps.png",bbox_inches="tight"); plt.close(fig)

    fmt_rows = []
    for mode in MODES:
        rs=[r for r in records if r.get("mode")==mode]; units=[extract_units(r.get("generated_comment","")) for r in rs]
        duplicate_reviews = 0
        near_pairs = 0
        for review_units in units:
            canon = [re.sub(r"\W+", " ", x.lower()).strip() for x in review_units]
            duplicate_reviews += len(canon) != len(set(canon))
            for a, b in itertools.combinations(review_units, 2):
                if (SequenceMatcher(None, a.lower(), b.lower()).ratio() >= .90 and
                        re.sub(r"\W+", " ", a.lower()).strip() != re.sub(r"\W+", " ", b.lower()).strip()):
                    near_pairs += 1
        fmt_rows.append({"mode":mode,"n_reviews":len(rs),"markdown_list_rate":sum(bool(u) for u in units)/len(rs),
                         "mean_list_items_per_review":statistics.mean(len(u) for u in units),
                         "reviews_with_exact_duplicate_list_items":duplicate_reviews,
                         "exact_duplicate_review_rate":duplicate_reviews/len(rs),
                         "near_duplicate_list_item_pairs_ge_0_90":near_pairs,
                         "reviews_with_location_pattern_rate":statistics.mean(bool(re.search(r"(?:\b[\w./-]+\.(?:py|go|cc|cpp|h|hpp|rs|java|ts|js)\b|\bline\s+\d+|:\d+(?::\d+)?\b)",r.get("generated_comment",""),re.I)) for r in rs),
                         "note":"Natural-language output; no formal output schema. List/location metrics are text proxies."})
    write_csv(OUT / "output_structure_proxies.csv",fmt_rows)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x=list(range(4)); width=.24
    for j,(field,label,color) in enumerate((("markdown_list_rate","Markdown list output rate","#4C78A8"),
                                             ("reviews_with_location_pattern_rate","Location-pattern rate","#72B7B2"),
                                             ("exact_duplicate_review_rate","Within-review exact duplicate rate","#E45756"))):
        vals=[row[field] for row in fmt_rows]
        ax.bar([v+(j-1)*width for v in x],vals,width,label=label,color=color)
    ax.set_xticks(x,MODES,rotation=20,ha="right"); ax.set_ylim(0,1); ax.set_ylabel("Fraction of 50 reviews"); ax.set_title("Output-format and duplication proxies (not quality)"); ax.legend(frameon=False); ax.grid(axis="y",alpha=.2)
    fig.tight_layout(); fig.savefig(OUT / "output_structure_and_duplicates.png"); plt.close(fig)


def run():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    report, records, selected, manifest = validation()
    if report["status"] != "passed":
        raise RuntimeError(f"Source validation failed; see report details: {report['errors']}")
    OUT.mkdir(parents=True)
    summary = summaries(records)
    retrieval = retrieval_summaries(records)
    paired = paired_comparisons(records, selected)
    agreement = text_agreement(records)
    write_csv(OUT / "summary_by_mode_and_reviewer.csv", summary)
    write_csv(OUT / "retrieval_summary.csv", retrieval)
    write_csv(OUT / "paired_comparisons.csv", paired)
    write_csv(OUT / "text_agreement_proxies.csv", agreement)
    report["input_sha256"] = input_hashes()
    report["source_run"] = SOURCE.name
    report["quality_metrics_computed"] = False
    report["automated_judge_used"] = False
    report["human_ratings_or_annotation_inputs_used"] = False
    report["original_data_modified"] = False
    (OUT / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    figures(records, retrieval, paired)
    manifest_out = {"tag": OUT.name, "created_utc": datetime.now(timezone.utc).isoformat(),
                    "source_run": SOURCE.relative_to(ROOT).as_posix(), "source_sha256": report["input_sha256"],
                    "query_count": len(selected), "reviewers": list(REVIEWERS), "modes": list(MODES),
                    "records": len(records), "bootstrap_seed": SEED, "bootstrap_replicates": REPS,
                    "analysis_script": "scripts/evaluation/automated_quantitative.py",
                    "python": sys.version, "matplotlib": matplotlib.__version__,
                    "interpretation": "System-level descriptive metrics; prompts differ by mode; no quality labels used."}
    (OUT / "run_manifest.json").write_text(json.dumps(manifest_out, indent=2), encoding="utf-8")
    write_report(report, summary, retrieval, paired)
    return report


def write_report(report, summary, retrieval, paired):
    overall = {r["mode"]: r for r in summary if r["reviewer"] == "all"}
    text = ["# Fully automated quantitative evaluation", "",
            f"Source run: `{SOURCE.relative_to(ROOT).as_posix()}` (50 queries, 25 per reviewer; 200 outputs).",
            "", "## Data validation", "",
            f"Status: **{report['status']}**. Records: {report['checks']['records']}/200; unique query/mode pairs: {report['checks']['unique_query_mode_pairs']}/200; validation errors: {len(report['errors'])}.",
            "", "Original source files were read-only. No inference, external API, human rating, annotation, or judge score was used.",
            "", "## Inference and output measurements", "",
            "| Mode | n | Nonempty | Mean latency s (SD) | Median [Q1, Q3] s | Prompt tokens mean | Generated tokens mean | Output words mean | Prompt ms | Generation ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for mode in MODES:
        r=overall[mode]
        text.append(f"| {mode} | {r['n_records']} | {r['nonempty_outputs']}/{r['n_records']} | {r['mean_latency_s']:.2f} ({r['sd_latency_s']:.2f}) | {r['median_latency_s']:.2f} [{r['q1_latency_s']:.2f}, {r['q3_latency_s']:.2f}] | {r['mean_prompt_tokens']:.2f} | {r['mean_generated_tokens']:.2f} | {r['mean_output_words']:.2f} | {r['mean_prompt_processing_ms']:.1f} | {r['mean_generation_ms']:.1f} |")
    text += ["", "Summary CSV includes per-reviewer metrics and distribution statistics. Throughput is calculated from server token/time fields when present.",
             "", "## Retrieval", "", "| Reviewer | Mode | n | Coverage | Empty | Mean items/query | Similarity mean (per retrieved item) |", "|---|---|---:|---:|---:|---:|---:|"]
    for r in retrieval:
        text.append(f"| {r['reviewer']} | {r['mode']} | {r['query_count']} | {r['coverage_rate']:.1%} | {r['empty_retrieval_count']} | {r['mean_evidence_count_per_query']:.2f} | {r['mean_cosine_similarity_per_item']:.3f} |" if r['query_count'] else f"| {r['reviewer']} | {r['mode']} | 0 | n/a | n/a | n/a | n/a |")
    text += ["", "Coverage and cosine similarity describe retrieval operation and proximity, not evidence correctness or review quality.",
             "", "## Paired comparisons", "",
             f"All six mode pairs are compared on identical queries. Overall bootstrap resampling is stratified by reviewer and equally weights the two reviewer means. Seed {SEED}; {REPS} replicates; intervals are descriptive uncertainty summaries.",
             "", "Effect size is paired Cohen's dz. Relative change uses mode A's mean as denominator. Prompts vary across modes, so these are system-bundle comparisons, not causal estimates of LoRA or RAG.",
             "", "| Comparison (B − A) | Paired latency difference, s (95% CI) | Relative change | dz |",
             "|---|---:|---:|---:|"]
    latency_pairs = [r for r in paired if r["metric"] == "latency_s" and r["reviewer"] == "all_equal_reviewer_weight"]
    for r in latency_pairs:
        text.append(f"| {r['mode_b']} − {r['mode_a']} | {r['mean_delta_b_minus_a']:.2f} [{r['bootstrap_95_ci_low']:.2f}, {r['bootstrap_95_ci_high']:.2f}] | {r['relative_change_pct']:.1f}% | {r['paired_standardized_effect_dz']:.2f} |")
    text += ["", "Reviewer-specific comparisons and paired prompt-token, generated-token, output-length and server-time estimates are in `paired_comparisons.csv`.",
             "", "## Text-based output proxies", "",
             "Explicit Markdown list items are counted as finding-like units only when a list marker exists. Within-review exact/near duplicate rates are calculated only across those list items. Path/line patterns measure textual specificity format. Lexical overlap with the stored historical target comment is reported only as a text-overlap proxy; historical comments are partial and unverified. None of these is precision, recall, F1, bug-detection accuracy, or review quality. Natural language outputs have no formal schema, so schema compliance is not applicable.",
             "", "## Limitations", "",
             "- The local automated judge failed its discrimination audit (47/50 query sets assigned identical six-score vectors to different texts); judge scores are excluded entirely.",
             "- No independently verified exhaustive issue labels exist, so correctness, precision, recall, and F1 cannot be calculated honestly.",
             "- The prompts differ among modes; differences cannot isolate LoRA or RAG effects.",
             "- Only 25 held-out queries per reviewer are available; inference is exploratory and hardware/run specific.",
             "- Text similarity and overlap are lexical agreement proxies only; a historical reviewer comment is not an exhaustive or authoritative reference label.",
             "- LoRA adapter training provenance remains unresolved.",
             "", "## Reproduction", "", "From repository root:", "", "```powershell",
             "python scripts/evaluation/automated_quantitative.py", "```", "",
             "The script reads the frozen run and refuses to overwrite this versioned output directory.", ""]
    (OUT / "final_research_report.md").write_text("\n".join(text), encoding="utf-8")
    validation_md = ["# Data validation summary", "",
                     f"Status: **{report['status']}**", "",
                     f"Records: {report['checks']['records']}/{report['checks']['expected_records']}",
                     f"Unique query/mode pairs: {report['checks']['unique_query_mode_pairs']}/{report['checks']['expected_pairs']}",
                     f"Per-mode counts: {report['checks']['per_mode_counts']}",
                     f"Reviewer query counts: {report['checks']['reviewer_query_counts']}",
                     f"Distinct PR counts per reviewer: {report['checks']['reviewer_distinct_pr_counts']}",
                     f"JSONL errors: {sum(len(x) for x in report['checks']['jsonl_errors_by_mode'].values())}",
                     f"Duplicate/missing/unexpected pairs: {len(report['checks']['duplicate_pairs'])}/{len(report['checks']['missing_pairs'])}/{len(report['checks']['unexpected_pairs'])}",
                     f"Output/metadata/retrieval issues: {len(report['checks']['output_issues'])}/{len(report['checks']['metadata_issues'])}/{len(report['checks']['retrieval_issues'])}",
                     f"Prior finalization source hashes compared: {report['checks']['previous_finalization_source_hashes_compared']}; mismatches: {len(report['checks']['previous_finalization_source_hash_mismatches'])}.",
                     "", "Validation reads source files without modifying them. See `validation_report.json` for full checks and hashes.", ""]
    (OUT / "validation_report.md").write_text("\n".join(validation_md), encoding="utf-8")
    readme = f"""# Automated quantitative evaluation bundle

Generated from the frozen 200-output main evaluation using only local records. It contains no human-rating or annotation deliverables and uses no judge scores.

See `final_research_report.md`, `validation_report.json` / `.md`, and `run_manifest.json`. `summary_by_mode_and_reviewer.csv` reports records as denominators; latency is in seconds, server phase timing in milliseconds, token counts from llama.cpp metadata, and output words from Unicode word runs. Retrieval coverage denominator is RAG query-mode records; similarity denominator is retrieved evidence items. `paired_comparisons.csv` contains B-minus-A query-paired differences, relative changes and fixed-seed bootstrap intervals. Text-overlap values are historical-comment lexical proxies only.

Reproduce with `python scripts/evaluation/automated_quantitative.py` from repository root. The analysis uses Python {sys.version.split()[0]}, Matplotlib {matplotlib.__version__}, and Python standard-library modules. The versioned output path is immutable to the script: it refuses to overwrite existing files. Source hashes are recorded in the manifest.
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")
    checklist = """# Release checklist\n\n- [x] 200 source records and 200 unique query/mode pairs validated.\n- [x] Source file hashes recorded; original records left unchanged.\n- [x] Paired comparisons use identical queries and reviewer-stratified bootstrap intervals.\n- [x] Retrieval metrics labeled as operational proximity/coverage.\n- [x] Failed judge excluded; no correctness metrics claimed.\n- [x] Prompts differ by mode; no LoRA/RAG causal attribution.\n- [x] LoRA training provenance limitation disclosed.\n- [x] No human-rating sheets, annotation templates, or private mappings included in this bundle.\n"""
    (OUT / "RELEASE_CHECKLIST.md").write_text(checklist, encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(run(), indent=2))


if __name__ == "__main__":
    main()
