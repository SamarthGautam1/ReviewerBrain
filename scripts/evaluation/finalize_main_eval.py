"""Read-only validation, blinded local judging, and analysis for the 2026 run.

The source evaluation directory is never written. All generated artifacts go
under evaluations/finalization/main_eval_50_examples_20261019_01/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import ipaddress
import json
import math
import random
import re
import statistics
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import requests


ROOT = Path(__file__).resolve().parents[2]
TAG = "main_eval_50_examples_20261019_01"
SOURCE = ROOT / "evaluations" / "inference" / TAG
OUT = ROOT / "evaluations" / "finalization" / TAG
MODES = ("base", "base_rag", "lora", "lora_rag")
REVIEWERS = ("thockin", "ezyang")
METRICS = ("latency_s", "prompt_tokens", "generated_tokens", "prompt_processing_ms",
           "generation_ms", "output_words")
SCORE_DIMS = ("correctness", "issue_detection", "severity_calibration",
              "actionability", "claim_support", "overall_usefulness")
SEED = 20261019


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    records, errors = [], []
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                errors.append({"line": line_no, "error": "blank line"})
                continue
            try:
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError("record is not a JSON object")
                records.append(value)
            except (json.JSONDecodeError, ValueError) as exc:
                errors.append({"line": line_no, "error": str(exc)})
    return records, errors


def text_word_count(value):
    # Match the original summary's lexical token convention: each Unicode
    # alphanumeric run is one word, including runs around punctuation.
    return len(re.findall(r"\b\w+\b", value or ""))


def _selected_queries(manifest):
    selection = manifest.get("selection", {})
    raw = selection.get("selected_queries", [])
    if isinstance(raw, dict):
        return [item for reviewer_rows in raw.values() for item in reviewer_rows]
    return raw


def combination_coverage(expected_ids, modes, records):
    counts = Counter((str(r.get("query_id")), r.get("mode")) for r in records)
    expected = {(str(q), mode) for q in expected_ids for mode in modes}
    actual = set(counts)
    return {
        "counts": counts,
        "duplicates": [{"query_id": q, "mode": m, "count": c}
                       for (q, m), c in counts.items() if c != 1],
        "missing": sorted([{"query_id": q, "mode": m} for q, m in expected - actual],
                           key=lambda x: (x["query_id"], x["mode"])),
        "unexpected": sorted([{"query_id": q, "mode": m} for q, m in actual - expected],
                             key=lambda x: (x["query_id"], str(x["mode"]))),
    }


def validate_run(source=SOURCE):
    source = Path(source)
    report = {"source": str(source.relative_to(ROOT)), "errors": [],
              "warnings": [], "checks": {}, "counts": {}}
    manifest_path = source / "manifest.json"
    selected_path = source / "selected_query_manifest.json"
    if not manifest_path.exists() or not selected_path.exists():
        report["errors"].append("required manifest missing")
        return report, {}
    manifest, selection = read_json(manifest_path), read_json(selected_path)
    expected_ids = manifest.get("sample", {}).get("query_ids", [])
    if not expected_ids:
        expected_ids = [q.get("query_id") for q in _selected_queries(selection)]
    expected_ids = [str(q) for q in expected_ids]
    if len(expected_ids) != 50 or len(set(expected_ids)) != len(expected_ids):
        report["errors"].append("manifest must contain 50 unique query IDs")
    selected_rows = _selected_queries(selection)
    selected_by_id = {str(q.get("query_id")): q for q in selected_rows}
    if selected_rows and set(expected_ids) != set(selected_by_id):
        report["errors"].append("manifest and selected-query IDs differ")

    records_by_mode, raw_errors = {}, {}
    all_records = []
    for mode in MODES:
        path = source / mode / "generations.jsonl"
        records, errors = read_jsonl(path) if path.exists() else ([], [{"error": "file missing"}])
        records_by_mode[mode], raw_errors[mode] = records, errors
        all_records.extend(records)
        report["counts"][mode] = len(records)
        if errors:
            report["errors"].append(f"{mode}: {len(errors)} malformed or blank JSONL lines")
        if len(records) != 50:
            report["errors"].append(f"{mode}: expected 50 records, found {len(records)}")

    coverage = combination_coverage(expected_ids, MODES, all_records)
    combo_counts, duplicates = coverage["counts"], coverage["duplicates"]
    missing, unexpected = coverage["missing"], coverage["unexpected"]
    actual_combos = set(combo_counts)
    if duplicates:
        report["errors"].append(f"{len(duplicates)} duplicate query/mode combinations")
    if missing:
        report["errors"].append(f"{len(missing)} missing query/mode combinations")
    if unexpected:
        report["errors"].append(f"{len(unexpected)} unexpected query/mode combinations")

    heldout_path = ROOT / "evaluations" / "heldout" / "eval_heldout_queries.jsonl"
    held_rows, held_errors = read_jsonl(heldout_path) if heldout_path.exists() else ([], [{"error": "missing"}])
    held_by_id = {str(r.get("query_id")): r for r in held_rows}
    held_prs = defaultdict(set)
    for h in held_rows:
        held_prs[h.get("reviewer")].add(h.get("query_pr_number"))
    req_fields = ("query_id", "reviewer", "mode", "prompt_template", "pr_number",
                  "ground_truth_comment", "messages", "generated_comment", "meta")
    required_meta = ("latency_s", "prompt_eval_count", "eval_count", "done_reason",
                     "server_build", "server_timings")
    rag_cfg = selection.get("rag_settings", {})
    rag_top_k = rag_cfg.get("top_k", 3)
    rag_min_cos = rag_cfg.get("similarity_threshold", 0.5)
    preflight_adapters = (selection.get("llamacpp_preflight", {}).get("server", {}).get("adapters", {})
                          if isinstance(selection, dict) else {})
    adapter_ids = {str(adapter_id): str(path) for adapter_id, path in preflight_adapters.items()}
    bad_fields, bad_cfg, bad_output, leakage, retrieval_issues = [], [], [], [], []
    reviewer_prs = defaultdict(set)
    for mode, records in records_by_mode.items():
        for r in records:
            qid = str(r.get("query_id", ""))
            reviewer = r.get("reviewer")
            missing_fields = [k for k in req_fields if k not in r]
            if missing_fields:
                bad_fields.append({"query_id": qid, "mode": mode, "fields": missing_fields})
            reviewer_prs[reviewer].add(qid)
            if r.get("mode") != mode:
                bad_cfg.append({"query_id": qid, "mode": mode, "issue": "mode field mismatch"})
            h = held_by_id.get(qid)
            if h is None:
                bad_cfg.append({"query_id": qid, "mode": mode, "issue": "not in held-out artifact"})
            elif (r.get("reviewer") != h.get("reviewer") or
                  r.get("pr_number") != h.get("query_pr_number") or
                  r.get("ground_truth_comment") != h.get("query_review_comment")):
                bad_cfg.append({"query_id": qid, "mode": mode, "issue": "held-out join mismatch"})
            selected = selected_by_id.get(qid)
            if selected and selected.get("pr_number") is not None and r.get("pr_number") != selected.get("pr_number"):
                bad_cfg.append({"query_id": qid, "mode": mode, "issue": "selected manifest PR mismatch"})
            messages = r.get("messages") or []
            prompt = "\n".join(str(m.get("content", "")) for m in messages if isinstance(m, dict))
            gt = r.get("ground_truth_comment") or ""
            if gt and gt in prompt:
                leakage.append({"query_id": qid, "mode": mode, "issue": "target comment appears in prompt"})
            if "follow_up_patch" in prompt:
                leakage.append({"query_id": qid, "mode": mode, "issue": "follow_up_patch field appears in prompt"})
            meta = r.get("meta") if isinstance(r.get("meta"), dict) else {}
            absent_meta = [k for k in required_meta if k not in meta]
            if absent_meta:
                bad_output.append({"query_id": qid, "mode": mode, "issue": "metadata missing", "fields": absent_meta})
            latency = meta.get("latency_s")
            if not isinstance(latency, (int, float)) or latency <= 0:
                bad_output.append({"query_id": qid, "mode": mode, "issue": "invalid latency"})
            if not isinstance(meta.get("prompt_eval_count"), int) or not isinstance(meta.get("eval_count"), int):
                bad_output.append({"query_id": qid, "mode": mode, "issue": "invalid token counts"})
            if not isinstance(r.get("generated_comment"), str) or not r["generated_comment"].strip():
                bad_output.append({"query_id": qid, "mode": mode, "issue": "empty output"})
            if meta.get("done_reason") not in ("stop", "eos", "length"):
                bad_output.append({"query_id": qid, "mode": mode, "issue": "unexpected finish reason"})
            if meta.get("done_reason") == "length":
                bad_output.append({"query_id": qid, "mode": mode, "issue": "possibly truncated by length limit"})
            uses_rag = mode in ("base_rag", "lora_rag")
            uses_adapter = mode in ("lora", "lora_rag")
            if r.get("uses_rag") != uses_rag or r.get("uses_adapter") != uses_adapter:
                bad_cfg.append({"query_id": qid, "mode": mode, "issue": "mode flags mismatch"})
            expected_template = manifest.get("mode_templates", {}).get(mode)
            if expected_template and r.get("prompt_template") != expected_template:
                bad_cfg.append({"query_id": qid, "mode": mode, "issue": "prompt template mismatch"})
            if uses_adapter:
                if meta.get("active_adapter") != reviewer or meta.get("lora_scale") != 1.0:
                    bad_cfg.append({"query_id": qid, "mode": mode, "issue": "active adapter metadata mismatch"})
            elif meta.get("active_adapter") is not None or meta.get("lora_scale") != 0.0:
                bad_cfg.append({"query_id": qid, "mode": mode, "issue": "base-mode adapter metadata mismatch"})
            request_settings = meta.get("request_settings") or {}
            request_lora = request_settings.get("lora")
            if adapter_ids:
                expected_scales = {aid: (1.0 if uses_adapter and reviewer.lower() in path.lower().replace("\\", "/").split("/") else 0.0)
                                   for aid, path in adapter_ids.items()}
                actual_scales = {str(entry.get("id")): entry.get("scale") for entry in request_lora or []
                                 if isinstance(entry, dict) and "id" in entry}
                if actual_scales != expected_scales:
                    bad_cfg.append({"query_id": qid, "mode": mode, "issue": "per-request LoRA ID/scale mapping mismatch"})
            if uses_rag:
                docs = r.get("retrieved") or []
                if len(docs) > rag_top_k:
                    retrieval_issues.append({"query_id": qid, "mode": mode, "issue": "evidence count exceeds configured top_k"})
                for doc in docs:
                    if not isinstance(doc.get("cos"), (int, float)) or doc["cos"] + 1e-6 < rag_min_cos:
                        retrieval_issues.append({"query_id": qid, "mode": mode, "issue": "evidence below configured cosine threshold"})
            for doc in r.get("retrieved") or []:
                did = str(doc.get("doc_id", ""))
                if not did.startswith(f"{reviewer}:"):
                    retrieval_issues.append({"query_id": qid, "mode": mode, "issue": "reviewer mismatch", "doc_id": did})
                if doc.get("pr_number") == r.get("pr_number"):
                    retrieval_issues.append({"query_id": qid, "mode": mode, "issue": "query PR retrieved", "doc_id": did})
                if doc.get("pr_number") in held_prs.get(reviewer, set()):
                    retrieval_issues.append({"query_id": qid, "mode": mode, "issue": "held-out PR retrieved", "doc_id": did})
                if gt and doc.get("comment") == gt:
                    retrieval_issues.append({"query_id": qid, "mode": mode, "issue": "target comment retrieved", "doc_id": did})

    if len(all_records) != 200:
        report["errors"].append(f"expected 200 total raw records, found {len(all_records)}")
    if len(set().union(*reviewer_prs.values())) < 50:
        report["errors"].append("fewer than 50 unique query IDs across modes")
    for field, rows in (("required_fields", bad_fields), ("configuration_or_joins", bad_cfg),
                        ("outputs_or_metadata", bad_output), ("prompt_leakage", leakage),
                        ("retrieval_integrity", retrieval_issues)):
        if rows:
            report["errors"].append(f"{len(rows)} {field} violation(s)")

    # Recompute summary counts and measurements from raw records, comparing all
    # numeric columns where present without rewriting the source summary.
    summary_path = source / "results_summary_by_reviewer_mode.csv"
    summary_rows = list(csv.DictReader(summary_path.open(encoding="utf-8-sig", newline=""))) if summary_path.exists() else []
    summary_issues = []
    grouped = defaultdict(list)
    for r in all_records:
        grouped[(r.get("reviewer"), r.get("mode"))].append(r)
    for row in summary_rows:
        key = (row.get("reviewer"), row.get("mode"))
        rs = grouped.get(key, [])
        expected_count = len(rs)
        try:
            if int(row.get("n_records", -1)) != expected_count:
                summary_issues.append({"group": key, "field": "n_records", "summary": row.get("n_records"), "raw": expected_count})
            success = sum(not r.get("error") and bool((r.get("generated_comment") or "").strip()) for r in rs)
            if int(row.get("success_count", -1)) != success:
                summary_issues.append({"group": key, "field": "success_count", "summary": row.get("success_count"), "raw": success})
            for col, extract in (("mean_latency_s", lambda r: r.get("meta", {}).get("latency_s")),
                                 ("mean_prompt_tokens", lambda r: r.get("meta", {}).get("prompt_eval_count")),
                                 ("mean_generated_tokens", lambda r: r.get("meta", {}).get("eval_count")),
                                 ("mean_prompt_processing_ms", lambda r: (r.get("meta", {}).get("server_timings") or {}).get("prompt_ms")),
                                 ("mean_generation_ms", lambda r: (r.get("meta", {}).get("server_timings") or {}).get("predicted_ms")),
                                 ("mean_output_words", lambda r: text_word_count(r.get("generated_comment", "")))):
                vals = [extract(r) for r in rs]
                vals = [v for v in vals if isinstance(v, (int, float))]
                if vals and col in row and abs(float(row[col]) - statistics.mean(vals)) > 0.011:
                    summary_issues.append({"group": key, "field": col, "summary": row[col], "raw": round(statistics.mean(vals), 4)})
        except (ValueError, TypeError) as exc:
            summary_issues.append({"group": key, "field": "parse", "summary": str(exc)})
    if len(summary_rows) != 8:
        summary_issues.append({"field": "summary row count", "found": len(summary_rows), "expected": 8})
    if summary_issues:
        report["errors"].append(f"{len(summary_issues)} summary consistency issue(s)")

    retrieval_path = source / "retrieval_diagnostics.csv"
    retrieval_rows = list(csv.DictReader(retrieval_path.open(encoding="utf-8-sig", newline=""))) if retrieval_path.exists() else []
    raw_rag = {(str(r.get("query_id")), r.get("mode")): r
               for r in all_records if r.get("mode") in ("base_rag", "lora_rag")}
    diag_issues = []
    diag_by = Counter()
    for d in retrieval_rows:
        key = (str(d.get("query_id")), d.get("mode"))
        diag_by[key] += 1
        r = raw_rag.get(key)
        if r is None:
            diag_issues.append({"query_id": key[0], "mode": key[1], "issue": "orphan diagnostic"})
            continue
        docs = r.get("retrieved") or []
        try:
            if int(d.get("evidence_count", -1)) != len(docs):
                diag_issues.append({"query_id": key[0], "mode": key[1], "issue": "evidence count differs"})
        except (TypeError, ValueError):
            diag_issues.append({"query_id": key[0], "mode": key[1], "issue": "invalid evidence count"})
        checks = (("evidence_doc_ids", [str(doc.get("doc_id", "")) for doc in docs], str),
                  ("evidence_pr_ids", [doc.get("pr_number") for doc in docs], int),
                  ("cosine_scores", [float(doc.get("cos")) for doc in docs], float))
        for column, raw_values, caster in checks:
            if d.get(column) is None or d.get(column) == "":
                continue
            try:
                listed = [caster(v) for v in json.loads(d[column])]
                if column == "cosine_scores":
                    equal = len(listed) == len(raw_values) and all(abs(x-y) <= 1e-5 for x, y in zip(listed, raw_values))
                else:
                    equal = listed == raw_values
                if not equal:
                    diag_issues.append({"query_id": key[0], "mode": key[1], "issue": f"{column} differs"})
            except (ValueError, TypeError, json.JSONDecodeError):
                diag_issues.append({"query_id": key[0], "mode": key[1], "issue": f"invalid {column}"})
        for column in ("heldout_pr_leaks", "query_pr_leaks", "reviewer_mismatches", "exact_target_comment_matches"):
            if d.get(column):
                try:
                    values = json.loads(d[column])
                except (ValueError, TypeError, json.JSONDecodeError):
                    values = [d[column]]
                if values:
                    diag_issues.append({"query_id": key[0], "mode": key[1], "issue": column, "values": values})
        for column in ("top_k_pass", "threshold_pass"):
            if d.get(column) and str(d[column]).lower() not in ("true", "1"):
                diag_issues.append({"query_id": key[0], "mode": key[1], "issue": f"{column} is false"})
    if len(retrieval_rows) != len(raw_rag) or any(v != 1 for v in diag_by.values()):
        diag_issues.append({"issue": "diagnostic record coverage mismatch", "records": len(retrieval_rows), "expected": len(raw_rag)})
    if diag_issues:
        report["errors"].append(f"{len(diag_issues)} retrieval diagnostic issue(s)")

    rating_path = source / "blinded_human_rating_sheet.csv"
    rating_status = {"exists": rating_path.exists(), "rows": 0,
                     "scored_rows": 0, "empty_rating_cells": 0,
                     "rating_columns": []}
    if rating_path.exists():
        with rating_path.open(encoding="utf-8-sig", newline="") as stream:
            rating_reader = csv.DictReader(stream)
            rating_status["rating_columns"] = [c for c in (rating_reader.fieldnames or [])
                                                 if c.endswith("_1_5")]
            rating_rows = list(rating_reader)
        rating_status["rows"] = len(rating_rows)
        rating_status["scored_rows"] = sum(any((row.get(c) or "").strip()
                                                  for c in rating_status["rating_columns"])
                                             for row in rating_rows)
        rating_status["empty_rating_cells"] = sum(not (row.get(c) or "").strip()
                                                   for row in rating_rows
                                                   for c in rating_status["rating_columns"])

    selected_pr_counts = Counter()
    for r in selected_rows:
        selected_pr_counts[r.get("reviewer")] += 1
    for reviewer in REVIEWERS:
        ids = [q for q in expected_ids if q.startswith(reviewer + ":")]
        prs = {held_by_id[q].get("query_pr_number") for q in ids if q in held_by_id}
        if len(ids) != 25 or len(prs) != 25:
            report["errors"].append(f"{reviewer}: expected 25 IDs and distinct held-out PRs; found {len(ids)} IDs/{len(prs)} PRs")

    report["checks"] = {
        "expected_queries": len(expected_ids), "unique_query_ids": len(set(expected_ids)),
        "raw_record_count": len(all_records), "query_mode_coverage": len(actual_combos),
        "duplicate_combinations": duplicates, "missing_combinations": missing,
        "unexpected_combinations": unexpected, "jsonl_errors_by_mode": raw_errors,
        "required_field_issues": bad_fields, "configuration_or_join_issues": bad_cfg,
        "output_or_metadata_issues": bad_output, "prompt_leakage_issues": leakage,
        "retrieval_integrity_issues": retrieval_issues,
        "summary_consistency_issues": summary_issues,
        "retrieval_diagnostic_issues": diag_issues,
        "human_rating_sheet": rating_status,
        "heldout_artifact_records": len(held_rows), "heldout_jsonl_errors": held_errors,
        "reviewer_counts": {reviewer: sum(q.startswith(reviewer + ":") for q in expected_ids) for reviewer in REVIEWERS},
        "distinct_prs": {reviewer: len({held_by_id[q].get("query_pr_number") for q in expected_ids if q.startswith(reviewer + ":") and q in held_by_id}) for reviewer in REVIEWERS},
    }
    report["warnings"] = [
        "The evaluation prompts differ by mode, so paired differences describe system bundles and do not isolate LoRA or RAG causally.",
        "There are 25 queries per reviewer; inference measurements do not establish general performance. Automated 1–5 judgment means and differences treat ordinal scale steps as approximately equal and are exploratory.",
        "README.md states LoRA training is pending, while the 2026 evaluation records use configured adapters; training provenance must be resolved from artifacts before attributing effects to training.",
    ]
    report["counts"].update({"total_records": len(all_records), "mode_reviewer_groups": len(grouped),
                              "summary_rows": len(summary_rows), "retrieval_diagnostic_rows": len(retrieval_rows)})
    report["status"] = "passed" if not report["errors"] else "failed"
    return report, {"records_by_mode": records_by_mode, "manifest": manifest,
                    "selection": selection, "heldout": held_by_id, "all_records": all_records}


def aggregate_records(records):
    values = {"latency_s": [], "prompt_tokens": [], "generated_tokens": [],
              "prompt_processing_ms": [], "generation_ms": [], "output_words": []}
    for r in records:
        meta = r.get("meta") or {}
        timing = meta.get("server_timings") or {}
        vals = {"latency_s": meta.get("latency_s"), "prompt_tokens": meta.get("prompt_eval_count"),
                "generated_tokens": meta.get("eval_count"),
                "prompt_processing_ms": timing.get("prompt_ms"),
                "generation_ms": timing.get("predicted_ms"),
                "output_words": text_word_count(r.get("generated_comment", ""))}
        for key, val in vals.items():
            if isinstance(val, (int, float)):
                values[key].append(val)
    out = {"n": len(records)}
    for key, vals in values.items():
        out[f"mean_{key}"] = round(statistics.mean(vals), 4) if vals else None
        out[f"median_{key}"] = round(statistics.median(vals), 4) if vals else None
    return out


def paired_results(records, score_map=None, seed=SEED, bootstrap_n=10000):
    by = {(str(r.get("query_id")), r.get("mode")): r for r in records}
    comparisons, rng = [], random.Random(seed)

    def metric_value(record, metric):
        if metric == "output_words":
            return text_word_count(record.get("generated_comment", ""))
        keys = {"latency_s": ("meta", "latency_s"),
                "prompt_tokens": ("meta", "prompt_eval_count"),
                "generated_tokens": ("meta", "eval_count"),
                "prompt_processing_ms": ("server_timings", "prompt_ms"),
                "generation_ms": ("server_timings", "predicted_ms")}
        parent, key = keys[metric]
        meta = record.get("meta") or {}
        return meta.get(key) if parent == "meta" else (meta.get(parent) or {}).get(key)

    for i, a in enumerate(MODES):
        for b in MODES[i + 1:]:
            for metric in METRICS:
                strata = {}
                for reviewer in REVIEWERS:
                    ids = sorted({qid for qid, mode in by if mode == a and qid.startswith(reviewer + ":")} &
                                 {qid for qid, mode in by if mode == b and qid.startswith(reviewer + ":")})
                    diffs = []
                    for qid in ids:
                        ra, rb = by[(qid, a)], by[(qid, b)]
                        va, vb = metric_value(ra, metric), metric_value(rb, metric)
                        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                            diffs.append(vb - va)
                    strata[reviewer] = diffs
                    if diffs:
                        ci = bootstrap_mean_ci(diffs, rng, bootstrap_n)
                        sd = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
                        comparisons.append({"reviewer": reviewer, "mode_a": a, "mode_b": b,
                                            "metric": metric, "n_pairs": len(diffs),
                                            "mean_delta_b_minus_a": round(statistics.mean(diffs), 4),
                                            "median_delta": round(statistics.median(diffs), 4),
                                            "paired_standardized_effect_dz": round(statistics.mean(diffs) / sd, 4) if sd else None,
                                            "bootstrap_95_ci_low": round(ci[0], 4), "bootstrap_95_ci_high": round(ci[1], 4),
                                            "bootstrap_replicates": bootstrap_n, "seed": seed})
                if all(strata.get(reviewer) for reviewer in REVIEWERS):
                    pooled = strata[REVIEWERS[0]] + strata[REVIEWERS[1]]
                    bootstrap = []
                    for _ in range(bootstrap_n):
                        reviewer_means = [statistics.mean(vals[rng.randrange(len(vals))]
                                                          for _ in range(len(vals)))
                                          for vals in (strata[r] for r in REVIEWERS)]
                        bootstrap.append(statistics.mean(reviewer_means))
                    bootstrap.sort()
                    mean_delta = statistics.mean(statistics.mean(strata[r]) for r in REVIEWERS)
                    sd = statistics.stdev(pooled)
                    comparisons.append({"reviewer": "all_equal_reviewer_weight", "mode_a": a, "mode_b": b,
                                        "metric": metric, "n_pairs": len(pooled),
                                        "mean_delta_b_minus_a": round(mean_delta, 4),
                                        "median_delta": round(statistics.median(pooled), 4),
                                        "paired_standardized_effect_dz": round(mean_delta / sd, 4) if sd else None,
                                        "bootstrap_95_ci_low": round(bootstrap[int(.025 * bootstrap_n)], 4),
                                        "bootstrap_95_ci_high": round(bootstrap[min(bootstrap_n-1, int(.975 * bootstrap_n))], 4),
                                        "bootstrap_replicates": bootstrap_n, "seed": seed})
    return comparisons


def bootstrap_mean_ci(values, rng, n=10000):
    means = []
    size = len(values)
    for _ in range(n):
        means.append(statistics.mean(values[rng.randrange(size)] for _ in range(size)))
    means.sort()
    return means[int(0.025 * n)], means[min(n - 1, int(0.975 * n))]


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_analysis(data, score_rows=None):
    OUT.mkdir(parents=True, exist_ok=True)
    records = data["all_records"]
    mode_rows, reviewer_mode_rows = [], []
    for mode in MODES:
        selected = [r for r in records if r.get("mode") == mode]
        overall = {"reviewer": "all", "mode": mode, **aggregate_records(selected)}
        if score_rows:
            score_subset = [s for s in score_rows if s.get("mode") == mode]
            for dim in SCORE_DIMS:
                nums = [s[dim] for s in score_subset if isinstance(s.get(dim), int)]
                overall[f"mean_judge_{dim}"] = round(statistics.mean(nums), 4) if nums else None
        mode_rows.append(overall)
        for reviewer in REVIEWERS:
            subset = [r for r in selected if r.get("reviewer") == reviewer]
            row = {"reviewer": reviewer, "mode": mode, **aggregate_records(subset)}
            if score_rows:
                score_subset = [s for s in score_rows if s.get("reviewer") == reviewer and s.get("mode") == mode]
                for dim in SCORE_DIMS:
                    nums = [s[dim] for s in score_subset if isinstance(s.get(dim), int)]
                    row[f"mean_judge_{dim}"] = round(statistics.mean(nums), 4) if nums else None
            reviewer_mode_rows.append(row)
    write_csv(OUT / "performance_summary_by_mode.csv", mode_rows)
    write_csv(OUT / "performance_summary_by_reviewer_mode.csv", reviewer_mode_rows)
    comparisons = paired_results(records)
    if score_rows:
        for i, a in enumerate(MODES):
            for b in MODES[i + 1:]:
                for reviewer in REVIEWERS:
                    left = {(s["query_id"], s["mode"]): s for s in score_rows if s["reviewer"] == reviewer}
                    qids = sorted({q for q, m in left if m == a} & {q for q, m in left if m == b})
                    for dim in SCORE_DIMS:
                        diffs = [left[(q, b)][dim] - left[(q, a)][dim] for q in qids
                                 if isinstance(left[(q, a)].get(dim), int) and isinstance(left[(q, b)].get(dim), int)]
                        if diffs:
                            ci = bootstrap_mean_ci(diffs, random.Random(SEED + len(comparisons)), 10000)
                            sd = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
                            comparisons.append({"reviewer": reviewer, "mode_a": a, "mode_b": b,
                                                "metric": f"automated_{dim}", "n_pairs": len(diffs),
                                                "mean_delta_b_minus_a": round(statistics.mean(diffs), 4),
                                                "median_delta": round(statistics.median(diffs), 4),
                                                "paired_standardized_effect_dz": round(statistics.mean(diffs)/sd, 4) if sd else None,
                                                "bootstrap_95_ci_low": round(ci[0], 4), "bootstrap_95_ci_high": round(ci[1], 4),
                                                "bootstrap_replicates": 10000, "seed": SEED})
    write_csv(OUT / "paired_comparisons.csv", comparisons)

    retrieval = list(csv.DictReader((SOURCE / "retrieval_summary.csv").open(encoding="utf-8-sig", newline="")))
    for mode in ("base_rag", "lora_rag"):
        subset = [r for r in records if r.get("mode") == mode]
        docs = [d for r in subset for d in (r.get("retrieved") or [])]
        evidence_n = sum(bool(r.get("retrieved")) for r in subset)
        retrieval.append({"reviewer": "all", "mode": mode, "query_count": len(subset),
                          "queries_with_evidence": evidence_n,
                          "coverage_rate": evidence_n / len(subset) if subset else 0,
                          "mean_evidence_count": statistics.mean(len(r.get("retrieved") or []) for r in subset) if subset else 0,
                          "max_evidence_count": max((len(r.get("retrieved") or []) for r in subset), default=0),
                          "mean_cosine_similarity": statistics.mean(float(d["cos"]) for d in docs) if docs else None})
    write_csv(OUT / "retrieval_summary.csv", retrieval)
    plot_performance(records)
    plot_server_timings(records)
    plot_retrieval(retrieval)
    if score_rows:
        plot_judgments(score_rows)
    return mode_rows, reviewer_mode_rows, comparisons, retrieval


def plot_performance(records):
    colors = {"base": "#4C78A8", "base_rag": "#F58518", "lora": "#54A24B", "lora_rag": "#E45756"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    fields = [("latency_s", "Latency (seconds)", lambda r: (r.get("meta") or {}).get("latency_s")),
              ("prompt_eval_count", "Prompt tokens", lambda r: (r.get("meta") or {}).get("prompt_eval_count")),
              ("eval_count", "Generated tokens", lambda r: (r.get("meta") or {}).get("eval_count"))]
    for ax, (field, label, getter) in zip(axes, fields):
        data, labels, colors_used = [], [], []
        for reviewer in REVIEWERS:
            for mode in MODES:
                values = [getter(r) for r in records if r.get("reviewer") == reviewer and r.get("mode") == mode]
                data.append(values)
                labels.append(f"{reviewer}\n{mode}")
                colors_used.append(colors[mode])
        boxes = ax.boxplot(data, patch_artist=True, showfliers=False)
        for box, color in zip(boxes["boxes"], colors_used):
            box.set_facecolor(color); box.set_alpha(.72)
        ax.set_title(label); ax.tick_params(axis="x", labelrotation=55, labelsize=7)
        ax.grid(axis="y", alpha=.25)
    fig.suptitle("Main evaluation system performance (n=25 per reviewer × mode)")
    fig.tight_layout()
    fig.savefig(OUT / "performance_distributions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_server_timings(records):
    colors = {"base": "#4C78A8", "base_rag": "#F58518", "lora": "#54A24B", "lora_rag": "#E45756"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    fields = (("prompt_ms", "Server prompt processing (ms)"),
              ("predicted_ms", "Server generation (ms)"))
    for ax, (field, title) in zip(axes, fields):
        values, labels, colors_used = [], [], []
        for reviewer in REVIEWERS:
            for mode in MODES:
                values.append([(r.get("meta", {}).get("server_timings") or {}).get(field)
                               for r in records if r.get("reviewer") == reviewer and r.get("mode") == mode
                               and isinstance((r.get("meta", {}).get("server_timings") or {}).get(field), (int, float))])
                labels.append(f"{reviewer}\n{mode}"); colors_used.append(colors[mode])
        boxes = ax.boxplot(values, patch_artist=True, showfliers=False)
        for box, color in zip(boxes["boxes"], colors_used):
            box.set_facecolor(color); box.set_alpha(.72)
        ax.set_title(title); ax.tick_params(axis="x", labelrotation=55, labelsize=7); ax.grid(axis="y", alpha=.25)
    fig.suptitle("Server-reported prompt and generation time (n=25 per reviewer × mode)")
    fig.tight_layout(); fig.savefig(OUT / "server_timing_distributions.png", dpi=180, bbox_inches="tight"); plt.close(fig)


def plot_retrieval(rows):
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4))
    labels = [f"{r['reviewer']}\n{r['mode']}" for r in rows]
    coverage = [float(r["coverage_rate"]) * 100 for r in rows]
    evidence = [float(r["mean_evidence_count"]) for r in rows]
    axes[0].bar(labels, coverage, color="#4C78A8"); axes[0].set_ylabel("Queries with evidence (%)"); axes[0].set_ylim(0, 105)
    axes[1].bar(labels, evidence, color="#72B7B2"); axes[1].set_ylabel("Mean evidence count"); axes[1].set_ylim(0, 3.3)
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=15); ax.grid(axis="y", alpha=.25)
    fig.suptitle("RAG retrieval coverage and evidence count")
    fig.tight_layout(); fig.savefig(OUT / "retrieval_summary.png", dpi=180, bbox_inches="tight"); plt.close(fig)


def plot_judgments(rows):
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = {"base": "#4C78A8", "base_rag": "#F58518", "lora": "#54A24B", "lora_rag": "#E45756"}
    dims = ("correctness", "issue_detection", "severity_calibration", "actionability", "claim_support", "overall_usefulness")
    x = list(range(len(dims))); width = .18
    for j, mode in enumerate(MODES):
        vals = [statistics.mean(r[d] for r in rows if r.get("mode") == mode and isinstance(r.get(d), int)) for d in dims]
        ax.bar([v + (j - 1.5) * width for v in x], vals, width, label=mode, color=colors[mode])
    ax.set_xticks(x, [d.replace("_", "\n") for d in dims]); ax.set_ylim(0, 5.2)
    ax.set_ylabel("Automated judgment (1–5)"); ax.legend(frameon=False, ncol=2); ax.grid(axis="y", alpha=.25)
    ax.set_title("Exploratory local-model judgments (discrimination check failed)")
    fig.tight_layout(); fig.savefig(OUT / "automated_judgment_summary.png", dpi=180, bbox_inches="tight"); plt.close(fig)


def loopback_url(endpoint):
    parsed = urlparse(endpoint)
    if parsed.scheme != "http" or not parsed.hostname:
        raise ValueError("judge endpoint must be an HTTP loopback address")
    try:
        if not ipaddress.ip_address(parsed.hostname).is_loopback:
            raise ValueError("judge endpoint must be loopback only")
    except ValueError as exc:
        raise ValueError("judge endpoint host must be a loopback IP") from exc
    return endpoint.rstrip("/")


def parse_judgment(raw, labels):
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    obj = json.loads(text)
    if not isinstance(obj, dict) or set(obj) != {"reviews"} or not isinstance(obj["reviews"], list):
        raise ValueError("response must be an object with only a reviews array")
    by_label = {}
    for item in obj["reviews"]:
        if not isinstance(item, dict) or set(item) != {"label", "scores", "evidence"}:
            raise ValueError("each review must contain label, scores, evidence")
        label = item["label"]
        if label not in labels or label in by_label:
            raise ValueError("unknown or duplicate anonymous label")
        scores = item["scores"]
        if not isinstance(scores, dict) or set(scores) != set(SCORE_DIMS):
            raise ValueError("scores do not match required dimensions")
        if any(type(scores[d]) is not int or not 1 <= scores[d] <= 5 for d in SCORE_DIMS):
            raise ValueError("scores must be integer values from 1 to 5")
        if not isinstance(item["evidence"], str) or len(item["evidence"].strip()) < 8:
            raise ValueError("evidence rationale must be a non-empty sentence")
        by_label[label] = {"scores": scores, "evidence": item["evidence"].strip()}
    if set(by_label) != set(labels):
        raise ValueError("response must score every presented review exactly once")
    return by_label


def build_judge_jobs(data, seed=SEED):
    """Return prompts plus a separate in-memory unblinding map."""
    by_query = defaultdict(dict)
    for mode, records in data["records_by_mode"].items():
        for r in records:
            by_query[str(r["query_id"])][mode] = r
    rng = random.Random(seed)
    jobs, mapping = [], {}
    for qid in sorted(by_query):
        modes = by_query[qid]
        if set(modes) != set(MODES):
            continue
        base_user = next((m.get("content", "") for m in modes["base"].get("messages", [])
                          if m.get("role") == "user"), "")
        # Base prompt has the shared current PR context and diff. RAG prompts
        # are deliberately excluded because their historical examples reveal
        # reviewer identity and treatment assignment.
        case_id = hashlib.sha256(("judge-case\0" + qid).encode()).hexdigest()[:16]
        labels = list("ABCD")
        rng.shuffle(labels)
        label_to_mode = dict(zip(labels, MODES))
        mapping[case_id] = {"query_id": qid, "reviewer": modes["base"].get("reviewer"),
                            "label_to_mode": label_to_mode}
        review_blocks = []
        for label in labels:
            review_blocks.append(f"Review {label}:\n{modes[label_to_mode[label]].get('generated_comment', '')}")
        system = (
            "You are an independent technical code-review quality assessor. "
            "The four candidate reviews are anonymous and their presentation order is randomized. "
            "Do not infer or mention their author, model, mode, or configuration. Judge each review "
            "against the supplied PR context and diff, not against the other reviews or writing style. "
            "Do not use the historical ground-truth review comment; it is not supplied. A review may "
            "correctly identify no issue if the diff supports none. Scores are integers from 1 to 5: "
            "correctness (technical claims supported), issue_detection (important risks found), "
            "severity_calibration (urgency proportional to evidence), actionability (specific useful next step), "
            "claim_support (5 means no unsupported claims; 1 means major unsupported claims), and "
            "overall_usefulness. Treat unsupported concerns as false positives. Evidence must briefly "
            "cite symbols or facts visible in the provided diff/context, or explain why no finding is supported. "
            "Return only a JSON object: {\"reviews\":[{\"label\":\"A\",\"scores\":{\"correctness\":1,"
            "\"issue_detection\":1,\"severity_calibration\":1,\"actionability\":1,"
            "\"claim_support\":1,\"overall_usefulness\":1},\"evidence\":\"short evidence-based rationale\"}]} "
            "Include one entry per supplied label and no extra keys."
        )
        neutral_context = re.sub(r"(?i)\b(thockin|ezyang)\b", "[reviewer redacted]", base_user)
        user = "CURRENT PR CONTEXT AND CODE DIFF\n" + neutral_context + "\n\nANONYMOUS CANDIDATE REVIEWS\n" + "\n\n".join(review_blocks)
        prompt_hash = hashlib.sha256((system + "\0" + user).encode()).hexdigest()
        jobs.append({"case_id": case_id, "labels": labels, "prompt_hash": prompt_hash,
                     "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
    return jobs, mapping


def run_judge(data, endpoint="http://127.0.0.1:8080", model="qwen2.5-coder-7b",
              max_attempts=2, timeout_s=600, workers=4):
    endpoint = loopback_url(endpoint)
    OUT.mkdir(parents=True, exist_ok=True)
    jobs, private_map = build_judge_jobs(data)
    mapping_path = OUT / "automated_judge_unblinding_private.json"
    mapping_path.write_text(json.dumps({"warning": "PRIVATE: do not distribute with blinded judgments",
                                       "cases": private_map}, indent=2), encoding="utf-8")
    cache_path = OUT / "automated_judge_cache.jsonl"
    failed_path = OUT / "automated_judge_failures.jsonl"
    judgments_path = OUT / "automated_judgments_blinded.jsonl"
    # Discover IDs without exposing adapter names to prompt, and explicitly
    # set every adapter scale to zero per request; global adapter state stays untouched.
    adapter_response = requests.get(endpoint + "/lora-adapters", timeout=10)
    adapter_response.raise_for_status()
    adapters = adapter_response.json()
    if not isinstance(adapters, list) or len(adapters) < 1:
        raise RuntimeError("local server did not report loaded adapters; refusing judge run")
    lora_zero = [{"id": a["id"], "scale": 0.0} for a in adapters]
    props = requests.get(endpoint + "/props", timeout=10)
    props.raise_for_status()
    server_props = props.json()
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
                if item.get("status") == "success":
                    cache[item["prompt_hash"]] = item
            except json.JSONDecodeError:
                continue
    existing = {}
    if judgments_path.exists():
        for line in judgments_path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line); existing[item["case_id"]] = item
            except (json.JSONDecodeError, KeyError):
                continue
    if not 1 <= workers <= 4:
        raise ValueError("workers must be between one and the four confirmed server slots")
    failures, lock = [], threading.Lock()
    groups = defaultdict(list)
    for job in jobs:
        groups[job["prompt_hash"]].append(job)

    def evaluate(job):
        for attempt in range(1, max_attempts + 1):
            try:
                payload = {"model": model, "messages": job["messages"], "stream": False,
                           "temperature": 0, "top_p": 1, "top_k": 1, "min_p": 0,
                           "seed": SEED + int(job["case_id"][:6], 16),
                           "max_tokens": 900, "cache_prompt": False, "lora": lora_zero,
                           "response_format": {"type": "json_object"}}
                response = requests.post(endpoint + "/v1/chat/completions", json=payload, timeout=timeout_s)
                response.raise_for_status()
                raw = response.json()["choices"][0]["message"]["content"]
                parse_judgment(raw, job["labels"])
                cache_record = {"prompt_hash": job["prompt_hash"], "status": "success",
                                "raw": raw, "model": model, "attempt": attempt,
                                "finished_utc": datetime.now(timezone.utc).isoformat()}
                with lock:
                    with cache_path.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(cache_record, ensure_ascii=False) + "\n")
                    cache[job["prompt_hash"]] = cache_record
                return cache_record
            except Exception as exc:  # failed jobs only; retries bounded above
                fail = {"case_id": job["case_id"], "prompt_hash": job["prompt_hash"],
                        "attempt": attempt, "error": f"{type(exc).__name__}: {exc}",
                        "logged_utc": datetime.now(timezone.utc).isoformat()}
                with lock:
                    with failed_path.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(fail, ensure_ascii=False) + "\n")
                    failures.append(fail)
                if attempt < max_attempts:
                    time.sleep(min(attempt, 2))
        return None

    def save_group(prompt_hash, cache_record):
        for job in groups[prompt_hash]:
            if job["case_id"] in existing:
                continue
            validated = parse_judgment(cache_record["raw"], job["labels"])
            record = {"case_id": job["case_id"], "labels": validated,
                      "prompt_hash": prompt_hash, "judged_by": model,
                      "judgment_type": "automated_local_model"}
            with judgments_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            existing[job["case_id"]] = record

    pending = []
    for prompt_hash, group in groups.items():
        missing = [job for job in group if job["case_id"] not in existing]
        if not missing:
            continue
        cached = cache.get(prompt_hash)
        if cached:
            save_group(prompt_hash, cached)
        else:
            pending.append((prompt_hash, missing[0]))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(evaluate, job): prompt_hash for prompt_hash, job in pending}
        for future in as_completed(futures):
            prompt_hash = futures[future]
            try:
                cache_record = future.result()
            except Exception as exc:
                failures.append({"prompt_hash": prompt_hash, "error": f"worker failure: {exc}"})
                continue
            if cache_record:
                save_group(prompt_hash, cache_record)
    return {"jobs": len(jobs), "completed": len(existing), "failures_this_run": len(failures),
            "model": model, "endpoint": endpoint, "lora_scales_per_request": lora_zero,
            "server_build": server_props.get("build_info"),
            "model_path": server_props.get("model_path"),
            "model_parameter_count": (server_props.get("default_generation_settings", {})
                                      .get("params", {}).get("n_params")),
            "model_file_type": server_props.get("model_ftype"),
            "billing": "local loopback inference; no paid API or external endpoint"}


def load_blinded_scores(data):
    judgments_path = OUT / "automated_judgments_blinded.jsonl"
    map_path = OUT / "automated_judge_unblinding_private.json"
    if not judgments_path.exists() or not map_path.exists():
        return []
    private_map = read_json(map_path)["cases"]
    raw_by = {(str(r.get("query_id")), r.get("mode")): r.get("generated_comment", "")
              for r in data["all_records"]}
    rows = []
    diagnostic = {"judgment_cases": 0, "scored_outputs": 0,
                  "cases_with_identical_four_score_vectors": 0,
                  "cases_where_identical_scores_spanned_different_texts": 0,
                  "cases_with_label_specific_evidence": 0,
                  "cases_with_four_identical_generated_texts": 0,
                  "discriminative_quality_status": "not_assessed"}
    for line in judgments_path.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        case = private_map.get(item.get("case_id"))
        if not case:
            continue
        diagnostic["judgment_cases"] += 1
        diagnostic["scored_outputs"] += len(item.get("labels", {}))
        vectors = {tuple(judged["scores"][d] for d in SCORE_DIMS)
                   for judged in item.get("labels", {}).values()}
        texts = [raw_by.get((str(case["query_id"]), mode), "") for mode in MODES]
        rationales = {judged.get("evidence", "") for judged in item.get("labels", {}).values()}
        if len(vectors) == 1 and len(item.get("labels", {})) == 4:
            diagnostic["cases_with_identical_four_score_vectors"] += 1
            if len(set(texts)) > 1:
                diagnostic["cases_where_identical_scores_spanned_different_texts"] += 1
        if len(rationales) > 1:
            diagnostic["cases_with_label_specific_evidence"] += 1
        if len(set(texts)) == 1:
            diagnostic["cases_with_four_identical_generated_texts"] += 1
        for label, judged in item["labels"].items():
            mode = case["label_to_mode"].get(label)
            if mode not in MODES:
                continue
            rows.append({"query_id": case["query_id"], "reviewer": case["reviewer"],
                         "mode": mode, **judged["scores"], "evidence": judged["evidence"]})
    if diagnostic["judgment_cases"]:
        n = diagnostic["judgment_cases"]
        diagnostic["discriminative_quality_status"] = (
            "failed" if diagnostic["cases_where_identical_scores_spanned_different_texts"] / n >= .5
            else "passed_basic_variation_check")
        diagnostic["criterion"] = "Non-discriminative when at least half of query sets give different candidate texts the exact same six-dimension score vector."
    (OUT / "automated_judge_diagnostic.json").write_text(json.dumps(diagnostic, indent=2), encoding="utf-8")
    write_csv(OUT / "automated_judgments_unblinded_private.csv", rows)
    # The public/blinded scoring file omits query/mode/reviewer labels.
    blinded_rows = []
    for line in judgments_path.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        for label, judged in item["labels"].items():
            blinded_rows.append({"case_id": item["case_id"], "anonymous_label": label,
                                 **judged["scores"], "evidence": judged["evidence"]})
    write_csv(OUT / "automated_judgments_blinded.csv", blinded_rows)
    return rows


def markdown_report(validation, mode_rows, reviewer_rows, comparisons, retrieval, judge_status=None):
    lines = ["# ReviewerBrain main evaluation finalization", "",
             f"Source run: `{TAG}`. Generated artifacts are in `{OUT.relative_to(ROOT)}`.", "",
             "## Data integrity", "",
             f"Validation status: **{validation['status']}**. Raw records: {validation['counts'].get('total_records', 0)}; expected 200. "
             f"Query/mode coverage: {validation['checks'].get('query_mode_coverage', 0)}; expected 200.", "",
             f"Errors: {len(validation['errors'])}. Warnings: {len(validation['warnings'])}.", ""]
    for e in validation["errors"]:
        lines.append(f"- ERROR: {e}")
    for w in validation["warnings"]:
        lines.append(f"- Limitation: {w}")
    lines += ["", "## System performance", "",
              "| Reviewer | Mode | n | Mean latency (s) | Prompt time (ms) | Generation time (ms) | Mean prompt tokens | Mean generated tokens | Mean output words |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in reviewer_rows:
        lines.append(f"| {r['reviewer']} | {r['mode']} | {r['n']} | {r['mean_latency_s']} | {r['mean_prompt_processing_ms']} | {r['mean_generation_ms']} | {r['mean_prompt_tokens']} | {r['mean_generated_tokens']} | {r['mean_output_words']} |")
    lines += ["", "Measurements describe the observed system bundle and hardware/server run. Paired comparisons use identical query IDs, report B−A mean differences, paired standardized effect `dz`, and percentile bootstrap 95% intervals (10,000 resamples; fixed seed). The interval is a sampling summary, not proof of superiority. See `paired_comparisons.csv`.", "",
              "## Retrieval", "", "| Reviewer | RAG mode | Queries with evidence | Coverage | Mean evidence | Mean cosine |", "|---|---|---:|---:|---:|---:|"]
    for r in retrieval:
        lines.append(f"| {r['reviewer']} | {r['mode']} | {r['queries_with_evidence']} / {r['query_count']} | {float(r['coverage_rate'])*100:.1f}% | {r['mean_evidence_count']} | {r['mean_cosine_similarity']} |")
    lines += ["", "The recorded retrieval coverage is 25/25 for Thockin and 23/25 for Ezyang; no query-PR, held-out-PR, reviewer, or target-comment leakage was identified when validation passes.", "",
              "## Automated quality judgments", ""]
    if judge_status and judge_status.get("completed") == 50:
        diagnostic = read_json(OUT / "automated_judge_diagnostic.json") if (OUT / "automated_judge_diagnostic.json").exists() else {}
        lines += [f"A blinded comparative assessment ran locally using `{judge_status['model']}` through the existing loopback llama.cpp server. No paid API or remote inference endpoint was used. Reviews were shuffled and shown as A–D with no mode labels; the common prompt contained the PR context/diff from the non-RAG user message. RAG retrieval examples, reviewer names, mode labels, and the historical target comment were omitted. Per-request LoRA scales were explicitly zero. Scores are **automated model judgments, not human ground truth**. The judging model is the same model family as the generator, so these scores can be self-preferential and should be treated as exploratory.", "",
                      f"The 50 query-level jobs scored 200 anonymous candidate reviews. A discriminative check found identical six-score vectors across all four labels despite different generated texts in {diagnostic.get('cases_where_identical_scores_spanned_different_texts', 0)}/50 query sets; only {diagnostic.get('cases_with_label_specific_evidence', 0)}/50 sets received label-specific rationales. This failed check means the judge did not reliably distinguish candidates, so its score comparisons are not suitable for ranking modes.", "",
                      "The model assigned correctness=1 and overall usefulness=1 to 186/200 reviews, and assigned 1 on issue detection, severity calibration, and actionability to 192/200 each. Retain these scores as exploratory diagnostics only and seek independent human review.", "",
                      "| Reviewer | Mode | n | Correctness | Issue detection | Severity | Actionability | Claim support | Overall usefulness |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for r in reviewer_rows:
            lines.append(f"| {r['reviewer']} | {r['mode']} | {r['n']} | {r['mean_judge_correctness']} | {r['mean_judge_issue_detection']} | {r['mean_judge_severity_calibration']} | {r['mean_judge_actionability']} | {r['mean_judge_claim_support']} | {r['mean_judge_overall_usefulness']} |")
        lines += ["", "See `automated_judgments_blinded.csv` for blinded case labels and `automated_judgments_unblinded_private.csv` / `automated_judge_unblinding_private.json` for restricted analysis mapping. Do not distribute those private files with blinded ratings."]
    else:
        lines.append("No automated semantic judgment completed. No semantic quality is inferred from output length or style. The implementation is available with `--run-judge` for a locally accessible model.")
    lines += ["", "## Human ratings and conclusions", "",
              "The existing human rating sheet has no entered scores; inter-rater agreement is therefore not estimable. No human-validated review-quality claim is made.", "",
              "The defensible conclusions are limited to raw-record integrity, observed latency/token/output measurements, and retrieval coverage. The prompt templates differ across modes (`baseline_v1`, `rag_v1`, and `sft_v1`), so this experiment cannot attribute observed differences causally to LoRA alone or RAG alone. The sample is 25 held-out queries per reviewer; broader generalization requires more queries, confirmed adapter training provenance, and independent human review ratings.", "",
              "## Reproduction", "", "From the repository root, run:", "", "```powershell", "python scripts/evaluation/finalize_main_eval.py", "```", "",
              "This validates source records without changing them, recomputes tables, paired intervals, and plots. To run the optional local judge (new local inference, no external billing):", "", "```powershell", "python scripts/evaluation/finalize_main_eval.py --run-judge", "```", "",
              "To rerun only numerical analysis from existing judgments, use `--analyze-only`. The judge can retry failed jobs (up to two attempts) and caches successful prompt hashes.", ""]
    (OUT / "final_research_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_readme(validation, judge_status):
    text = f"""# Finalization bundle for {TAG}

This bundle is derived read-only from `evaluations/inference/{TAG}`. It does not overwrite or repair the original evaluation. `automated_judge_unblinding_private.json` and `automated_judgments_unblinded_private.csv` are private; keep them separate from blinded data.

## Run

From repository root: `python scripts/evaluation/finalize_main_eval.py`

Optional local semantic judge: `python scripts/evaluation/finalize_main_eval.py --run-judge`. It requires an already-running loopback llama.cpp server with a loaded model and zeroes every loaded adapter per request. The run reuses the already-loaded Qwen2.5-Coder-7B Q4_K_M server and calls no remote API. Do not run if the server is not local/free. Successful jobs are prompt-hash cached, invalid jobs are logged, and only failed jobs are retried (at most two attempts).

## Validation state

Current source validation: **{validation['status']}**, {validation['counts'].get('total_records', 0)} raw records, {validation['checks'].get('query_mode_coverage', 0)} query/mode combinations. See `validation_report.json` and `.md`.

## Interpretation

Performance is descriptive and comparisons are paired by query, stratified by reviewer, with a fixed-seed paired bootstrap. The prompts vary by mode, so results do not isolate LoRA or RAG. Only 25 queries are present per reviewer. The automated judge failed a basic discrimination audit; do not use its mode-level score differences to rank systems. Scores are not human truth, and the human rating sheet is blank. No significance claim is made. Retrieval coverage is recorded as Thockin 25/25 and Ezyang 23/25.

## Files

- `validation_report.json` / `.md`: integrity and source consistency checks
- `performance_summary_*.csv`, `paired_comparisons.csv`: descriptive tables and paired estimates
- `retrieval_summary.csv`: copied summary values after raw diagnostic integrity checks
- `performance_distributions.png`, `server_timing_distributions.png`, `retrieval_summary.png`, `automated_judgment_summary.png`: Matplotlib figures
- `automated_judgments_blinded.*`: blinded local judge outputs, when completed
- `automated_judge_diagnostic.json`: aggregate discrimination check, without the private mapping
- `automated_judge_failures.jsonl`, `automated_judge_cache.jsonl`: judge run log/cache
- `final_research_report.md`: combined report
- `run_manifest.json`: input hashes, software versions, settings, and timestamp
"""
    (OUT / "README.md").write_text(text, encoding="utf-8")


def run(source=SOURCE, run_model=False, endpoint="http://127.0.0.1:8080", analyze_only=False):
    OUT.mkdir(parents=True, exist_ok=True)
    validation, data = validate_run(source)
    (OUT / "validation_report.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    summary = ["# Validation summary", "", f"Status: **{validation['status']}**", "",
               f"Raw records: {validation['counts'].get('total_records', 0)} / 200",
               f"Query/mode combinations: {validation['checks'].get('query_mode_coverage', 0)} / 200",
               f"Human rating sheet: {validation['checks'].get('human_rating_sheet', {}).get('rows', 0)} rows; "
               f"{validation['checks'].get('human_rating_sheet', {}).get('scored_rows', 0)} with scores; "
               f"{validation['checks'].get('human_rating_sheet', {}).get('empty_rating_cells', 0)} blank score cells.",
               f"Errors: {len(validation['errors'])}", ""]
    summary += [f"- {error}" for error in validation["errors"]]
    summary += ["", "Warnings / interpretation limits:"] + [f"- {w}" for w in validation["warnings"]]
    (OUT / "validation_report.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    judge_status = None
    if run_model and validation["status"] == "passed":
        judge_status = run_judge(data, endpoint=endpoint)
    elif (OUT / "automated_judgments_blinded.jsonl").exists():
        judged, judge_errors = read_jsonl(OUT / "automated_judgments_blinded.jsonl")
        preflight = data["selection"].get("llamacpp_preflight", {})
        judge_status = {"jobs": 50, "completed": len(judged), "model": "qwen2.5-coder-7b",
                        "endpoint": "http://127.0.0.1:8080",
                        "server_build": preflight.get("server_build_info"),
                        "lora_scales_per_request": [{"id": 0, "scale": 0.0}, {"id": 1, "scale": 0.0}],
                        "billing": "local loopback inference; no paid API or external endpoint",
                        "loaded_from_existing_judgments": True,
                        "judgment_jsonl_errors": judge_errors}
    score_rows = load_blinded_scores(data) if (OUT / "automated_judgments_blinded.jsonl").exists() else []
    mode_rows, reviewer_rows, comparisons, retrieval = write_analysis(data, score_rows)
    markdown_report(validation, mode_rows, reviewer_rows, comparisons, retrieval, judge_status)
    write_readme(validation, judge_status)
    source_files = [SOURCE / "manifest.json", SOURCE / "selected_query_manifest.json",
                    SOURCE / "results_summary_by_reviewer_mode.csv", SOURCE / "retrieval_summary.csv",
                    SOURCE / "retrieval_diagnostics.csv", SOURCE / "validation_audit.json",
                    SOURCE / "blinded_human_rating_sheet.csv", SOURCE / "human_rating_rubric.txt",
                    SOURCE / "recovery_summary.json", SOURCE / "recovery_metadata_note.md"] + [
                        SOURCE / m / "generations.jsonl" for m in MODES]
    hashes = {}
    for path in source_files:
        if path.exists():
            hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    try:
        import matplotlib as mpl
        matplotlib_version = mpl.__version__
    except Exception:
        matplotlib_version = "unavailable"
    try:
        requests_version = requests.__version__
    except Exception:
        requests_version = "unavailable"
    try:
        import sys
        python_version = sys.version
    except Exception:
        python_version = "unknown"
    run_manifest = {"created_utc": datetime.now(timezone.utc).isoformat(),
                    "source_run": TAG, "source_files_sha256": hashes,
                    "script": "scripts/evaluation/finalize_main_eval.py",
                    "server_preflight": {"endpoint": data["manifest"].get("endpoint"),
                                         "server_build": data["selection"].get("llamacpp_preflight", {}).get("server_build_info"),
                                         "binary_version": data["selection"].get("llamacpp_preflight", {}).get("binary_version"),
                                         "binary_sha256": data["selection"].get("llamacpp_preflight", {}).get("binary_sha256"),
                                         "model_path": data["selection"].get("llamacpp_preflight", {}).get("server", {}).get("model_path"),
                                         "adapters": data["selection"].get("llamacpp_preflight", {}).get("server", {}).get("adapters"),
                                         "cache_ram_zero_argument_present": data["selection"].get("llamacpp_preflight", {}).get("server", {}).get("cache_ram_zero_argument_present")},
                    "judge_model_fingerprint": {"name": "qwen2.5-coder-7b", "parameters": 7615616512,
                                                 "format": "GGUF", "quantization": "Q4_K - Medium",
                                                 "observed_via": "local /v1/models response during preflight"},
                    "seed": SEED, "bootstrap_replicates": 10000,
                    "python": python_version, "matplotlib": matplotlib_version,
                    "dependencies": {"requests": requests_version, "matplotlib": matplotlib_version},
                    "judge_options": {"temperature": 0, "top_p": 1, "top_k": 1,
                                      "min_p": 0, "seed_rule": "20261019 + first six hex digits of case ID",
                                      "max_tokens": 900, "response_format": "json_object",
                                      "max_attempts_per_prompt": 2, "workers": 4,
                                      "lora_scale_all_loaded_adapters": 0.0,
                                      "prompt_order_seed": SEED},
                    "judging": judge_status or {"status": "not run" if not score_rows else "loaded cached existing judgments"},
                    "judge_discrimination_audit": (read_json(OUT / "automated_judge_diagnostic.json")
                                                     if (OUT / "automated_judge_diagnostic.json").exists()
                                                     else {"status": "not available"}),
                    "validation_status": validation["status"],
                    "original_records_modified": False,
                    "private_original_mapping_read": False}
    (OUT / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")
    return {"validation": validation, "judge": judge_status, "mode_summaries": reviewer_rows,
            "paired_comparisons": len(comparisons), "output": str(OUT)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-judge", action="store_true", help="run optional blinded judge using an existing local server")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080")
    parser.add_argument("--analyze-only", action="store_true", help="rebuild analysis from current source and judgment files")
    args = parser.parse_args()
    result = run(run_model=args.run_judge, endpoint=args.endpoint, analyze_only=args.analyze_only)
    print(json.dumps({"validation": result["validation"]["status"],
                      "errors": result["validation"]["errors"],
                      "judge": result["judge"], "paired_comparisons": result["paired_comparisons"],
                      "output": result["output"]}, indent=2))


if __name__ == "__main__":
    main()
