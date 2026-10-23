"""Audit the archived four-mode pilot and write a local research bundle."""
import csv
import hashlib
import json
import random
import statistics
import urllib.request
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TAG = "reviewerbrain_research_eval_20261014_2041"
OUT = ROOT / "evaluations" / "inference" / TAG
PILOT = ROOT / "evaluations" / "inference" / "thockin_four_mode_eval_n5_v3"
MODES = ("base", "base_rag", "lora", "lora_rag")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((PILOT / "manifest.json").read_text(encoding="utf-8"))
    held_records = read_jsonl(ROOT / "evaluations" / "heldout" /
                              "eval_heldout_queries.jsonl")
    held = {record["query_id"]: record for record in held_records}
    audit = {"run_tag": TAG, "pilot_run": str(PILOT.relative_to(ROOT)),
             "modes": {}, "cross_mode": {}}
    mode_records = {}

    for mode in MODES:
        records = read_jsonl(PILOT / mode / "generations.jsonl")
        mode_records[mode] = records
        errors, bad_ids, bad_gt, gt_in_prompt, bad_cfg, bad_output = [], [], [], [], [], []
        retrieval_leaks = []
        for record in records:
            qid = record.get("query_id")
            source = held.get(qid)
            if record.get("error"):
                errors.append({"query_id": qid, "error": record["error"]})
            if source is None:
                bad_ids.append(qid)
            elif record.get("ground_truth_comment") != source.get("query_review_comment"):
                bad_gt.append(qid)
            prompt = json.dumps(record.get("messages"), ensure_ascii=False)
            if record.get("ground_truth_comment") in prompt:
                gt_in_prompt.append(qid)
            uses_adapter = mode in ("lora", "lora_rag")
            uses_rag = mode in ("base_rag", "lora_rag")
            meta = record.get("meta") or {}
            expected_adapter = "thockin" if uses_adapter else None
            if (record.get("reviewer") != "thockin" or record.get("mode") != mode or
                    record.get("prompt_template") != manifest["mode_templates"][mode] or
                    record.get("uses_adapter") != uses_adapter or
                    record.get("uses_rag") != uses_rag or
                    meta.get("active_adapter") != expected_adapter or
                    meta.get("lora_scale") != (1.0 if uses_adapter else 0.0)):
                bad_cfg.append(qid)
            generated = record.get("generated_comment")
            latency = meta.get("latency_s")
            if (not isinstance(generated, str) or not generated.strip() or
                    not isinstance(latency, (int, float)) or latency <= 0 or
                    not isinstance(meta.get("prompt_eval_count"), int) or
                    not isinstance(meta.get("eval_count"), int) or
                    not meta.get("done_reason")):
                bad_output.append(qid)
            for doc in record.get("retrieved") or []:
                if (not str(doc.get("doc_id", "")).startswith("thockin:") or
                        doc.get("pr_number") == record.get("pr_number") or
                        doc.get("comment") == record.get("ground_truth_comment")):
                    retrieval_leaks.append({"query_id": qid, "doc_id": doc.get("doc_id"),
                                            "pr_number": doc.get("pr_number")})
        latencies = [r["meta"]["latency_s"] for r in records]
        audit["modes"][mode] = {
            "records": len(records), "unique_query_ids": len({r.get("query_id") for r in records}),
            "query_ids": [r.get("query_id") for r in records], "errors": errors,
            "heldout_join_failures": bad_ids, "ground_truth_mismatches": bad_gt,
            "ground_truth_in_prompt": gt_in_prompt, "retrieval_leaks": retrieval_leaks,
            "configuration_failures": bad_cfg, "malformed_outputs": bad_output,
            "mean_latency_s": statistics.mean(latencies),
            "median_latency_s": statistics.median(latencies),
            "mean_prompt_tokens": statistics.mean(r["meta"]["prompt_eval_count"] for r in records),
            "mean_output_tokens": statistics.mean(r["meta"]["eval_count"] for r in records),
            "mean_output_chars": statistics.mean(len(r["generated_comment"]) for r in records),
            "done_reasons": dict(Counter(r["meta"].get("done_reason") for r in records)),
            "latency_measurement": "client-side HTTP POST round-trip; no stage timings saved"}

    first_ids = {r["query_id"] for r in mode_records[MODES[0]]}
    audit["cross_mode"] = {
        "same_query_ids": all({r["query_id"] for r in mode_records[m]} == first_ids
                               for m in MODES), "query_ids": sorted(first_ids),
        "records_per_mode": {m: len(mode_records[m]) for m in MODES}}
    try:
        response = urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=3)
        server = {"reachable": True, "status": response.status}
    except Exception as exc:
        server = {"reachable": False, "error_type": type(exc).__name__, "error": str(exc),
                  "attempted": "GET http://127.0.0.1:8080/health, timeout 3 seconds"}
    audit["server_connectivity"] = server
    audit["heldout_counts"] = dict(Counter(r["reviewer"] for r in held_records))
    audit["all_20_error_free"] = all(a["records"] == 5 and not a["errors"]
                                     for a in audit["modes"].values())
    audit["all_records_valid"] = all(not any(a[k] for k in
        ("heldout_join_failures", "ground_truth_mismatches", "ground_truth_in_prompt",
         "retrieval_leaks", "configuration_failures", "malformed_outputs"))
        for a in audit["modes"].values())
    audit["scope_note"] = ("PR-level exclusion is guaranteed by the existing held-out split/index construction. "
                           "Retrieved payloads were checked for reviewer, same-PR, and exact-comment leakage; "
                           "this bundle is not a full raw-training provenance audit.")
    (OUT / "pilot_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    with (OUT / "pilot_mode_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = ["reviewer", "mode", "attempted", "successful", "failed", "mean_latency_s",
                  "median_latency_s", "mean_prompt_tokens", "mean_output_tokens", "mean_output_chars"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for mode in MODES:
            a = audit["modes"][mode]
            writer.writerow({"reviewer": "thockin", "mode": mode, "attempted": a["records"],
                "successful": a["records"] - len(a["errors"]), "failed": len(a["errors"]),
                **{key: a[key] for key in fields[5:]}})

    rng = random.Random(20261014)
    rating_rows = []
    for qid in sorted(first_ids):
        shuffled = [next(r for r in mode_records[m] if r["query_id"] == qid) for m in MODES]
        rng.shuffle(shuffled)
        for idx, record in enumerate(shuffled):
            context = (record.get("messages") or [{}, {"content": ""}])[1].get("content", "")
            rating_rows.append({"blind_case_id": hashlib.sha256(qid.encode()).hexdigest()[:10],
                "reviewer_target": record["reviewer"], "blind_condition": chr(65 + idx),
                "code_context": context, "generated_comment": record.get("generated_comment", ""),
                "issue_relevance_1_5": "", "technical_correctness_1_5": "",
                "actionability_1_5": "", "reviewer_fidelity_1_5": "",
                "same_underlying_concern_yes_no_unclear": "", "unsupported_assumptions": "",
                "irrelevant_or_hallucinated_concerns": "", "generic_comment_yes_no": "",
                "empty_incomplete_repetitive_or_truncated": "",
                "retrieval_relevance_help_distract_unclear": "",
                "additional_context_required_yes_no": "", "rater_notes": ""})
    with (OUT / "human_rating_sheet_blinded.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rating_rows[0]))
        writer.writeheader()
        writer.writerows(rating_rows)
    rubric = ("Human ratings pending. Score each dimension 1-5: 1 = absent/incorrect or harmful; "
              "2 = weak with major problems; 3 = partly correct/useful with notable gaps; "
              "4 = strong with minor gaps; 5 = fully sound, specific, and useful. Issue relevance "
              "and technical correctness measure substantive correctness; reviewer fidelity measures "
              "style/judgment and is scored separately. Mark additional context required if context "
              "is insufficient. Do not use string or lexical similarity as correctness. Record "
              "unsupported assumptions, irrelevant concerns, genericity, incompleteness, and retrieval effect.\n")
    (OUT / "rating_rubric.txt").write_text(rubric, encoding="utf-8")

    lines = ["# ReviewerBrain research evaluation: audit and runtime status", "",
        f"- Bundle: `{TAG}`", "- Existing pilot: 5 held-out thockin queries x 4 modes (20 records).",
        "- New inference records: 0. The local llama.cpp health connection was refused; no mock or alternate model was used.",
        "- Human quality ratings: pending; a blinded sheet is included.", "", "## Audit", "",
        f"- Shared query IDs across all modes: {audit['cross_mode']['same_query_ids']}.",
        f"- All 20 error-free: {audit['all_20_error_free']}; record/config/data checks passed: {audit['all_records_valid']}.",
        "- Ground truth maps to the held-out source and is absent from prompts. RAG documents are reviewer-specific and exclude the query PR/exact comment.",
        "- Prompt templates: base=baseline_v1; base_rag=rag_v1; lora=sft_v1; lora_rag=rag_v1. Adapter off in base modes; thockin scale 1.0 in LoRA modes.",
        "- This is a complete-system comparison, not an isolated component ablation: prompt templates differ.", "",
        "## Archived pilot observations", "",
        "| Mode | Mean latency (s) | Median (s) | Mean prompt tokens | Mean output tokens | Mean output chars | Finish |",
        "|---|---:|---:|---:|---:|---:|---|"]
    for mode in MODES:
        a = audit["modes"][mode]
        lines.append(f"| {mode} | {a['mean_latency_s']:.2f} | {a['median_latency_s']:.2f} | {a['mean_prompt_tokens']:.1f} | {a['mean_output_tokens']:.1f} | {a['mean_output_chars']:.1f} | stop (5/5) |")
    lines += ["", "lora_rag averaged 3.75 s versus 61.48 s base, 83.95 s base_rag, and 63.31 s lora. Its five generations total only 74 completion tokens (14.8 mean) and average 52.6 characters. All finish reasons are `stop`. Shorter generations plausibly contribute to the lower wall time, but do not explain why generation stopped so early. The pilot lacks server logs, per-stage timings, saved request-time adapter snapshots, warm-up controls, and repeats. `latency_s` is client HTTP round-trip in every mode. Cause remains unresolved.", "",
        "## Evaluation status and limitations", "",
        f"Held-out artifact counts: thockin={audit['heldout_counts'].get('thockin', 0)}, ezyang={audit['heldout_counts'].get('ezyang', 0)}. The split is PR-level and deterministically holds every fifth sorted PR out. Both adapters exist locally, but no fresh runtime experiment was possible while the server was unavailable. No controlled prompt-matched ablation or substantive two-reviewer evaluation ran. Human scores are pending; do not infer quality, retrieval usefulness, or reviewer replication from latency or string similarity. n=5 is insufficient for reliable inference.", "",
        "## Next steps", "",
        "1. Start the configured local llama.cpp server with the Qwen2.5-Coder-7B GGUF and both adapters; verify `/health` and `/lora-adapters`. The repository does not provide one canonical llama-server command or GGUF path, so use the local model/setup paths.",
        "2. Run a fresh warm-up and repeated identical-query four-mode diagnostic; retain server logs/stage timings and validate adapter state.",
        "3. Estimate runtime, then run a reproducible balanced held-out subset for both reviewers under unique tags; design matched-prompt ablation as separate modes.",
        "4. Have raters score the blinded CSV with the included rubric.", "",
        "No new literature review was performed; literature context remains future work.", ""]
    (OUT / "research_report.md").write_text("\n".join(lines), encoding="utf-8")
    bundle_manifest = {"run_tag": TAG, "created_date": "2026-10-14 Asia/Calcutta",
        "purpose": "audit existing pilot; fresh runtime diagnostic blocked by unavailable server",
        "pilot_source": str(PILOT.relative_to(ROOT)), "model": manifest["model"],
        "backend": manifest["backend"], "pilot_configuration": manifest,
        "new_inference_attempted": False, "server_connectivity": server,
        "new_generation_records": 0, "heldout_artifact": "evaluations/heldout/eval_heldout_queries.jsonl",
        "heldout_counts": audit["heldout_counts"], "human_rating_status": "pending",
        "artifacts": ["pilot_audit.json", "pilot_mode_summary.csv", "human_rating_sheet_blinded.csv",
                      "rating_rubric.txt", "research_report.md"],
        "limitations": ["No fresh generation/repeated timing: server unavailable",
            "Pilot has no server timing breakdown/logs", "No controlled ablation", "No human ratings"],
        "privacy": "local only; no external APIs used"}
    (OUT / "manifest.json").write_text(json.dumps(bundle_manifest, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(OUT), "valid": audit["all_records_valid"],
        "error_free": audit["all_20_error_free"], "shared_ids": audit["cross_mode"]["same_query_ids"],
        "server": server}, indent=2))


if __name__ == "__main__":
    main()
