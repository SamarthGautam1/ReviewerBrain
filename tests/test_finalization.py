import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "evaluation"))
import finalize_main_eval as finalizer


MODES = finalizer.MODES
REVIEWERS = finalizer.REVIEWERS


def make_fixture(tmp_path):
    source = tmp_path / "evaluations" / "inference" / finalizer.TAG
    source.mkdir(parents=True)
    heldout = tmp_path / "evaluations" / "heldout"
    heldout.mkdir(parents=True)
    rows, selected, ids = [], [], []
    for reviewer in REVIEWERS:
        for i in range(25):
            qid, pr = f"{reviewer}:{i}", (1000 if reviewer == "thockin" else 2000) + i
            ids.append(qid)
            rows.append({"query_id": qid, "reviewer": reviewer, "query_pr_number": pr,
                         "query_review_comment": f"target-{qid}", "file": "pkg/file.go"})
            selected.append({"query_id": qid, "reviewer": reviewer, "pr_number": pr})
    (heldout / "eval_heldout_queries.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    (source / "manifest.json").write_text(json.dumps({
        "sample": {"query_ids": ids},
        "mode_templates": {"base": "baseline_v1", "base_rag": "rag_v1",
                           "lora": "sft_v1", "lora_rag": "rag_v1"}}), encoding="utf-8")
    (source / "selected_query_manifest.json").write_text(
        json.dumps({"selection": {"selected_queries": selected}}), encoding="utf-8")
    for mode in MODES:
        (source / mode).mkdir()
        records = []
        for row in rows:
            reviewer, qid = row["reviewer"], row["query_id"]
            records.append({"query_id": qid, "reviewer": reviewer, "mode": mode,
                            "prompt_template": {"base": "baseline_v1", "base_rag": "rag_v1",
                                                "lora": "sft_v1", "lora_rag": "rag_v1"}[mode],
                            "pr_number": row["query_pr_number"],
                            "ground_truth_comment": row["query_review_comment"],
                            "uses_rag": mode in ("base_rag", "lora_rag"),
                            "uses_adapter": mode in ("lora", "lora_rag"),
                            "messages": [{"role": "user", "content": "File: pkg/file.go\nCode change: diff"}],
                            "retrieved": [], "generated_comment": "valid review",
                            "meta": {"latency_s": 1.0, "prompt_eval_count": 10,
                                     "eval_count": 4, "done_reason": "stop",
                                     "server_build": "test", "server_timings": {},
                                     "active_adapter": reviewer if mode in ("lora", "lora_rag") else None,
                                     "lora_scale": 1.0 if mode in ("lora", "lora_rag") else 0.0}})
        (source / mode / "generations.jsonl").write_text(
            "\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8")
    with (source / "results_summary_by_reviewer_mode.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["reviewer", "mode", "n_records", "success_count",
                                               "mean_latency_s", "mean_prompt_tokens",
                                               "mean_generated_tokens", "mean_output_words"])
        writer.writeheader()
        for reviewer in REVIEWERS:
            for mode in MODES:
                writer.writerow({"reviewer": reviewer, "mode": mode, "n_records": 25,
                                 "success_count": 25, "mean_latency_s": 1,
                                 "mean_prompt_tokens": 10, "mean_generated_tokens": 4,
                                 "mean_output_words": 2})
    diag_fields = ["query_id", "reviewer", "pr_number", "mode", "evidence_count"]
    with (source / "retrieval_diagnostics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=diag_fields); writer.writeheader()
        for row in rows:
            for mode in ("base_rag", "lora_rag"):
                writer.writerow({"query_id": row["query_id"], "reviewer": row["reviewer"],
                                 "pr_number": row["query_review_comment"], "mode": mode,
                                 "evidence_count": 0})
    with (source / "retrieval_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["reviewer", "mode", "query_count", "queries_with_evidence",
                                               "coverage_rate", "mean_evidence_count", "mean_cosine_similarity"])
        writer.writeheader()
        for reviewer in REVIEWERS:
            for mode in ("base_rag", "lora_rag"):
                writer.writerow({"reviewer": reviewer, "mode": mode, "query_count": 25,
                                 "queries_with_evidence": 0, "coverage_rate": 0,
                                 "mean_evidence_count": 0, "mean_cosine_similarity": 0})
    with (source / "blinded_human_rating_sheet.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["blind_output_id", "technical_correctness_1_5"])
        writer.writeheader()
        writer.writerow({"blind_output_id": "blind-1", "technical_correctness_1_5": ""})
    return source, rows


def test_jsonl_reports_malformed_line(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_text('{"ok":true}\nnot-json\n', encoding="utf-8")
    records, errors = finalizer.read_jsonl(path)
    assert records == [{"ok": True}]
    assert len(errors) == 1 and errors[0]["line"] == 2


def test_duplicate_missing_and_unexpected_combinations_are_detected():
    rows = [{"query_id": "q1", "mode": "base"},
            {"query_id": "q1", "mode": "base"},
            {"query_id": "q2", "mode": "extra"}]
    result = finalizer.combination_coverage(["q1", "q2"], ["base", "rag"], rows)
    assert result["duplicates"] == [{"query_id": "q1", "mode": "base", "count": 2}]
    assert result["missing"] == [{"query_id": "q1", "mode": "rag"},
                                 {"query_id": "q2", "mode": "base"},
                                 {"query_id": "q2", "mode": "rag"}]
    assert result["unexpected"] == [{"query_id": "q2", "mode": "extra"}]


def test_full_validation_detects_missing_required_field_and_empty_ratings(tmp_path, monkeypatch):
    source, _ = make_fixture(tmp_path)
    monkeypatch.setattr(finalizer, "ROOT", tmp_path)
    one = source / "base" / "generations.jsonl"
    records = [json.loads(line) for line in one.read_text(encoding="utf-8").splitlines()]
    del records[0]["generated_comment"]
    one.write_text("\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8")
    report, _ = finalizer.validate_run(source)
    assert report["status"] == "failed"
    assert report["checks"]["required_field_issues"][0]["fields"] == ["generated_comment"]
    assert report["checks"]["human_rating_sheet"]["rows"] == 1
    assert report["checks"]["human_rating_sheet"]["scored_rows"] == 0


def test_paired_comparison_uses_only_query_aligned_pairs():
    records = []
    for reviewer in REVIEWERS:
        for mode, qids in (("base", [f"{reviewer}:1", f"{reviewer}:2"]),
                           ("lora", [f"{reviewer}:1"])):
            for qid in qids:
                records.append({"query_id": qid, "reviewer": reviewer, "mode": mode,
                                "generated_comment": "one two", "meta": {"latency_s": 2 if mode == "lora" else 1,
                                                                         "prompt_eval_count": 3,
                                                                         "eval_count": 2}})
    result = [r for r in finalizer.paired_results(records, bootstrap_n=100)
              if r["mode_a"] == "base" and r["mode_b"] == "lora" and
              r["reviewer"] == "thockin" and r["metric"] == "latency_s"][0]
    assert result["n_pairs"] == 1
    assert result["mean_delta_b_minus_a"] == 1


def test_invalid_judge_output_is_rejected():
    labels = ["A", "B"]
    with pytest.raises(ValueError):
        finalizer.parse_judgment('{"reviews":[]}', labels)
    with pytest.raises(ValueError):
        finalizer.parse_judgment('{"reviews":[{"label":"A","scores":{},"evidence":"not enough"}]}', labels)


def _valid_judgment(labels):
    dims = {dim: 3 for dim in finalizer.SCORE_DIMS}
    return json.dumps({"reviews": [{"label": label, "scores": dims,
                                    "evidence": "The diff changes a concrete validation branch."}
                       for label in labels]})


def test_judge_retries_invalid_response_then_uses_success_cache(tmp_path, monkeypatch):
    source, _ = make_fixture(tmp_path)
    monkeypatch.setattr(finalizer, "ROOT", tmp_path)
    monkeypatch.setattr(finalizer, "OUT", tmp_path / "out")
    report, data = finalizer.validate_run(source)
    assert report["status"] == "passed"
    def fake_get(url, **kwargs):
        payload = ([{"id": 0, "path": "adapter.gguf"}] if url.endswith("/lora-adapters")
                   else {"build_info": "fake", "model_path": "local.gguf", "model_ftype": "Q4_K"})
        return SimpleNamespace(json=lambda: payload, raise_for_status=lambda: None)
    monkeypatch.setattr(finalizer.requests, "get", fake_get)
    calls = []

    def post(url, json, timeout):
        calls.append(json)
        labels = [chr(c) for c in range(ord("A"), ord("E"))
                  if f"Review {chr(c)}:" in json["messages"][1]["content"]]
        body = "not-json" if len(calls) == 1 else _valid_judgment(labels)
        return SimpleNamespace(raise_for_status=lambda: None,
                               json=lambda: {"choices": [{"message": {"content": body}}]})

    monkeypatch.setattr(finalizer.requests, "post", post)
    result = finalizer.run_judge(data, max_attempts=2)
    assert result["completed"] == 50
    assert len(calls) < 51  # prompt-hash cache collapses identical cases
    assert len(calls) >= 2  # first invalid response was retried and accepted
    assert all(call["lora"] == [{"id": 0, "scale": 0.0}] for call in calls)
    (finalizer.OUT / "automated_judgments_blinded.jsonl").unlink()
    post_calls = len(calls)
    finalizer.run_judge(data, max_attempts=2)
    assert len(calls) == post_calls  # all 50 successful jobs reused by hash


def test_summary_and_bootstrap_are_reproducible():
    records = [{"mode": "base", "reviewer": "thockin", "generated_comment": "one two",
                "meta": {"latency_s": 1.0, "prompt_eval_count": 2, "eval_count": 3}}]
    assert finalizer.aggregate_records(records)["mean_output_words"] == 2
    left = finalizer.bootstrap_mean_ci([1, 2, 3], __import__("random").Random(42), 100)
    right = finalizer.bootstrap_mean_ci([1, 2, 3], __import__("random").Random(42), 100)
    assert left == right
