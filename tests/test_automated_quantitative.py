import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluation" / "automated_quantitative.py"
spec = importlib.util.spec_from_file_location("automated_quantitative", SCRIPT)
aq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aq)


def make_record(query_id, reviewer, mode, latency=2.0, comment="- Fix edge case in x.py:4"):
    rag = mode in ("base_rag", "lora_rag")
    return {
        "query_id": query_id, "reviewer": reviewer, "mode": mode,
        "pr_number": int(query_id.split(":")[1]), "generated_comment": comment,
        "ground_truth_comment": "Fix edge case", "retrieved": ([{"cos": .7, "doc_id": reviewer + ":1", "pr_number": 999}] if rag else None),
        "meta": {"latency_s": latency, "prompt_eval_count": 20, "eval_count": 10,
                 "server_timings": {"prompt_ms": 500, "predicted_ms": 250}},
    }


def test_malformed_and_blank_jsonl_lines_are_reported(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_text('{"ok": 1}\nnot-json\n\n[]\n', encoding="utf-8")
    rows, errors = aq.read_jsonl(path)
    assert rows == [{"ok": 1}]
    assert len(errors) == 3


def test_query_mode_pair_validation_detects_duplicates_missing_and_unexpected():
    rows = [make_record("r:1", "r", "base"), make_record("r:1", "r", "base"),
            make_record("r:1", "r", "base_rag"), make_record("r:2", "r", "lora")]
    counts, duplicates, missing, unexpected = aq.validate_record_set(["r:1"], rows)
    assert duplicates == [{"query_id": "r:1", "mode": "base", "count": 2}]
    assert {tuple(item) for item in missing} == {("r:1", "lora"), ("r:1", "lora_rag")}
    assert unexpected == [("r:2", "lora")]


def test_summary_denominators_latency_output_and_overlap_are_explicit():
    rows = [make_record("r:1", "r", "base", 1, "- Fix edge case in x.py:4"),
            make_record("r:2", "r", "base", 3, "- Fix edge case in x.py:4")]
    result = aq.summarize(rows, "r", "base")
    assert result["n_records"] == 2
    assert result["nonempty_outputs"] == 2
    assert result["mean_latency_s"] == pytest.approx(2)
    assert result["sd_latency_s"] == pytest.approx(2 ** .5)
    assert result["iqr_latency_s"] == pytest.approx(1)
    assert result["mean_output_words"] == 7
    assert result["historical_comment_overlap_denominator"] == 2
    assert "precision" not in result and "recall" not in result and "f1" not in result


def test_duplicate_list_item_rate_is_within_review_only():
    row = make_record("r:1", "r", "base", comment="- Same claim\n- Same claim")
    result = aq.summarize([row], "r", "base")
    assert result["exact_duplicate_unit_pairs"] == 1
    assert result["reviews_with_exact_duplicate_units"] == 1
    assert result["exact_duplicate_review_rate"] == 1


def test_retrieval_coverage_uses_query_denominator_and_item_similarity():
    rows = [make_record("thockin:1", "thockin", "base_rag"),
            make_record("thockin:2", "thockin", "base_rag")]
    rows[1]["retrieved"] = []
    result = next(x for x in aq.retrieval_summaries(rows) if x["reviewer"] == "thockin")
    assert result["query_count"] == 2
    assert result["queries_with_evidence"] == 1
    assert result["coverage_rate"] == .5
    assert result["empty_retrieval_count"] == 1
    assert result["mean_cosine_similarity_per_item"] == .7


def test_paired_comparison_aligns_query_and_bootstrap_is_reproducible(monkeypatch):
    monkeypatch.setattr(aq, "REPS", 200)
    rows = []
    selected = {}
    for reviewer in aq.REVIEWERS:
        q = reviewer + ":1"
        selected[q] = {"reviewer": reviewer}
        for mode in aq.MODES:
            rows.append(make_record(q, reviewer, mode, latency=1 + aq.MODES.index(mode)))
    first = aq.paired_comparisons(rows, selected)
    second = aq.paired_comparisons(rows, selected)
    assert first == second
    overall = next(r for r in first if r["reviewer"] == "all_equal_reviewer_weight"
                   and r["mode_a"] == "base" and r["mode_b"] == "base_rag" and r["metric"] == "latency_s")
    assert overall["n_pairs"] == 2
    assert overall["mean_delta_b_minus_a"] == 1
    assert overall["bootstrap_95_ci_low"] == 1
    assert overall["bootstrap_95_ci_high"] == 1


def test_text_agreement_is_labeled_as_non_quality_proxy():
    rows = [make_record("r:1", "r", mode, comment="A finding at file.py:2") for mode in aq.MODES]
    result = aq.text_agreement(rows)
    assert len(result) == 6
    assert all(x["paired_queries"] == 1 for x in result)
    assert all("not correctness" in x["interpretation"] for x in result)


def test_figure_generation_writes_only_supported_nonempty_plots(tmp_path, monkeypatch):
    monkeypatch.setattr(aq, "OUT", tmp_path)
    monkeypatch.setattr(aq, "REPS", 200)
    rows = []
    for reviewer in aq.REVIEWERS:
        for mode in aq.MODES:
            rows.append(make_record(reviewer + ":1", reviewer, mode, latency=2 + aq.MODES.index(mode)))
    retrieval = aq.retrieval_summaries(rows)
    selected = {r["query_id"]: {"reviewer": r["reviewer"]} for r in rows}
    paired = aq.paired_comparisons(rows, selected)
    aq.figures(rows, retrieval, paired)
    pngs = list(tmp_path.glob("*.png"))
    assert len(pngs) == 9
    assert all(p.stat().st_size > 0 for p in pngs)
    assert (tmp_path / "output_structure_proxies.csv").stat().st_size > 0
