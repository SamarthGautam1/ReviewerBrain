import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/evaluation/reference_match_metrics.py"
spec = importlib.util.spec_from_file_location("reference_match_metrics", SCRIPT)
rm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rm)


def candidate(text, **extra):
    return {"finding_text": text, **extra}


def reference(text, **extra):
    return {"reference_text": text, **extra}


def test_exact_and_normalized_text_matches():
    assert rm.similarity("Missing guard for nil", "Missing guard for nil")[0] == 1
    assert rm.similarity("- Missing guard for nil!", "Missing guard for nil")[0] == 1


def test_location_aware_match_boosts_shared_file():
    text = "In pkg/cache.go, the missing guard can panic."
    no_location = rm.similarity(text, "The missing guard can panic.", reference_file="other.go")[0]
    with_location = rm.similarity(text, "The missing guard can panic.", reference_file="pkg/cache.go")[0]
    assert with_location > no_location


def test_explicit_matching_line_receives_additional_location_weight():
    text = "In pkg/cache.go:42, the guard can panic."
    same_line = rm.similarity(text, "pkg/cache.go:42 has the missing guard.", reference_file="pkg/cache.go")[0]
    other_line = rm.similarity(text, "pkg/cache.go:43 has the missing guard.", reference_file="pkg/cache.go")[0]
    assert same_line > other_line


def test_duplicates_do_not_inflate_true_positives():
    rows = [candidate("The cache is not invalidated after update."),
            candidate("The cache is not invalidated after update.", duplicate_of=1)]
    result = rm.score_query(rows, [reference("The cache is not invalidated after update.")])
    assert result["tp_reference_matches"] == 1
    assert result["candidate_findings"] == 1


def test_one_reference_cannot_match_two_distinct_findings():
    rows = [candidate("The cache is not invalidated after update."),
            candidate("Cache is not invalidated after update, causing stale reads.")]
    result = rm.score_query(rows, [reference("The cache is not invalidated after update.")], threshold=.3)
    assert len([m for m in result["assignments"] if m["status"] == "matched"]) <= 1


def test_missing_reference_data_is_not_scored():
    selected = {"q": {"reviewer": "thockin"}}
    rows, _ = rm.metrics_for_threshold({("q", "base"): [candidate("A possible defect.")]}, {}, selected, .6)
    assert rows == []


def test_zero_denominators_are_undefined():
    result = rm.score_query([], [])
    assert result["precision_reference_match"] is None
    assert result["recall_reference_match"] is None
    assert result["f1_reference_match"] is None


def test_malformed_generated_review_is_recorded():
    source = {mode: [] for mode in rm.MODES}
    source["base"] = [{"query_id": "q", "generated_comment": None}]
    findings, candidates, malformed = rm.extract_all(source)
    assert findings == [] and not candidates
    assert malformed[0]["reason"] == "missing or empty generated_comment"


def test_query_alignment_requires_every_mode_once(monkeypatch, tmp_path):
    # Alignment validation is exercised through the source validator using an isolated fixture layout.
    source, auto = rm.SOURCE, rm.AUTO
    monkeypatch.setattr(rm, "SOURCE", tmp_path / "source")
    monkeypatch.setattr(rm, "AUTO", tmp_path / "auto")
    monkeypatch.setattr(rm, "ROOT", tmp_path)
    rm.SOURCE.mkdir(); rm.AUTO.mkdir()
    (rm.AUTO / "validation_report.json").write_text('{"status":"passed"}')
    query_ids = [f"q{i}" for i in range(50)]
    (rm.SOURCE / "selected_query_manifest.json").write_text(
        __import__("json").dumps({"selection":{"selected_queries":[{"query_id": q} for q in query_ids]}}))
    (tmp_path / "evaluations/heldout").mkdir(parents=True)
    (tmp_path / "evaluations/heldout/eval_heldout_queries.jsonl").write_text(
        "".join(__import__("json").dumps({"query_id": q, "query_review_comment":"comment"})+"\n" for q in query_ids))
    for mode in rm.MODES:
        (rm.SOURCE / mode).mkdir()
        ids = query_ids[:-1] if mode == "lora_rag" else query_ids
        rows = [{"query_id": q, "mode":mode, "reviewer":"thockin", "pr_number":1, "file":"x.go",
                 "ground_truth_comment":"comment"} for q in ids]
        (rm.SOURCE / mode / "generations.jsonl").write_text("".join(__import__("json").dumps(x)+"\n" for x in rows))
    import pytest
    with pytest.raises(ValueError, match="one-to-one with the 50-query manifest"):
        rm.load_data()
    monkeypatch.setattr(rm, "SOURCE", source); monkeypatch.setattr(rm, "AUTO", auto)


def test_bootstrap_is_reproducible():
    values = [0, .25, .5, .75, 1]
    assert rm.bootstrap_ci(values, 42) == rm.bootstrap_ci(values, 42)


def test_threshold_sensitivity_is_configured_and_changes_match_count():
    row = candidate("The buffer is not freed after error.")
    ref = reference("Buffer is never released after an error occurs.")
    low = rm.score_query([row], [ref], threshold=.3)
    high = rm.score_query([row], [ref], threshold=.7)
    assert len(rm.THRESHOLDS) >= 4
    assert low["tp_reference_matches"] >= high["tp_reference_matches"]
