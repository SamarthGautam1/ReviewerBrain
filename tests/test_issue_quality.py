import pytest

from reviewerbrain.evaluation.issue_quality import score_query


def refs(*issues):
    return [{"reference_issue_id": i, "status": "verified", "severity": s}
            for i, s in issues]


def finding(status, issue="", **extra):
    return {"status": status, "reference_issue_id": issue, **extra}


def test_pending_when_reference_inventory_is_not_complete():
    result = score_query(refs(("R1", "high")), [finding("valid", "R1")],
                         reference_set_complete=False)
    assert result["status"] == "pending_reference_set"
    assert result["tp"] is None


def test_pending_when_candidate_findings_are_not_adjudicated():
    result = score_query(refs(("R1", "high")),
                         [{"reference_issue_id": "R1"}],
                         reference_set_complete=True)
    assert result["status"] == "pending_findings"
    assert result["precision"] is None


def test_unverified_reference_cannot_be_used_as_gold():
    result = score_query([{"reference_issue_id": "R1", "status": "unverified",
                           "severity": "high"}], [], reference_set_complete=True)
    assert result["status"] == "pending_unverified_reference"
    assert result["fn"] is None


def test_tp_fp_fn_precision_recall_and_review_denominator():
    result = score_query(refs(("R1", "high"), ("R2", "low")),
                         [finding("valid", "R1"), finding("invalid")],
                         reference_set_complete=True)
    assert (result["tp"], result["fp"], result["fn"]) == (1, 1, 1)
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)
    assert result["f1"] == pytest.approx(0.5)
    assert result["false_positives_per_review"] == 1


def test_partial_and_ambiguous_matches_are_not_primary_true_positives():
    result = score_query(refs(("R1", "critical")),
                         [finding("partial", "R1"), finding("ambiguous", "R1")],
                         reference_set_complete=True)
    assert result["tp"] == 0
    assert result["fn"] == 1
    assert result["recall_ambiguity_lower"] == 0
    assert result["recall_ambiguity_upper"] == 1


def test_duplicate_findings_do_not_inflate_true_positives():
    result = score_query(refs(("R1", "medium")),
                         [finding("valid", "R1"), finding("valid", "R1")],
                         reference_set_complete=True)
    assert result["tp"] == 1
    assert result["duplicate_findings"] == 1


def test_invalid_match_and_unknown_reference_are_rejected():
    with pytest.raises(ValueError, match="no verified reference"):
        score_query(refs(("R1", "medium")), [finding("valid", "R2")],
                    reference_set_complete=True)


def test_severity_weighted_recall_uses_reference_issue_weights():
    result = score_query(refs(("R1", "critical"), ("R2", "low")),
                         [finding("valid", "R2")], reference_set_complete=True)
    assert result["severity_weighted_recall"] == pytest.approx(1 / 5)


def test_verified_empty_reference_set_has_no_recall_denominator():
    result = score_query([], [finding("no_finding")], reference_set_complete=True)
    assert result["status"] == "scored"
    assert result["precision"] is None
    assert result["recall"] is None
    assert result["f1"] is None
