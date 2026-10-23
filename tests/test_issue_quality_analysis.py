import csv
import importlib.util
import json
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluation" / "analyze_issue_quality.py"
spec = importlib.util.spec_from_file_location("issue_quality_analysis", SCRIPT)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def write_rows(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_completed_human_labels_produce_only_adjudicated_metrics(tmp_path):
    modes = ["base", "base_rag", "lora", "lora_rag"]
    codebook = {"case_x": {chr(65+i): {"query_id": "hidden:q1",
        "reviewer": "thockin", "pr_number": 10, "mode": mode}
        for i, mode in enumerate(modes)}}
    (tmp_path / "blind_codebook_private.json").write_text(json.dumps(codebook), encoding="utf-8")
    finding_fields = ["case_id", "blind_condition", "finding_index", "finding_text",
                      "location_path", "validity", "reference_issue_id", "reference_evidence",
                      "severity", "severity_rationale", "adjudication_status",
                      "false_positive_check", "actionability_0_2", "localization_0_2"]
    find_rows = []
    for i, condition in enumerate("ABCD"):
        validity = ["valid", "invalid", "no_finding", "partial"][i]
        find_rows.append({"case_id": "case_x", "blind_condition": condition,
            "finding_index": "1", "finding_text": "Potential incorrect handling" if validity != "no_finding" else "",
            "location_path": "src/file.py" if validity != "no_finding" else "",
            "validity": validity, "reference_issue_id": "R1" if validity in {"valid", "partial"} else "",
            "reference_evidence": "Validated against diff and behavior" if validity != "no_finding" else "",
            "severity": "high" if validity != "no_finding" else "",
            "severity_rationale": "Could cause incorrect results" if validity != "no_finding" else "",
            "adjudication_status": "complete", "false_positive_check": "verified" if validity == "invalid" else "",
            "actionability_0_2": "2", "localization_0_2": "1"})
    write_rows(tmp_path / "finding_adjudication_template.csv", finding_fields, find_rows)
    reference_fields = ["case_id", "reference_set_complete_yes_no_unclear", "reference_issue_id",
                        "label_status", "issue_description", "location_path", "severity",
                        "severity_rationale", "evidence_source", "evidence_quote_or_link",
                        "verification_notes"]
    write_rows(tmp_path / "reference_issue_template.csv", reference_fields, [{
        "case_id": "case_x", "reference_set_complete_yes_no_unclear": "yes",
        "reference_issue_id": "R1", "label_status": "verified", "issue_description": "Bad behavior",
        "location_path": "src/file.py", "severity": "high", "severity_rationale": "Breaks callers",
        "evidence_source": "diff", "evidence_quote_or_link": "Relevant changed line",
        "verification_notes": "Independently checked"}])

    result = analysis.analyze(tmp_path)
    assert result["status"] == "pending_human_adjudication"  # ezyang has no sample in this fixture
    assert result["query_mode_groups_scored"] == 4
    rows = analysis.read_csv(tmp_path / "issue_metrics_by_reviewer_mode.csv")
    by_mode = {r["mode"]: r for r in rows if r["reviewer"] == "thockin"}
    assert (by_mode["base"]["tp"], by_mode["base"]["fp"], by_mode["base"]["fn"]) == ("1", "0", "0")
    assert (by_mode["base_rag"]["tp"], by_mode["base_rag"]["fp"], by_mode["base_rag"]["fn"]) == ("0", "1", "1")
    assert by_mode["base_rag"]["false_positives_per_review"] == "1.0"
    assert by_mode["lora_rag"]["status"] == "scored"
    assert by_mode["base"]["mean_actionability_0_2"] == "2.0"
    paired = analysis.read_csv(tmp_path / "paired_issue_quality_differences.csv")
    row = next(r for r in paired if r["reviewer"] == "thockin" and r["mode_a"] == "base"
               and r["mode_b"] == "base_rag" and r["metric"] == "precision")
    assert row["paired_queries"] == "1"
    action = next(r for r in paired if r["reviewer"] == "thockin" and r["mode_a"] == "base"
                  and r["mode_b"] == "base_rag" and r["metric"] == "mean_actionability_0_2")
    assert action["paired_queries"] == "1"


def test_blank_human_forms_remain_pending(tmp_path):
    (tmp_path / "blind_codebook_private.json").write_text(json.dumps({}), encoding="utf-8")
    write_rows(tmp_path / "finding_adjudication_template.csv", ["case_id"], [])
    write_rows(tmp_path / "reference_issue_template.csv", ["case_id"], [])
    result = analysis.analyze(tmp_path)
    assert result["status"] == "pending_human_adjudication"
    assert result["query_mode_groups_scored"] == 0


def test_incomplete_labels_block_all_scoring_without_unblinding(tmp_path):
    (tmp_path / "blind_codebook_private.json").write_text("{}", encoding="utf-8")
    write_rows(tmp_path / "finding_adjudication_template.csv",
               ["case_id", "blind_condition", "validity"],
               [{"case_id": "case_x", "blind_condition": "A", "validity": "valid"}])
    write_rows(tmp_path / "reference_issue_template.csv",
               ["case_id", "reference_set_complete_yes_no_unclear"],
               [{"case_id": "case_x", "reference_set_complete_yes_no_unclear": "yes"}])
    result = analysis.analyze(tmp_path)
    assert result["query_mode_groups_scored"] == 0
    assert result["annotation_validation_errors"] > 0
    pending = analysis.read_csv(tmp_path / "issue_metrics_by_case.csv")
    assert all("mode" not in row and "reviewer" not in row for row in pending)
