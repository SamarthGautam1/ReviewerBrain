"""Scoring helpers for adjudicated, issue-level review findings.

No text similarity or model judge is used here. Every match and reference-set
completeness decision must be made by a human adjudicator.
"""
from collections import Counter


SEVERITY_WEIGHTS = {"critical": 4, "high": 3, "medium": 2, "low": 1}


def score_query(reference_issues, findings, *, reference_set_complete):
    """Score one query once its reference set and candidate findings are adjudicated.

    ``reference_issues`` rows need ``reference_issue_id``, ``status`` and
    ``severity``. Findings need ``status`` (valid/invalid/partial/duplicate/
    ambiguous), ``reference_issue_id`` and optional ``duplicate_of``.
    Incomplete/unverified reference inventories return a pending result.
    """
    if reference_set_complete is not True:
        return {"status": "pending_reference_set", "tp": None, "fp": None,
                "fn": None, "precision": None, "recall": None, "f1": None,
                "severity_weighted_recall": None}

    refs = {}
    for issue in reference_issues:
        issue_id = str(issue.get("reference_issue_id", "")).strip()
        if not issue_id or issue_id in refs:
            raise ValueError("reference issue IDs must be nonempty and unique per query")
        if issue.get("status") != "verified":
            return {"status": "pending_unverified_reference", "tp": None,
                    "fp": None, "fn": None, "precision": None,
                    "recall": None, "f1": None,
                    "severity_weighted_recall": None}
        severity = str(issue.get("severity", "")).lower()
        if severity not in SEVERITY_WEIGHTS:
            raise ValueError(f"unsupported or missing reference severity: {severity!r}")
        refs[issue_id] = severity

    counts = Counter()
    fully_detected, possibly_detected = set(), set()
    adjudicated_findings = 0
    for finding in findings:
        status = str(finding.get("status", "")).lower()
        if status not in {"valid", "invalid", "partial", "duplicate", "ambiguous", "no_finding"}:
            return {"status": "pending_findings", "tp": None, "fp": None,
                    "fn": None, "precision": None, "recall": None, "f1": None,
                    "severity_weighted_recall": None}
        if status == "no_finding":
            continue
        adjudicated_findings += 1
        ref_id = str(finding.get("reference_issue_id", "")).strip()
        if status in {"valid", "partial", "ambiguous"} and ref_id not in refs:
            raise ValueError(f"finding match {ref_id!r} has no verified reference issue")
        if status == "valid":
            if ref_id in fully_detected:
                counts["duplicate"] += 1
            else:
                counts["tp"] += 1
            fully_detected.add(ref_id)
            possibly_detected.add(ref_id)
        elif status == "partial":
            counts["partial"] += 1
            possibly_detected.add(ref_id)
        elif status == "ambiguous":
            counts["ambiguous"] += 1
            possibly_detected.add(ref_id)
        elif status == "invalid":
            counts["fp"] += 1
        elif status == "duplicate":
            counts["duplicate"] += 1

    # Duplicate findings never create additional true positives. If a human
    # marked every output as duplicate, they still need to identify its valid
    # canonical finding separately.
    tp, fp = counts["tp"], counts["fp"]
    fn = len(set(refs) - fully_detected)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / len(refs) if refs else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision is not None and recall is not None and precision + recall else 0.0
          if precision == 0 or recall == 0 else None)
    total_weight = sum(SEVERITY_WEIGHTS[s] for s in refs.values())
    weighted = (sum(SEVERITY_WEIGHTS[refs[i]] for i in fully_detected) / total_weight
                if total_weight else None)
    upper_recall = len(possibly_detected) / len(refs) if refs else None
    return {
        "status": "scored", "reference_issue_count": len(refs),
        "adjudicated_finding_count": adjudicated_findings,
        "tp": tp, "fp": fp, "fn": fn, "partial_findings": counts["partial"],
        "ambiguous_findings": counts["ambiguous"], "duplicate_findings": counts["duplicate"],
        "precision": precision, "recall": recall, "f1": f1,
        "recall_ambiguity_lower": recall, "recall_ambiguity_upper": upper_recall,
        "severity_weighted_recall": weighted,
        "false_positives_per_review": fp,
    }


def validate_annotations(reference_rows, finding_rows, *, conditions=("A", "B", "C", "D")):
    """Return blinded validation errors before any metrics are calculated."""
    errors = []

    def issue(case_id, field, message, condition=None):
        row = {"case_id": case_id, "field": field, "message": message}
        if condition is not None:
            row["blind_condition"] = condition
        errors.append(row)

    refs_by_case = {}
    for row in reference_rows:
        refs_by_case.setdefault(str(row.get("case_id", "")), []).append(row)
    findings_by_key = {}
    for row in finding_rows:
        key = (str(row.get("case_id", "")), str(row.get("blind_condition", "")))
        findings_by_key.setdefault(key, []).append(row)

    case_ids = set(refs_by_case)
    if not case_ids:
        issue("", "case_id", "reference inventory is empty")
    verified_ids = {}
    for case_id, rows in refs_by_case.items():
        markers = {str(r.get("reference_set_complete_yes_no_unclear", "")).strip().lower()
                   for r in rows}
        if "" in markers or len(markers) != 1:
            issue(case_id, "reference_set_complete_yes_no_unclear",
                  "completeness must be present and consistent across the case")
            complete = False
        else:
            complete = markers == {"yes"}
            if not complete:
                issue(case_id, "reference_set_complete_yes_no_unclear",
                      "reference inventory is not marked complete")
        ids = []
        none_rows = [r for r in rows if str(r.get("reference_issue_id", "")).strip().upper() == "NONE"]
        for r in rows:
            ref_id = str(r.get("reference_issue_id", "")).strip()
            if not ref_id or ref_id.upper() == "NONE":
                continue
            ids.append(ref_id)
            required = {
                "label_status": "verified", "issue_description": None,
                "severity": {"critical", "high", "medium", "low"},
                "severity_rationale": None, "evidence_source": None,
                "evidence_quote_or_link": None, "verification_notes": None,
            }
            for field, expected in required.items():
                value = str(r.get(field, "")).strip()
                valid = value.lower() == expected if isinstance(expected, str) else bool(value) if expected is None else value.lower() in expected
                if not valid:
                    issue(case_id, field, f"reference issue {ref_id} needs verified {field}")
            if not (str(r.get("location_path", "")).strip() or
                    str(r.get("location_line_or_symbol", "")).strip()):
                issue(case_id, "location_path", f"reference issue {ref_id} needs a location or explicit rationale")
        if none_rows and (len(none_rows) != 1 or ids or len(rows) != 1):
            issue(case_id, "reference_issue_id", "NONE must be the only reference row for an empty inventory")
        if complete and not ids and not none_rows:
            issue(case_id, "reference_issue_id", "complete empty inventory must explicitly use NONE")
        if len(ids) != len(set(ids)):
            issue(case_id, "reference_issue_id", "reference issue IDs must be unique within case")
        verified_ids[case_id] = set(ids) if complete else set()

    for case_id in case_ids:
        for condition in conditions:
            rows = findings_by_key.get((case_id, condition), [])
            if not rows:
                issue(case_id, "blind_condition", "candidate review is missing", condition)
                continue
            indices = [str(r.get("finding_index", "")).strip() for r in rows]
            if any(not idx for idx in indices) or len(indices) != len(set(indices)):
                issue(case_id, "finding_index", "finding indices must be present and unique per output", condition)
            statuses = [str(r.get("validity", "")).strip().lower() for r in rows]
            if "no_finding" in statuses and (len(rows) != 1 or statuses != ["no_finding"]):
                issue(case_id, "validity", "no_finding must be the only row for an output", condition)
            for r, status in zip(rows, statuses):
                if status not in {"valid", "invalid", "partial", "ambiguous", "duplicate", "no_finding"}:
                    issue(case_id, "validity", "validity is missing or unsupported", condition)
                    continue
                if str(r.get("adjudication_status", "")).strip().lower() != "complete":
                    issue(case_id, "adjudication_status", "candidate review is not fully adjudicated", condition)
                if status == "no_finding":
                    continue
                for field in ("finding_text", "reference_evidence", "severity_rationale"):
                    if not str(r.get(field, "")).strip():
                        issue(case_id, field, f"{status} finding requires {field}", condition)
                if str(r.get("severity", "")).strip().lower() not in {"critical", "high", "medium", "low", "none", "unclear"}:
                    issue(case_id, "severity", "severity is missing or unsupported", condition)
                for field in ("actionability_0_2", "localization_0_2"):
                    try:
                        value = float(r.get(field, ""))
                    except (TypeError, ValueError):
                        value = -1
                    if value not in (0, 1, 2):
                        issue(case_id, field, "score must be 0, 1, or 2", condition)
                if status in {"valid", "partial", "ambiguous"}:
                    ref_id = str(r.get("reference_issue_id", "")).strip()
                    if not ref_id or ref_id not in verified_ids.get(case_id, set()):
                        issue(case_id, "reference_issue_id", "finding must link to a verified reference issue", condition)
                if status == "invalid" and str(r.get("false_positive_check", "")).strip().lower() != "verified":
                    issue(case_id, "false_positive_check", "false positive requires independent verification", condition)
                if status == "duplicate" and not str(r.get("duplicate_of", "")).strip():
                    issue(case_id, "duplicate_of", "duplicate must point to its canonical finding index", condition)
            by_index = {str(r.get("finding_index", "")).strip(): r for r in rows}
            for r in rows:
                if str(r.get("validity", "")).strip().lower() == "duplicate":
                    target = str(r.get("duplicate_of", "")).strip()
                    if target not in by_index or target == str(r.get("finding_index", "")).strip():
                        issue(case_id, "duplicate_of", "duplicate target must be another finding in this output", condition)

    unexpected = set(findings_by_key) - {(case, condition) for case in case_ids for condition in conditions}
    for case_id, condition in sorted(unexpected):
        issue(case_id, "blind_condition", "unexpected annotation case/condition", condition)
    return errors
