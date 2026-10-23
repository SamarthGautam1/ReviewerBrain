"""Score completed human issue adjudications; never infers labels from text."""
import argparse
import csv
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from reviewerbrain.evaluation.issue_quality import score_query, validate_annotations  # noqa: E402


DEFAULT_DIR = ROOT / "evaluations" / "issue_quality" / "issue_quality_20261020_01"
MODES = ("base", "base_rag", "lora", "lora_rag")
REVIEWERS = ("thockin", "ezyang")
SEED = 20261020
METRIC_FIELDS = ["reviewer", "mode", "status", "queries", "reference_issues",
                 "adjudicated_findings", "tp", "fp", "fn", "precision", "recall",
                 "f1", "recall_ambiguity_lower", "recall_ambiguity_upper",
                 "severity_weighted_recall", "false_positives_per_review",
                 "mean_actionability_0_2", "actionability_findings",
                 "mean_localization_0_2", "localization_findings",
                 "partial_findings", "ambiguous_findings", "duplicate_findings"]
PAIR_FIELDS = ["reviewer", "mode_a", "mode_b", "paired_queries", "metric",
               "mean_difference_b_minus_a", "bootstrap_95_low", "bootstrap_95_high",
               "paired_dz", "seed", "status"]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def number(value):
    if value is None or value == "":
        return None
    return float(value)


def paired_bootstrap(values, seed=SEED, reps=10000):
    if not values:
        return None, None, None, None
    diffs = [b - a for a, b in values]
    mean = statistics.mean(diffs)
    sd = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
    dz = mean / sd if sd else (0.0 if mean == 0 else None)
    rng = random.Random(seed)
    n = len(diffs)
    samples = sorted(statistics.mean(diffs[rng.randrange(n)] for _ in range(n))
                     for _ in range(reps))
    return mean, samples[int(0.025 * reps)], samples[min(reps - 1, int(0.975 * reps))], dz


def analyze(bundle, *, pilot=False):
    prefix = "pilot_" if pilot else ""
    findings_name = "pilot_finding_adjudication_template.csv" if pilot else "finding_adjudication_template.csv"
    refs_name = "pilot_reference_issue_template.csv" if pilot else "reference_issue_template.csv"
    codebook_name = "pilot_codebook_private.json" if pilot else "blind_codebook_private.json"
    findings = read_csv(bundle / findings_name)
    refs = read_csv(bundle / refs_name)
    validation_errors = validate_annotations(refs, findings)
    case_groups = sorted({(str(r.get("case_id", "")), str(r.get("blind_condition", "")))
                          for r in findings})
    validation_report = {"status": "passed" if not validation_errors else "incomplete_or_invalid",
                         "errors": validation_errors, "error_count": len(validation_errors),
                         "case_count": len({str(r.get("case_id", "")) for r in refs}),
                         "candidate_review_groups": len(case_groups)}
    (bundle / f"{prefix}annotation_validation_report.json").write_text(
        json.dumps(validation_report, indent=2), encoding="utf-8")
    if validation_errors:
        pending = {"status": "pending_human_adjudication", "query_mode_groups_scored": 0,
                   "query_mode_groups_total": len(case_groups),
                   "annotation_validation_errors": len(validation_errors),
                   "scored_metrics_use_human_annotations_only": True,
                   "human_adjudication_required": True,
                   "failed_automated_judge_used": False,
                   "paired_bootstrap_seed": SEED, "bootstrap_replicates": 10000}
        (bundle / f"{prefix}analysis_status.json").write_text(json.dumps(pending, indent=2), encoding="utf-8")
        case_rows = [{"case_id": case_id, "blind_condition": condition,
                      "status": "pending_annotation_validation"}
                     for case_id, condition in case_groups]
        write_csv(bundle / f"{prefix}issue_metrics_by_case.csv",
                  ["case_id", "blind_condition", "status"], case_rows)
        write_csv(bundle / f"{prefix}issue_metrics_by_reviewer_mode.csv", METRIC_FIELDS, [])
        write_csv(bundle / f"{prefix}paired_issue_quality_differences.csv", PAIR_FIELDS, [])
        return pending
    codebook = json.loads((bundle / codebook_name).read_text(encoding="utf-8"))
    case_condition = {}
    condition_by_case_mode = {}
    for case_id, labels in codebook.items():
        for condition, hidden in labels.items():
            case_condition[(case_id, condition)] = hidden
            condition_by_case_mode[(case_id, hidden["mode"])] = condition
    findings_by = defaultdict(list)
    refs_by = defaultdict(list)
    complete_markers = defaultdict(set)
    for row in findings:
        findings_by[(row["case_id"], row["blind_condition"])].append(row)
    for row in refs:
        key = row["case_id"]
        marker = row.get("reference_set_complete_yes_no_unclear", "").lower()
        if marker:
            complete_markers[key].add(marker)
        issue_id = row.get("reference_issue_id", "").strip()
        if issue_id and issue_id.upper() != "NONE":
            refs_by[key].append({"reference_issue_id": issue_id,
                                 "status": row.get("label_status", ""),
                                 "severity": row.get("severity", "").lower()})

    scored = {}
    case_rows = []
    for (case_id, condition), hidden in case_condition.items():
        cand_rows = findings_by[(case_id, condition)]
        fully_annotated = bool(cand_rows) and all(
            r.get("validity", "").lower() in {"valid", "invalid", "partial", "duplicate", "ambiguous", "no_finding"}
            and r.get("adjudication_status", "").lower() == "complete"
            and (r.get("validity", "").lower() != "invalid"
                 or r.get("false_positive_check", "").lower() == "verified")
            for r in cand_rows)
        references = refs_by[case_id]
        score_rows = [{**r, "status": r.get("validity", "").lower()} for r in cand_rows]
        ref_complete = complete_markers.get(case_id) == {"yes"}
        result = score_query(references, score_rows,
                             reference_set_complete=(ref_complete and fully_annotated))
        for key, source_field in (("actionability", "actionability_0_2"),
                                  ("localization", "localization_0_2")):
            values = [number(r.get(source_field)) for r in cand_rows
                      if number(r.get(source_field)) is not None]
            if any(v < 0 or v > 2 for v in values):
                raise ValueError(f"{source_field} values must be between 0 and 2")
            result[f"mean_{key}_0_2"] = statistics.mean(values) if values else None
            result[f"{key}_scored_findings"] = len(values)
        result.update({"case_id": case_id, "blind_condition": condition,
                       "reviewer": hidden["reviewer"], "mode": hidden["mode"]})
        scored[(case_id, hidden["mode"])] = result
        case_rows.append(result)

    aggregate_rows = []
    metric_by_pair = {}
    for reviewer in REVIEWERS:
        for mode in MODES:
            rows = [r for r in case_rows if r["reviewer"] == reviewer and r["mode"] == mode]
            ok = [r for r in rows if r["status"] == "scored"]
            all_scored = len(ok) == len(rows) and bool(rows)
            def summed(field):
                return sum((r.get(field) or 0) for r in ok) if all_scored else None
            tp, fp, fn = summed("tp"), summed("fp"), summed("fn")
            precision = tp / (tp + fp) if all_scored and tp + fp else (0.0 if all_scored else None)
            recall = tp / (tp + fn) if all_scored and tp + fn else None
            f1 = (2*precision*recall/(precision+recall) if precision is not None and recall is not None and precision+recall else 0.0 if precision == 0 or recall == 0 else None)
            weighted = (statistics.mean(r["severity_weighted_recall"] for r in ok)
                        if all_scored and ok and all(r["severity_weighted_recall"] is not None for r in ok) else None)
            completed_candidate_rows = [row for r in rows if r["status"] == "scored"
                                        for row in findings_by[(r["case_id"], condition_by_case_mode[(r["case_id"], mode)])]]
            actionability = [number(r.get("actionability_0_2")) for r in completed_candidate_rows
                             if number(r.get("actionability_0_2")) is not None]
            localization = [number(r.get("localization_0_2")) for r in completed_candidate_rows
                            if number(r.get("localization_0_2")) is not None]
            row = {"reviewer": reviewer, "mode": mode,
                   "status": "scored" if all_scored else "pending_adjudication",
                   "queries": len(ok) if all_scored else 0,
                   "reference_issues": summed("reference_issue_count"),
                   "adjudicated_findings": summed("adjudicated_finding_count"),
                   "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
                   "f1": f1, "recall_ambiguity_lower": recall,
                   "recall_ambiguity_upper": (statistics.mean(r["recall_ambiguity_upper"] for r in ok) if all_scored else None),
                   "severity_weighted_recall": weighted,
                   "false_positives_per_review": (fp / (len(ok) or 1) if all_scored else None),
                   "mean_actionability_0_2": (sum(r["mean_actionability_0_2"] * r["actionability_scored_findings"] for r in ok if r["mean_actionability_0_2"] is not None) / sum(r["actionability_scored_findings"] for r in ok) if all_scored and actionability else None),
                   "actionability_findings": len(actionability) if all_scored else 0,
                   "mean_localization_0_2": (sum(r["mean_localization_0_2"] * r["localization_scored_findings"] for r in ok if r["mean_localization_0_2"] is not None) / sum(r["localization_scored_findings"] for r in ok) if all_scored and localization else None),
                   "localization_findings": len(localization) if all_scored else 0,
                   "partial_findings": summed("partial_findings"),
                   "ambiguous_findings": summed("ambiguous_findings"),
                   "duplicate_findings": summed("duplicate_findings")}
            aggregate_rows.append(row)
            metric_by_pair[(reviewer, mode)] = {r["case_id"]: r for r in rows}

    paired_rows = []
    for reviewer in REVIEWERS:
        for i, mode_a in enumerate(MODES):
            for mode_b in MODES[i+1:]:
                a = metric_by_pair[(reviewer, mode_a)]
                b = metric_by_pair[(reviewer, mode_b)]
                for metric in ("precision", "recall", "f1", "severity_weighted_recall",
                               "false_positives_per_review", "mean_actionability_0_2",
                               "mean_localization_0_2"):
                    pairs = [(a[q].get(metric), b[q].get(metric)) for q in sorted(a.keys() & b.keys())
                             if a[q]["status"] == b[q]["status"] == "scored"
                             and a[q].get(metric) is not None and b[q].get(metric) is not None]
                    mean, low, high, dz = paired_bootstrap(pairs, SEED)
                    paired_rows.append({"reviewer": reviewer, "mode_a": mode_a,
                        "mode_b": mode_b, "paired_queries": len(pairs), "metric": metric,
                        "mean_difference_b_minus_a": mean, "bootstrap_95_low": low,
                        "bootstrap_95_high": high, "paired_dz": dz, "seed": SEED,
                        "status": "scored" if pairs else "pending_adjudication"})
    write_csv(bundle / f"{prefix}issue_metrics_by_reviewer_mode.csv", METRIC_FIELDS, aggregate_rows)
    write_csv(bundle / f"{prefix}paired_issue_quality_differences.csv", PAIR_FIELDS, paired_rows)
    write_csv(bundle / f"{prefix}issue_metrics_by_case.csv",
              ["case_id", "blind_condition", "status", "reference_issue_count", "adjudicated_finding_count", "tp", "fp", "fn", "precision", "recall", "f1", "recall_ambiguity_lower", "recall_ambiguity_upper", "severity_weighted_recall", "false_positives_per_review", "mean_actionability_0_2", "actionability_scored_findings", "mean_localization_0_2", "localization_scored_findings", "partial_findings", "ambiguous_findings", "duplicate_findings"],
              case_rows)
    summary = {"status": "scored" if all(r["status"] == "scored" for r in aggregate_rows) else "pending_human_adjudication",
               "query_mode_groups_scored": sum(r["status"] == "scored" for r in case_rows),
               "query_mode_groups_total": len(case_rows),
               "scored_metrics_use_human_annotations_only": True,
               "human_adjudication_required": True,
               "failed_automated_judge_used": False,
               "paired_bootstrap_seed": SEED, "bootstrap_replicates": 10000}
    (bundle / f"{prefix}analysis_status.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--pilot", action="store_true",
                        help="analyze the 16-query/64-output representative annotation subset")
    args = parser.parse_args()
    print(json.dumps(analyze(args.bundle, pilot=args.pilot), indent=2))
