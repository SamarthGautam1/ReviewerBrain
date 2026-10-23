"""Create an isolated working folder for the already selected blinded pilot."""
import csv
import hashlib
import json
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "evaluations" / "issue_quality" / "issue_quality_20261020_01"
OUT = ROOT / "evaluations" / "issue_quality" / "pilot_annotation_20261020_01"

REFERENCE_FIELDS = [
    "case_id", "file_path", "pr_context", "diff_hunk",
    "reference_set_complete_yes_no_unclear", "reference_issue_id", "label_status",
    "issue_description", "location_path", "location_line_or_symbol", "severity",
    "severity_rationale", "evidence_source", "evidence_quote_or_link", "verification_notes",
]
LEAD_FIELDS = ["case_id", "evidence_source", "historical_comment_unverified",
               "use_limitation"]


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def write_csv(path, fields, records):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    generated_names = {"pilot_finding_adjudication_template.csv",
                       "pilot_reference_issue_template.csv",
                       "historical_reference_leads_unverified.csv",
                       "pilot_codebook_private.json", "pilot_selection_private.json",
                       "pilot_manifest.json"}
    existing = generated_names.intersection(p.name for p in OUT.iterdir()) if OUT.exists() else set()
    if existing:
        raise FileExistsError(f"Refusing to overwrite annotation files in {OUT}: {sorted(existing)}")
    _, candidates = rows(SOURCE / "pilot_finding_adjudication_template.csv")
    _, old_references = rows(SOURCE / "pilot_reference_issue_template.csv")
    by_case = {}
    for candidate in candidates:
        by_case.setdefault(candidate["case_id"], candidate)
    leads = []
    references = []
    for row in old_references:
        case = row["case_id"]
        if case not in by_case:
            raise ValueError("Reference case does not join to blinded candidate packet")
        candidate = by_case[case]
        references.append({
            "case_id": case, "file_path": candidate["file_path"],
            "pr_context": candidate["pr_context"], "diff_hunk": candidate["diff_hunk"],
            "reference_set_complete_yes_no_unclear": "", "reference_issue_id": "",
            "label_status": "", "issue_description": "", "location_path": "",
            "location_line_or_symbol": "", "severity": "", "severity_rationale": "",
            "evidence_source": "", "evidence_quote_or_link": "", "verification_notes": "",
        })
        if row.get("evidence_quote_or_link", "").strip():
            leads.append({"case_id": case, "evidence_source": "historical_review_comment",
                          "historical_comment_unverified": row["evidence_quote_or_link"],
                          "use_limitation": "Unverified, non-exhaustive lead. Consult only after the independent reference inventory is locked."})
    if len(by_case) != 16 or len(candidates) != 64 or len(references) != 16:
        raise ValueError("Expected the fixed 16-query/64-output balanced pilot")
    if any(len([r for r in candidates if r["case_id"] == case]) != 4 for case in by_case):
        raise ValueError("Each pilot case must have exactly four blinded candidates")
    private_selection = json.loads((SOURCE / "pilot_selection_private.json").read_text(encoding="utf-8"))
    ids_by_reviewer = private_selection.get("query_ids_by_reviewer", {})
    if {key: len(value) for key, value in ids_by_reviewer.items()} != {"thockin": 8, "ezyang": 8}:
        raise ValueError("Private selection does not contain eight queries per reviewer")
    if len(set(ids_by_reviewer["thockin"] + ids_by_reviewer["ezyang"])) != 16:
        raise ValueError("Pilot query IDs are not distinct")
    private_codebook = json.loads((SOURCE / "pilot_codebook_private.json").read_text(encoding="utf-8"))
    if len(private_codebook) != 16 or any(len({x["mode"] for x in labels.values()}) != 4
                                          for labels in private_codebook.values()):
        raise ValueError("Pilot codebook does not map four unique modes per case")
    mapped_cases = [next(iter(labels.values())) for labels in private_codebook.values()]
    for reviewer in ("thockin", "ezyang"):
        reviewer_rows = [row for row in mapped_cases if row["reviewer"] == reviewer]
        if len(reviewer_rows) != 8 or len({row["pr_number"] for row in reviewer_rows}) != 8:
            raise ValueError("Pilot must contain eight distinct PRs for each reviewer")

    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SOURCE / "pilot_finding_adjudication_template.csv",
                    OUT / "pilot_finding_adjudication_template.csv")
    write_csv(OUT / "pilot_reference_issue_template.csv", REFERENCE_FIELDS, references)
    write_csv(OUT / "historical_reference_leads_unverified.csv", LEAD_FIELDS, leads)
    for name in ("pilot_codebook_private.json", "pilot_selection_private.json"):
        shutil.copyfile(SOURCE / name, OUT / name)

    packet = json.loads((SOURCE / "packet_manifest.json").read_text(encoding="utf-8"))
    manifest = {
        "tag": OUT.name, "source_packet": SOURCE.name,
        "query_count": 16, "queries_per_reviewer": 8,
        "distinct_pr_count": 16, "candidate_review_count": len(candidates),
        "conditions_per_query": 4,
        "selection_seed": packet["pilot_sample"]["selection_seed"],
        "selection_method": packet["pilot_sample"]["method"],
        "source_hashes_sha256": {
            "pilot_finding_adjudication_template.csv": sha(SOURCE / "pilot_finding_adjudication_template.csv"),
            "pilot_reference_issue_template.csv": sha(SOURCE / "pilot_reference_issue_template.csv"),
            "packet_manifest.json": sha(SOURCE / "packet_manifest.json"),
        },
        "private_files_gitignored": ["pilot_codebook_private.json", "pilot_selection_private.json"],
        "status": "prepared_pending_human_adjudication",
    }
    (OUT / "pilot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(prepare(), indent=2))
