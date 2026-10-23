"""Derive a deterministic, mode-blinded 16-query human pilot from the full packet."""
import csv
import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "evaluations" / "inference" / "main_eval_50_examples_20261019_01"
DEFAULT_DIR = ROOT / "evaluations" / "issue_quality" / "issue_quality_20261020_01"
PER_REVIEWER = 8


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def save_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main(out):
    names = ["pilot_finding_adjudication_template.csv",
             "pilot_reference_issue_template.csv", "pilot_codebook_private.json",
             "pilot_selection_private.json"]
    existing = [n for n in names if (out / n).exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite pilot files: {existing}")
    all_selected = json.loads((SOURCE / "selected_query_manifest.json").read_text(encoding="utf-8"))["selection"]["selected_queries"]
    codebook = json.loads((out / "blind_codebook_private.json").read_text(encoding="utf-8"))
    selected_cases, selected_ids = [], {}
    for reviewer in ("thockin", "ezyang"):
        reviewer_rows = [r for r in all_selected if r["reviewer"] == reviewer]
        if len(reviewer_rows) != 25:
            raise ValueError(f"Expected 25 selected queries for {reviewer}")
        picked = [reviewer_rows[(i * len(reviewer_rows)) // PER_REVIEWER]
                  for i in range(PER_REVIEWER)]
        selected_ids[reviewer] = [r["query_id"] for r in picked]
        picked_set = set(selected_ids[reviewer])
        for case_id, labels in codebook.items():
            any_label = next(iter(labels.values()))
            if any_label["reviewer"] == reviewer and any_label["query_id"] in picked_set:
                selected_cases.append(case_id)
    if len(selected_cases) != 2 * PER_REVIEWER:
        raise ValueError("Pilot selection did not resolve to 16 unique cases")
    pilot_codebook = {case: codebook[case] for case in selected_cases}
    finding_fields, finding_rows = load_csv(out / "finding_adjudication_template.csv")
    ref_fields, ref_rows = load_csv(out / "reference_issue_template.csv")
    case_set = set(selected_cases)
    save_csv(out / names[0], finding_fields, [r for r in finding_rows if r["case_id"] in case_set])
    save_csv(out / names[1], ref_fields, [r for r in ref_rows if r["case_id"] in case_set])
    (out / names[2]).write_text(json.dumps(pilot_codebook, indent=2), encoding="utf-8")
    (out / names[3]).write_text(json.dumps({
        "selection_seed": 20261020,
        "method": "For each reviewer, select 8 evenly spaced positions floor(i*25/8), i=0..7, from the existing 25-query selected manifest order.",
        "queries_per_reviewer": PER_REVIEWER,
        "total_queries": len(selected_cases),
        "candidate_outputs": len(selected_cases) * 4,
        "query_ids_by_reviewer": selected_ids,
        "case_ids": selected_cases,
        "private": True,
    }, indent=2), encoding="utf-8")
    manifest_path = out / "packet_manifest.json"
    packet_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    packet_manifest["pilot_sample"] = {
        "queries_per_reviewer": PER_REVIEWER, "total_queries": len(selected_cases),
        "candidate_outputs": len(selected_cases) * 4,
        "selection_seed": 20261020,
        "method": "Evenly spaced subset of existing selected manifest order; floor(i*25/8), i=0..7, per reviewer.",
        "pr_ids_are_distinct": True,
    }
    packet_manifest["sensitive_files"] = sorted(set(packet_manifest.get("sensitive_files", []))
        | {"pilot_codebook_private.json", "pilot_selection_private.json"})
    manifest_path.write_text(json.dumps(packet_manifest, indent=2), encoding="utf-8")
    print(json.dumps({"queries": len(selected_cases), "outputs": len(selected_cases)*4,
                      "queries_per_reviewer": PER_REVIEWER, "output": str(out)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    main(args.bundle)
