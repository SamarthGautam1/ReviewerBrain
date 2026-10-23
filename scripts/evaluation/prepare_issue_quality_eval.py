"""Create a reproducible, mode-blinded issue-adjudication packet from the 2026 run."""
import csv
import argparse
import hashlib
import json
import random
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "evaluations" / "inference" / "main_eval_50_examples_20261019_01"
OUT_ROOT = ROOT / "evaluations" / "issue_quality"
DEFAULT_TAG = "issue_quality_20261020_01"
MODES = ("base", "base_rag", "lora", "lora_rag")
SEED = 20261020

FINDING_FIELDS = [
    "case_id", "blind_condition", "file_path", "pr_context", "diff_hunk",
    "generated_review", "finding_index", "finding_text", "location_path",
    "location_line_or_symbol", "validity", "reference_issue_id",
    "reference_evidence", "severity", "severity_rationale", "duplicate_of",
    "partial_correctness_notes", "false_positive_check", "actionability_0_2",
    "localization_0_2", "adjudication_status", "reviewer_notes",
]
REFERENCE_FIELDS = [
    "case_id", "reference_set_complete_yes_no_unclear", "reference_issue_id",
    "label_status", "issue_description", "location_path", "location_line_or_symbol",
    "severity", "evidence_source", "evidence_quote_or_link", "verification_notes",
]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_packet(out):
    generated_names = {"finding_adjudication_template.csv", "reference_issue_template.csv",
                       "blind_codebook_private.json", "selection_manifest_private.json",
                       "packet_manifest.json"}
    existing = generated_names.intersection(p.name for p in out.iterdir()) if out.exists() else set()
    if existing:
        raise FileExistsError(f"Refusing to overwrite packet files in {out}: {sorted(existing)}")
    selection = read_json(SOURCE / "selected_query_manifest.json")["selection"]
    selected = {str(r["query_id"]): r for r in selection["selected_queries"]}
    held = {}
    with (ROOT / "evaluations" / "heldout" / "eval_heldout_queries.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                held[str(row["query_id"])] = row
    clean_cache = {}
    for record in selected.values():
        p = ROOT / record["clean_dataset_path"]
        if p not in clean_cache:
            clean_cache[p] = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

    by_query = {}
    for mode in MODES:
        path = SOURCE / mode / "generations.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                by_query.setdefault(str(row["query_id"]), {})[mode] = row
    expected = {str(q) for q in read_json(SOURCE / "manifest.json")["sample"]["query_ids"]}
    if set(by_query) != expected or any(set(rows) != set(MODES) for rows in by_query.values()):
        raise ValueError("Source run does not contain exact 50-query/four-mode coverage")

    rng = random.Random(SEED)
    finding_rows, reference_rows, codebook = [], [], {}
    public_cases = []
    for qid in sorted(expected):
        query_rows = by_query[qid]
        select = selected[qid]
        source = held[qid]
        if any(r.get("pr_number") != select["pr_number"] for r in query_rows.values()):
            raise ValueError(f"PR join mismatch for {qid}")
        pr = clean_cache[ROOT / select["clean_dataset_path"]][int(select["clean_dataset_row"])]
        if int(pr["pr_number"]) != int(select["pr_number"]):
            raise ValueError(f"cleaned-data join mismatch for {qid}")
        case_id = hashlib.sha256(("issue-quality-20261020-01:" + qid).encode()).hexdigest()[:16]
        blind_modes = list(MODES)
        rng.shuffle(blind_modes)
        codebook[case_id] = {chr(65+i): {"query_id": qid, "reviewer": pr["reviewer"],
                                        "pr_number": pr["pr_number"], "mode": mode}
                             for i, mode in enumerate(blind_modes)}
        public_cases.append({"case_id": case_id, "blind_conditions": ["A", "B", "C", "D"]})
        for condition, hidden in codebook[case_id].items():
            mode = hidden["mode"]
            record = query_rows[mode]
            # Use the exact common user context/diff presented to the base
            # model; this avoids exposing RAG examples or unprompted code.
            prompt = query_rows[qid]["base"]["messages"][-1]["content"]
            match = re.search(
                r"File:\s*(.*?)\r?\n(.*?)\r?\nCode change \(diff hunk\):\s*```diff\r?\n(.*?)\r?\n```",
                prompt, flags=re.DOTALL)
            if not match:
                raise ValueError(f"Could not recover exact baseline prompt context for {qid}")
            prompt_file, context, diff = match.groups()
            finding_rows.append({
                "case_id": case_id, "blind_condition": condition,
                "file_path": prompt_file or pr.get("file") or source.get("file") or "",
                "pr_context": context, "diff_hunk": diff,
                "generated_review": record.get("generated_comment") or "",
                "finding_index": "", "finding_text": "", "location_path": "",
                "location_line_or_symbol": "", "validity": "",
                "reference_issue_id": "", "reference_evidence": "",
                "severity": "", "severity_rationale": "", "duplicate_of": "",
                "partial_correctness_notes": "", "false_positive_check": "",
                "actionability_0_2": "", "localization_0_2": "",
                "adjudication_status": "", "reviewer_notes": "",
            })
            if condition == "A":
                reference_rows.append({
                    "case_id": case_id, "reference_set_complete_yes_no_unclear": "",
                    "reference_issue_id": "", "label_status": "", "issue_description": "",
                    "location_path": "", "location_line_or_symbol": "",
                    "severity": "", "evidence_source": "historical_review_comment",
                    "evidence_quote_or_link": str(source.get("query_review_comment") or ""),
                    "verification_notes": "Historical comment is a partial, unverified lead; assess independently.",
                })

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "finding_adjudication_template.csv", FINDING_FIELDS, finding_rows)
    write_csv(out / "reference_issue_template.csv", REFERENCE_FIELDS, reference_rows)
    (out / "blind_codebook_private.json").write_text(json.dumps(codebook, indent=2), encoding="utf-8")
    (out / "selection_manifest_private.json").write_text(json.dumps({
        "source_run": "main_eval_50_examples_20261019_01", "seed": SEED,
        "selection": public_cases,
        "note": "Private mapping; never distribute with annotation packet.",
    }, indent=2), encoding="utf-8")
    input_rels = [
        "evaluations/inference/main_eval_50_examples_20261019_01/manifest.json",
        "evaluations/inference/main_eval_50_examples_20261019_01/selected_query_manifest.json",
        "evaluations/heldout/eval_heldout_queries.jsonl",
    ] + [f"evaluations/inference/main_eval_50_examples_20261019_01/{mode}/generations.jsonl"
         for mode in MODES]
    input_rels += [str(path.relative_to(ROOT)).replace("\\", "/")
                   for path in sorted({ROOT / row["clean_dataset_path"] for row in selected.values()})]
    hashes = {}
    for rel in input_rels:
        hashes[rel] = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
    (out / "packet_manifest.json").write_text(json.dumps({
        "tag": out.name, "source_run": "main_eval_50_examples_20261019_01",
        "selection_seed": SEED, "query_count": len(expected),
        "outputs": len(finding_rows), "reviewers_hidden": True,
        "modes_blinded_per_query": True, "input_sha256": hashes,
        "sensitive_files": ["blind_codebook_private.json", "selection_manifest_private.json"],
    }, indent=2), encoding="utf-8")
    return len(expected), len(finding_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=DEFAULT_TAG,
                        help="new output directory name under evaluations/issue_quality")
    args = parser.parse_args()
    q, n = build_packet(OUT_ROOT / args.tag)
    print(json.dumps({"queries": q, "blinded_candidates": n,
                      "output": str(OUT_ROOT / args.tag)}, indent=2))
