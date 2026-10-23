"""Plot valid recorded runtime and retrieval measurements, never judge scores."""
import csv
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = ROOT / "evaluations" / "issue_quality" / "issue_quality_20261020_01"
SOURCE = ROOT / "evaluations" / "finalization" / "main_eval_50_examples_20261019_01"


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main(out):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 150})
    modes = ["base", "base_rag", "lora", "lora_rag"]
    colors = ["#4477AA", "#66CCEE", "#228833", "#CCBB44"]
    rows = read_rows(SOURCE / "performance_summary_by_reviewer_mode.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True, constrained_layout=True)
    x = np.arange(len(modes))
    for ax, reviewer in zip(axes, ("thockin", "ezyang")):
        values = [float(next(r["mean_latency_s"] for r in rows
                             if r["reviewer"] == reviewer and r["mode"] == mode))
                  for mode in modes]
        ax.bar(x, values, color=colors, edgecolor="#333333", linewidth=0.5)
        ax.set_xticks(x, modes, rotation=18, ha="right")
        ax.set_title(reviewer)
        ax.set_ylabel("Mean client latency (seconds)")
    fig.suptitle("Observed generation latency by mode")
    fig.text(0.5, -0.015, "Runtime measurement only; not a code-review quality score.",
             ha="center", color="#555555")
    fig.savefig(out / "observed_latency_by_mode.png", bbox_inches="tight")
    plt.close(fig)

    retrieval = read_rows(SOURCE / "retrieval_summary.csv")
    retrieval = [r for r in retrieval if r["reviewer"] in ("thockin", "ezyang")]
    labels = [f"{r['reviewer']}\n{r['mode']}" for r in retrieval]
    coverage = [float(r["coverage_rate"]) * 100 for r in retrieval]
    counts = [float(r["mean_evidence_count"]) for r in retrieval]
    fig, ax1 = plt.subplots(figsize=(9, 4.8), constrained_layout=True)
    x = np.arange(len(labels))
    bars = ax1.bar(x, coverage, color="#4477AA", alpha=0.85, label="Coverage")
    ax1.set_ylim(0, 110); ax1.set_ylabel("Queries with evidence (%)")
    ax1.set_xticks(x, labels)
    ax2 = ax1.twinx()
    ax2.plot(x, counts, color="#CC6677", marker="o", linewidth=2,
             label="Mean evidence count")
    ax2.set_ylim(0, 3.4); ax2.set_ylabel("Mean evidence per query")
    ax1.set_title("Observed retrieval coverage and evidence count")
    handles = [bars, ax2.lines[0]]
    ax1.legend(handles, ["Queries with evidence", "Mean evidence count"],
               frameon=False, loc="lower right")
    fig.savefig(out / "retrieval_coverage.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    main(args.bundle)
