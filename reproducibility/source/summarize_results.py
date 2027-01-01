import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "reproducibility" / "results"
RUNS = RESULTS / "reproduced_runs.jsonl"
REFERENCE = RESULTS / "published_reference_runs.jsonl"
REPORTS = ROOT / "reproducibility" / "reports"
METHODS = ("VIABO", "qLogNEHVI-ARD", "HEBO-Full")
METRICS = ("HV", "feasHV", "fail", "n_ok", "Pareto", "sec")


def load(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def indexed(rows):
    out = {method: {} for method in METHODS}
    errors = defaultdict(list)
    for row in rows:
        suite, task, method, budget, seed, batch = row["key"]
        key = (suite, task, budget, seed, batch)
        if row.get("status") == "ok":
            out[method][key] = row
        else:
            errors[method].append(row)
    return out, errors


def mean(rows, metric):
    return float(np.mean([row[metric] for row in rows]))


def main():
    reproduced_rows = load(RUNS)
    reference_rows = load(REFERENCE)
    current, errors = indexed(reproduced_rows)
    reference, reference_errors = indexed(reference_rows)
    paired = set.intersection(*(set(current[method]) for method in METHODS))
    ref_paired = set.intersection(*(set(reference[method]) for method in METHODS))
    REPORTS.mkdir(parents=True, exist_ok=True)
    summary = []
    comparison = []
    for method in METHODS:
        matched_rows = [current[method][key] for key in sorted(paired)]
        all_rows = list(current[method].values())
        record = {"Method": method, "matched_runs": len(matched_rows), "successful_runs": len(all_rows), "errors": len(errors[method])}
        record["feasHV"] = mean(matched_rows, "feasHV")
        for metric in ("HV", "fail", "n_ok", "Pareto", "sec"):
            record[metric] = mean(all_rows, metric)
        summary.append(record)
        for label, source, keys in (("Published", reference[method], ref_paired), ("Reproduced", current[method], paired)):
            selected = [source[key] for key in sorted(keys)]
            comparison.append({"Method": method, "Dataset": label, "matched_runs": len(selected), "feasHV": mean(selected, "feasHV"), "fail": mean(list(source.values()), "fail"), "sec": mean(list(source.values()), "sec")})
    fields = ["Method", "matched_runs", "successful_runs", "errors", *METRICS]
    with (REPORTS / "matched_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)
    comparison_fields = ["Method", "Dataset", "matched_runs", "feasHV", "fail", "sec"]
    with (REPORTS / "reproduction_check.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=comparison_fields)
        writer.writeheader()
        writer.writerows(comparison)
    with (REPORTS / "matched_summary.json").open("w", encoding="utf-8") as stream:
        json.dump({"attempts": len(reproduced_rows), "matched_configurations": len(paired), "errors": {method: len(errors[method]) for method in METHODS}, "methods": summary, "published_comparison": comparison}, stream, indent=2)
        stream.write("\n")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    colors = {"Published": "#9aa7b8", "Reproduced": "#2457a7"}
    for ax, metric, title in zip(axes, ("feasHV", "fail", "sec"), ("feasHV, matched runs", "Failure rate, successful runs", "Optimizer time, successful runs (s)")):
        x = np.arange(len(METHODS))
        width = 0.36
        for offset, label in ((-width / 2, "Published"), (width / 2, "Reproduced")):
            vals = [next(row[metric] for row in comparison if row["Method"] == method and row["Dataset"] == label) for method in METHODS]
            ax.bar(x + offset, vals, width, color=colors[label], label=label)
        ax.set_title(title)
        ax.set_xticks(x, METHODS, rotation=25, ha="right")
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(REPORTS / "final_blind_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"attempts={len(reproduced_rows)} matched={len(paired)} errors={sum(len(errors[m]) for m in METHODS)}")
    for row in summary:
        prior = next(value for value in comparison if value["Method"] == row["Method"] and value["Dataset"] == "Published")
        print(f"{row['Method']}: published/rerun feasHV={prior['feasHV']:.4f}/{row['feasHV']:.4f}, fail={prior['fail']:.3f}/{row['fail']:.3f}, sec={prior['sec']:.2f}/{row['sec']:.2f}")


if __name__ == "__main__":
    main()
