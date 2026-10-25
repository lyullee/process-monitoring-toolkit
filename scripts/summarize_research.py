"""Generate English catalogs and exploratory tables from recorded evidence."""

from __future__ import annotations
from collections import Counter
import json
from pathlib import Path
from process_monitoring import list_detectors

ROOT = Path(__file__).resolve().parents[1]


def number(value):
    return "—" if value is None else f"{value:.4f}"


def main():
    specs = list_detectors()
    counts = Counter(s["training"] for s in specs)
    lines = [
        "# Module catalog",
        "",
        f"The registry exposes {len(specs)} named detector configurations. This count includes architecture variants and configurations, not independently invented algorithms.",
        "",
        "## Learning requirements",
        "",
        "| Regime | Configurations | Required preparation |",
        "|---|---:|---|",
        f"| No statistical training | {counts['none']} | Engineering bounds or fuzzy rules and explicit thresholds |",
        f"| Normal-reference training | {counts['normal']} | Representative reference data and separate normal calibration data |",
        f"| Labeled training | {counts['labeled']} | Normal/fault labels for fitting and separate threshold calibration |",
        "",
        "Estimating statistical centers, scales, covariance, empirical distributions or seasonal templates is learning. A trusted, already fitted model supports inference without retraining when its channel, unit and representation contract remains valid.",
        "",
        "Feature extraction, quality inspection, spectral/image processing, score ensembles, alarm policies, CoolProp residuals and project adapters are additional components outside this detector count.",
        "",
        "## Executable names",
        "",
        "The raw-sequence flag identifies the batch-sequence interface. A matrix-interface method such as ARIMA can still require temporal ordering and uninterrupted history; consult its method contract.",
        "",
        "| Name | Family | Training | Optional extra | Raw-sequence interface |",
        "|---|---|---|---|---|",
    ]
    for spec in specs:
        lines.append(
            f"| `{spec['name']}` | {spec['family']} | {spec['training']} | {spec['extra'] or 'core'} | {'yes' if spec['temporal'] else 'no'} |"
        )
    lines += [
        "",
        "## Applying the catalog",
        "",
        "Start with interpretable rules where physical limits are known. Compare robust statistics, PCA and Isolation Forest for a normal-reference study; add supervised trees only when legitimate fault labels are available. Temporal, graph and spatial models need appropriately ordered histories, meaningful topology or layout, and separate development budgets.",
        "",
        "`create_detector(name, **parameters)` constructs a configured implementation; `list_detectors()` returns this metadata programmatically. Unknown names or unsupported parameters raise errors. Optional imports remain lazy so the core environment does not require every family.",
        "",
        "See [the user guide](USER_GUIDE.md), [API](API.md), [method definitions](METHODS.md), and [developer extensions](DEVELOPER_HANDBOOK.md). Successful execution is distinct from useful plant-specific discrimination.",
    ]
    (ROOT / "docs/MODULE_CATALOG.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )

    evidence = json.loads((ROOT / "research/benchmarks/results.json").read_text())
    runs = evidence["runs"]
    lines = [
        "# Exploratory benchmark results",
        "",
        f"The final campaign records {len(runs)} runs, of which {sum(r['status'] == 'executed' for r in runs)} completed execution. This document is generated from `research/benchmarks/results.json`; exact configuration, environment, source/script/split hashes, thresholds and elapsed times remain in that record.",
        "",
        "## Reading the comparison",
        "",
        "Compare methods within a declared task and recipe. Different datasets, label prevalence, representations, context durations and training regimes do not support a universal leaderboard. A successful fit/score run is an execution result; it is not evidence of useful detection by itself.",
        "",
        "Hydraulic data contains very few fully nominal cycles and an extremely high fault prevalence in this recipe. AI4I is synthetic. MetroPT-3 uses broad maintenance-report intervals and proxy negatives. Gas-turbine and water-treatment files have no fault ground truth. SECOM has substantial missingness and weak initial detection results.",
        "",
        "## All final runs",
        "",
        "| Dataset | Detector | Status | Evaluated rows | ROC-AUC | Average precision | Point F1 | Unlabeled alarm fraction |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for run in runs:
        metrics = run.get("metrics", {})
        lines.append(
            f"| {run['dataset']} | `{run['detector']}` | {run['status']} | {metrics.get('evaluated_rows', metrics.get('valid_rows', '—'))} | {number(metrics.get('roc_auc'))} | {number(metrics.get('average_precision'))} | {number(metrics.get('f1'))} | {number(metrics.get('alarm_fraction'))} |"
        )
    failures = [run for run in runs if run["status"] != "executed"]
    if failures:
        lines += ["", "## Final campaign failures", ""] + [
            f"- {r['dataset']} / {r['detector']}: {r.get('error')}" for r in failures
        ]
    lines += [
        "",
        "## Interpretation and negative findings",
        "",
        "A dash means undefined or inapplicable. Unlabeled alarm fraction is an output distribution, not accuracy. Undefined class-dependent metrics are retained as null in JSON rather than replaced with favorable values.",
        "",
        "In the recorded compressor experiment, PCA has point F1 about 0.735, lag ridge about 0.689 and the five-epoch Autoencoder about 0.682. These results retain a strong classical baseline; they do not establish an architecture-only effect because representation and context differ. The short neural budget is not a convergence or tuning study.",
        "",
        "The SECOM PCA ROC-AUC is about 0.313 and its F1 about 0.039. The recorded random forest reaches ROC-AUC about 0.578 and F1 about 0.061. These are weak outcomes, not a deployable manufacturing classifier. Investigate training coverage, missingness, representation and selection on development data before confirming any replacement on untouched data.",
        "",
        "ECOD/COPOD retain at most 512 deterministically selected completed normal feature rows after train-only scaling. Calibration/test rows are still scored. Their reference population differs from other methods and is explicitly recorded. The original full-reference partial campaign was interrupted for CPU cost; an intermediate raw-row reduction broke window continuity and is also preserved. These records document why feature construction precedes reference budgeting.",
        "",
        "No single detected point is expanded retrospectively across an entire labeled event. Observable delays and false-alarm exposure retain their clock, quality, episode and annotation limits. Item/cycle ranks are not treated as physical operating hours.",
        "",
        "## Reproduce or extend",
        "",
        "Acquire the official archives, install the relevant optional extras, and run `python scripts/benchmark.py`, then `python scripts/summarize_research.py`. Preserve the original result and its source identity before an affected change. Predeclare model-selection budgets on development data and reserve fresh confirmation data.",
        "",
        "See [verification and metric definitions](VALIDATION.md), [dataset findings](DATA.md), [methods](METHODS.md), and [research continuation](RESEARCH_HANDOFF.md).",
    ]
    (ROOT / "docs/BENCHMARK_RESULTS.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        json.dumps(
            {
                "detectors": len(specs),
                "training": dict(counts),
                "benchmark_runs": len(runs),
            }
        )
    )


if __name__ == "__main__":
    main()
