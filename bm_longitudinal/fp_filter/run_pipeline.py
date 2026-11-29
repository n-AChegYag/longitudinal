#!/usr/bin/env python3
"""Run the candidate false-positive filter end to end: extract -> train -> apply.

Defaults reproduce the paper configuration (random forest, univariate top-50 +
VIF<=10 screening inside folds, 5 outer / 4 inner patient-grouped folds, 99%
pseudo-true retention, t_high = 0.80, no diameter cap).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import List

from ..utils import write_json

MODULE_ROOT = "bm_longitudinal.fp_filter"


def run_command(command: List[str]) -> None:
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--registered-dir", required=True, help="Baseline-space inputs (register + warp steps)")
    parser.add_argument("--output-dir", required=True, help="Candidate table, OOF predictions and model outputs")
    parser.add_argument("--filtered-dir", required=True, help="Output folder for filtered prediction masks")
    parser.add_argument("--model", choices=("hgb", "logistic", "rf"), default="rf")
    parser.add_argument(
        "--feature-selection",
        choices=("none", "univariate", "vif", "univariate_vif"),
        default="univariate_vif",
    )
    parser.add_argument("--univariate-top-k", type=int, default=50)
    parser.add_argument("--univariate-pvalue-threshold", type=float, default=None)
    parser.add_argument("--vif-threshold", type=float, default=10.0)
    parser.add_argument("--feature-selection-min-features", type=int, default=1)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument("--min-true-retention", type=float, default=0.99)
    parser.add_argument("--t-high", type=float, default=0.80)
    parser.add_argument("--random-state", type=int, default=260622)
    parser.add_argument(
        "--max-auto-remove-diameter-mm",
        type=float,
        default=None,
        help="Optional diameter cap for automatic FP removal; disabled by default.",
    )
    parser.add_argument("--limit-patients", type=int, default=None, help="Smoke-test on the first N patients")
    parser.add_argument("--skip-extract", action="store_true", help="Reuse an existing candidate_table.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    registered_dir = Path(args.registered_dir)
    output_dir = Path(args.output_dir)
    filtered_dir = Path(args.filtered_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    python = sys.executable

    if not args.skip_extract:
        extract_cmd = [
            python, "-m", f"{MODULE_ROOT}.extract_candidates",
            "--registered-dir", str(registered_dir),
            "--output-dir", str(output_dir),
        ]
        if args.limit_patients is not None:
            extract_cmd.extend(["--limit-patients", str(args.limit_patients)])
        run_command(extract_cmd)

    train_cmd = [
        python, "-m", f"{MODULE_ROOT}.train_filter",
        "--candidate-table", str(output_dir / "candidate_table.csv"),
        "--output-dir", str(output_dir),
        "--cv-folds", str(args.cv_folds),
        "--inner-folds", str(args.inner_folds),
        "--model", args.model,
        "--feature-selection", args.feature_selection,
        "--vif-threshold", str(args.vif_threshold),
        "--feature-selection-min-features", str(args.feature_selection_min_features),
        "--min-true-retention", str(args.min_true_retention),
        "--t-high", str(args.t_high),
        "--random-state", str(args.random_state),
    ]
    if args.univariate_top_k is not None:
        train_cmd.extend(["--univariate-top-k", str(args.univariate_top_k)])
    if args.univariate_pvalue_threshold is not None:
        train_cmd.extend(["--univariate-pvalue-threshold", str(args.univariate_pvalue_threshold)])
    if args.max_auto_remove_diameter_mm is not None:
        train_cmd.extend(["--max-auto-remove-diameter-mm", str(args.max_auto_remove_diameter_mm)])
    run_command(train_cmd)

    apply_cmd = [
        python, "-m", f"{MODULE_ROOT}.apply_filter",
        "--candidate-predictions", str(output_dir / "candidate_oof_predictions.csv"),
        "--registered-dir", str(registered_dir),
        "--output-dir", str(filtered_dir),
        "--t-high", str(args.t_high),
    ]
    if args.max_auto_remove_diameter_mm is not None:
        apply_cmd.extend(["--max-auto-remove-diameter-mm", str(args.max_auto_remove_diameter_mm)])
    run_command(apply_cmd)

    write_json(
        output_dir / "run_pipeline_summary.json",
        {
            "created_at": datetime.now().isoformat(),
            "registered_dir": str(registered_dir),
            "output_dir": str(output_dir),
            "filtered_dir": str(filtered_dir),
            "model": args.model,
            "feature_selection": {
                "mode": args.feature_selection,
                "univariate_top_k": args.univariate_top_k,
                "univariate_pvalue_threshold": args.univariate_pvalue_threshold,
                "vif_threshold": float(args.vif_threshold),
                "min_features_to_select": int(args.feature_selection_min_features),
            },
            "cv_folds": int(args.cv_folds),
            "inner_folds": int(args.inner_folds),
            "min_true_retention": float(args.min_true_retention),
            "t_high": float(args.t_high),
            "random_state": int(args.random_state),
            "max_auto_remove_diameter_mm": args.max_auto_remove_diameter_mm,
        },
    )
    print(f"Done. output_dir={output_dir} filtered_dir={filtered_dir}", flush=True)


if __name__ == "__main__":
    main()
