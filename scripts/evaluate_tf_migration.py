#!/usr/bin/env python3
"""Backward-compatible wrapper for TensorFlow migration evaluation."""

import argparse
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_migration import run


def main():
    parser = argparse.ArgumentParser(description="Evaluate TF1->TF2 migration quality")
    parser.add_argument("--mode", choices=["reference", "ast", "pipeline"], default="ast")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("tests/tf_migration_eval_report.json"),
    )
    args = parser.parse_args()

    report = run("tensorflow", args.mode, dataset_override=args.dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    summary = report["summary"]
    print("TF1 -> TF2 Migration Evaluation")
    print(f"Dataset: {report['dataset']}")
    print(f"Mode: {report['mode']}")
    print("")
    print(f"Total samples: {summary.get('total_samples', 0)}")
    print(f"Success rate: {summary.get('success_rate_pct', 0)}%")
    print(f"Syntax pass rate: {summary.get('syntax_pass_rate_pct', 0)}%")
    print(f"TF1 API removed rate: {summary.get('banned_api_removed_rate_pct', 0)}%")
    print(f"Signature preservation rate: {summary.get('signature_preservation_rate_pct', 0)}%")
    print(f"TF2 general pass rate: {summary.get('framework_validation_pass_rate_pct', 0)}%")
    print(f"Reference AST match rate: {summary.get('reference_ast_match_rate_pct', 0)}%")
    print(f"Average minimal-diff score: {summary.get('average_minimal_diff_score', 0)}")
    print(f"\nSaved report to: {args.output}")


if __name__ == "__main__":
    main()
