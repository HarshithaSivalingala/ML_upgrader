#!/usr/bin/env python3
"""
Framework migration evaluator (TensorFlow, PyTorch, OpenCV).

Modes:
- reference: uses dataset target code as generated code (sanity baseline for metric logic)
- ast: uses local AST transformer where available (currently TensorFlow)
- pipeline: runs full upgrader pipeline
"""

import argparse
import ast
import difflib
import json
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import validator


FRAMEWORK_CONFIG = {
    "tensorflow": {
        "dataset": Path("tests/tensorflow_conversion_dataset.json"),
        "source_key": "tf1",
        "target_key": "tf2",
        "banned_apis": [
            "tf.Session",
            "sess.run",
            "tf.placeholder",
            "tf.get_variable",
            "tf.variable_scope",
            "tf.contrib.",
            "tf.layers.",
        ],
    },
    "pytorch": {
        "dataset": Path("tests/pytorch_conversion_dataset.json"),
        "source_key": "torch1",
        "target_key": "torch2",
        "banned_apis": [
            "torch.autograd.Variable",
            "Variable(",
            "volatile=True",
            "torch.cuda.FloatTensor",
            ".data",
        ],
    },
    "opencv": {
        "dataset": Path("tests/opencv_conversion_dataset.json"),
        "source_key": "opencv_old",
        "target_key": "opencv_new",
        "banned_apis": [
            "cv2.cv.CV_",
            "cv2.CV_LOAD_IMAGE_",
            "cv2.cv.BoxPoints",
        ],
    },
}


@dataclass
class SampleResult:
    sample_id: str
    category: str
    framework: str
    mode: str
    success: bool
    syntax_ok: bool
    banned_api_removed: bool
    signature_preserved: bool
    framework_validation_ok: bool
    minimal_diff_score: float
    reference_ast_match: bool
    notes: List[str]


def _load_dataset(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _convert(framework: str, mode: str, source_code: str, reference_code: str) -> Tuple[str, List[str]]:
    if mode == "reference":
        return reference_code, ["reference_mode"]

    if mode == "ast":
        try:
            if framework == "tensorflow":
                from src.transformers.tensorflow_transformer import TensorFlowASTTransformer
                transformer = TensorFlowASTTransformer({})
            elif framework == "pytorch":
                from src.transformers.pytorch_transformer import PyTorchASTTransformer
                transformer = PyTorchASTTransformer({})
            else:
                return source_code, [f"no_ast_transformer_for_{framework}"]

            transformed, changes = transformer.transform(source_code)
            return transformed, changes
        except Exception as exc:
            return source_code, [f"{framework}_ast_error: {exc}"]

    # pipeline mode
    try:
        from src import agentic_upgrader
    except Exception as exc:
        return source_code, [f"pipeline_import_error: {exc}"]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        input_path = tmp / "input.py"
        output_path = tmp / "output.py"
        input_path.write_text(source_code, encoding="utf-8")
        result = agentic_upgrader.upgrade_file(str(input_path), str(output_path))
        if result.success and output_path.exists():
            return output_path.read_text(encoding="utf-8"), (result.api_changes or [])
        return source_code, [f"pipeline_failed: {result.error or 'unknown error'}"]


def _syntax_ok(code: str) -> bool:
    ok, _ = validator.validate_syntax(code)
    return ok


def _banned_removed(code: str, banned_apis: List[str]) -> bool:
    return all(api not in code for api in banned_apis)


def _extract_public_signatures(code: str) -> Dict[str, List[str]]:
    signatures: Dict[str, List[str]] = {}
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return signatures

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            signatures[f"func:{node.name}"] = [a.arg for a in node.args.args]
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            for child in node.body:
                if isinstance(child, ast.FunctionDef) and not child.name.startswith("_"):
                    signatures[f"class:{node.name}.{child.name}"] = [a.arg for a in child.args.args]
    return signatures


def _signature_preserved(before: str, after: str) -> bool:
    before_sigs = _extract_public_signatures(before)
    after_sigs = _extract_public_signatures(after)
    for key, args in before_sigs.items():
        if key not in after_sigs:
            return False
        if args != after_sigs[key]:
            return False
    return True


def _framework_validation(framework: str, code: str) -> bool:
    if framework == "tensorflow":
        ok, _ = validator.validate_tf2_general(code)
        return ok
    if framework == "pytorch":
        ok, _ = validator.validate_pytorch_general(code)
        return ok
    if framework == "opencv":
        ok, _ = validator.validate_opencv_general(code)
        return ok
    return True


def _minimal_diff_score(before: str, after: str) -> float:
    before_lines = before.splitlines()
    after_lines = after.splitlines()
    if not before_lines and not after_lines:
        return 1.0
    diff = list(difflib.ndiff(before_lines, after_lines))
    changed = sum(1 for line in diff if line.startswith("+ ") or line.startswith("- "))
    ratio = changed / float(max(len(before_lines), 1))
    return max(0.0, 1.0 - min(ratio, 1.0))


def _reference_ast_match(generated: str, expected: str) -> bool:
    try:
        return ast.dump(ast.parse(generated), include_attributes=False) == ast.dump(
            ast.parse(expected), include_attributes=False
        )
    except SyntaxError:
        return False


def _aggregate(results: List[SampleResult]) -> Dict:
    total = len(results)
    if total == 0:
        return {"total_samples": 0}

    def pct(value: int) -> float:
        return round((value / total) * 100.0, 2)

    return {
        "total_samples": total,
        "success_rate_pct": pct(sum(r.success for r in results)),
        "syntax_pass_rate_pct": pct(sum(r.syntax_ok for r in results)),
        "banned_api_removed_rate_pct": pct(sum(r.banned_api_removed for r in results)),
        "signature_preservation_rate_pct": pct(sum(r.signature_preserved for r in results)),
        "framework_validation_pass_rate_pct": pct(sum(r.framework_validation_ok for r in results)),
        "reference_ast_match_rate_pct": pct(sum(r.reference_ast_match for r in results)),
        "average_minimal_diff_score": round(sum(r.minimal_diff_score for r in results) / total, 4),
    }


def run(framework: str, mode: str, dataset_override: Path = None) -> Dict:
    config = FRAMEWORK_CONFIG[framework]
    dataset_path = dataset_override or config["dataset"]
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    dataset = _load_dataset(dataset_path)
    source_key = config["source_key"]
    target_key = config["target_key"]
    banned = config["banned_apis"]

    results: List[SampleResult] = []
    for item in dataset:
        source = item.get(source_key, "")
        target = item.get(target_key, "")
        generated, notes = _convert(framework, mode, source, target)

        syntax_ok = _syntax_ok(generated)
        banned_removed = _banned_removed(generated, banned)
        signature_ok = _signature_preserved(source, generated)
        fw_ok = _framework_validation(framework, generated) if syntax_ok else False
        min_diff = _minimal_diff_score(source, generated)
        ref_match = _reference_ast_match(generated, target)
        success = syntax_ok and banned_removed and signature_ok and fw_ok

        results.append(
            SampleResult(
                sample_id=item.get("id", "unknown"),
                category=item.get("category", ""),
                framework=framework,
                mode=mode,
                success=success,
                syntax_ok=syntax_ok,
                banned_api_removed=banned_removed,
                signature_preserved=signature_ok,
                framework_validation_ok=fw_ok,
                minimal_diff_score=min_diff,
                reference_ast_match=ref_match,
                notes=notes,
            )
        )

    return {
        "framework": framework,
        "mode": mode,
        "dataset": str(dataset_path),
        "summary": _aggregate(results),
        "samples": [asdict(r) for r in results],
    }


def _print_report(report: Dict):
    s = report["summary"]
    print("Migration Evaluation Report")
    print(f"Framework: {report['framework']}")
    print(f"Mode: {report['mode']}")
    print(f"Dataset: {report['dataset']}")
    print("")
    print(f"Total samples: {s.get('total_samples', 0)}")
    print(f"Success rate: {s.get('success_rate_pct', 0)}%")
    print(f"Syntax pass rate: {s.get('syntax_pass_rate_pct', 0)}%")
    print(f"Banned API removed rate: {s.get('banned_api_removed_rate_pct', 0)}%")
    print(f"Signature preservation rate: {s.get('signature_preservation_rate_pct', 0)}%")
    print(f"Framework validation pass rate: {s.get('framework_validation_pass_rate_pct', 0)}%")
    print(f"Reference AST match rate: {s.get('reference_ast_match_rate_pct', 0)}%")
    print(f"Average minimal-diff score: {s.get('average_minimal_diff_score', 0)}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate migration quality by framework")
    parser.add_argument("--framework", choices=["tensorflow", "pytorch", "opencv"], required=True)
    parser.add_argument("--mode", choices=["reference", "ast", "pipeline"], default="reference")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    report = run(args.framework, args.mode, dataset_override=args.dataset)
    output_path = args.output or Path(f"tests/{args.framework}_migration_eval_report.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print_report(report)
    print("")
    print(f"Saved report to: {output_path}")


if __name__ == "__main__":
    main()
