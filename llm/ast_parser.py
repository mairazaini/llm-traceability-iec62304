"""llm/ast_parser.py — test file parsing and CSV loaders."""
from __future__ import annotations
import ast
import csv
from pathlib import Path


def parse_test_file(test_file_path: str) -> list[dict]:
    """Walk the test file's syntax tree, return a summary dict per test_ function."""
    source = Path(test_file_path).read_text(encoding="utf-8")
    tree = ast.parse(source)
    results = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            docstring = ast.get_docstring(node) or ""
            calls, catches, assertions = [], [], []
            for child in ast.walk(node):
                if isinstance(child, ast.Call):
                    if isinstance(child.func, ast.Attribute):
                        calls.append(child.func.attr)
                    elif isinstance(child.func, ast.Name):
                        calls.append(child.func.id)
                if isinstance(child, ast.ExceptHandler) and child.type:
                    if isinstance(child.type, ast.Name):
                        catches.append(child.type.id)
                if isinstance(child, ast.Assert):
                    try:
                        assertions.append(ast.unparse(child.test))
                    except Exception:
                        pass
            results.append({
                "test_name": node.name,
                "docstring": docstring,
                "calls": list(set(calls)),
                "catches": list(set(catches)),
                "assertions": assertions[:5],
                "summary": _summary(node.name, docstring, calls, catches, assertions),
            })
    return results


def _summary(name, docstring, calls, catches, assertions):
    parts = [f"Test function: {name}"]
    if docstring:
        parts.append(f"Purpose: {docstring}")
    if catches:
        parts.append(f"Expects exceptions: {', '.join(set(catches))}")
    rel = [c for c in set(calls) if c not in ("raises", "assert")]
    if rel:
        parts.append(f"Calls: {', '.join(rel[:6])}")
    return ". ".join(parts)


def load_requirements(req_path: str) -> list[dict]:
    with open(req_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_ground_truth(gt_path: str) -> dict:
    gt = {}
    with open(gt_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gt[(row["req_id"], row["test_name"])] = row["link_valid"].strip().upper() == "TRUE"
    return gt
