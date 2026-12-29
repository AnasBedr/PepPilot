"""Inspect PepPilot registered atomistic peptide engine decorators without importing heavy runtimes."""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from .contracts import TOOLS, sha256

CATALOG_ONLY_ROOT = {
    "parameterize_tbmb_scaffold": "tbmb_bicyclic_docking",
    "relax_complexes": "tbmb_bicyclic_docking",
    "predict_cyclic_peptide_permeability": "peptide_permeability",
    "predict_cyclic_peptide_structure": "peptide_structure",
}


def _module_path(tool_name: str, module: str) -> str:
    if module == "tbmb_bicyclic_docking":
        return "src/peppilot/engines/tbmb_bicyclic_docking.py"
    if tool_name in CATALOG_ONLY_ROOT:
        return f"src/peppilot/engines/{module}.py"
    return f"src/peppilot/engines/_crosslinked_impl/{module}.py"


def catalog(repo: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    full_map = {**TOOLS, **CATALOG_ONLY_ROOT}
    for name, module in full_map.items():
        relative = _module_path(name, module)
        path = Path(repo) / relative
        if not path.is_file():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name), None)
        if fn is None:
            continue
        deco = next(
            (
                n
                for n in fn.decorator_list
                if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "peppilot_tool"
            ),
            None,
        )
        if deco is None:
            continue
        meta = {k.arg: ast.unparse(k.value) for k in deco.keywords}
        ver_node = next((k.value for k in deco.keywords if k.arg == "version"), None)
        version = ast.literal_eval(ver_node) if ver_node is not None else "1.0.0"
        rows.append(
            {
                "name": name,
                "source": relative,
                "source_sha256": sha256(path),
                "version": version,
                "args_schema": meta.get("args_schema"),
                "parameters": ast.unparse(fn.args),
                "result_kind": "computed_prediction",
                "result_validator": "peppilot.jobs.contracts.result_validator",
                "authorization": "registered_profile_or_template",
                "metadata": meta,
            }
        )
    return rows


def source_files(repo: str | Path) -> set[str]:
    files = {r["source"] for r in catalog(repo)} | {
        "src/peppilot/engines/base.py",
        "src/peppilot/engines/errors.py",
        "src/peppilot/engines/crosslinked_peptide_structure.py",
    }
    contract = "src/peppilot/engines/_crosslinked_impl/ensemble_contract.py"
    if (Path(repo) / contract).exists():
        files.add(contract)
    return files
