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


def _resolve_engine_file(repo: str | Path, tool_name: str, module: str) -> tuple[str, Path]:
    if module == "tbmb_bicyclic_docking":
        rel_pkg = "engines/tbmb_bicyclic_docking.py"
    elif tool_name in CATALOG_ONLY_ROOT:
        rel_pkg = f"engines/{module}.py"
    else:
        rel_pkg = f"engines/_crosslinked_impl/{module}.py"

    repo_p = Path(repo)
    src_candidate = repo_p / "src" / "peppilot" / rel_pkg
    if src_candidate.is_file():
        return f"src/peppilot/{rel_pkg}", src_candidate

    # Installed wheel fallback (`peppilot` package directory)
    pkg_root = Path(__file__).resolve().parents[1]
    wheel_candidate = pkg_root / rel_pkg
    return f"peppilot/{rel_pkg}", wheel_candidate


def catalog(repo: str | Path | None = None) -> list[dict[str, Any]]:
    base = Path(repo) if repo is not None else Path(__file__).resolve().parents[3]
    rows: list[dict[str, Any]] = []
    full_map = {**TOOLS, **CATALOG_ONLY_ROOT}
    for name, module in full_map.items():
        relative, path = _resolve_engine_file(base, name, module)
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
    repo_p = Path(repo)
    prefix = "src/peppilot" if (repo_p / "src" / "peppilot" / "engines").is_dir() else "peppilot"
    files = {r["source"] for r in catalog(repo_p)} | {
        f"{prefix}/engines/base.py",
        f"{prefix}/engines/errors.py",
        f"{prefix}/engines/crosslinked_peptide_structure.py",
    }
    contract = f"{prefix}/engines/_crosslinked_impl/ensemble_contract.py"
    check_p = (repo_p / contract) if prefix.startswith("src/") else (Path(__file__).resolve().parents[1] / "engines/_crosslinked_impl/ensemble_contract.py")
    if check_p.exists():
        files.add(contract)
    return files
