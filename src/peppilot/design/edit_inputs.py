"""Share optimizer JSON argument handling across MCP, CLI and the bundled skill."""

from __future__ import annotations

from typing import Any

from .cyclic_nme import FEATURE_MODES
from .generators import MonomerOptimizationEngine
from .single_edit import EDIT_MODES, EDIT_TYPES

__all__ = [
    "EDIT_TYPES",
    "FILTERS",
    "RANK_MODES",
    "SCAN_MODES",
    "enumerate_edits",
    "is_single_edit_batch",
    "rank_edits",
]

SCAN_MODES = ("legacy", "cyclic_nme", "single_edit")
RANK_MODES = ("legacy", *FEATURE_MODES, *EDIT_MODES)
FILTERS = ("edit_types", "canonical_subset", "nnaa_subset")
_SWITCHES = (
    "enable_canonical_point_mutants",
    "enable_n_methyl_scan",
    "enable_d_enantiomer_shield",
    "enable_nnaa_bioisosteres",
)

_COMMON = {"parent_notation", "pH", "fixed_positions", "max_candidates", *FILTERS}
_ENUM_FIELDS = _COMMON | {"scan_mode", *_SWITCHES}
_RANK_FIELDS = _COMMON | {
    "feature_mode",
    "history_records",
    "objectives",
    "batch_size",
    "seed",
}


def _check_fields(args: dict[str, Any], fields: set[str]) -> None:
    # Native agents and script callers do not run a JSON Schema validator.
    # A misspelled lock or edit filter must never widen the candidate pool.
    unknown = set(args) - fields
    if unknown:
        raise ValueError(f"Unknown optimizer arguments: {', '.join(sorted(unknown))}")


def is_single_edit_batch(args: dict[str, Any]) -> bool:
    mode = args.get("feature_mode", "legacy")
    return mode in EDIT_MODES or (
        mode == "legacy" and args.get("edit_types") is not None
    )


def _filters(args: dict[str, Any]) -> dict[str, Any]:
    # An explicit null or non-array must not silently request the entire pool.
    for key, expected in (
        ("edit_types", list),
        ("canonical_subset", str),
        ("nnaa_subset", list),
    ):
        if key in args and not isinstance(args[key], expected):
            raise ValueError(f"{key} must be a {expected.__name__}")
    return {k: args[k] for k in FILTERS if k in args}


def enumerate_edits(
    engine: MonomerOptimizationEngine, args: dict[str, Any], *, default_limit: int = 60
) -> dict[str, Any]:
    if "feature_mode" in args:
        raise ValueError("feature_mode requires a ranking task with objectives")
    _check_fields(args, _ENUM_FIELDS)
    mode = args.get("scan_mode", "legacy")
    options = _filters(args)
    if mode != "single_edit" and options:
        raise ValueError("Edit filters require scan_mode='single_edit' for enumeration")
    for key in _SWITCHES:
        if key in args:
            if mode == "single_edit" and type(args[key]) is not bool:
                raise ValueError(f"{key} must be a boolean")
            options[key] = bool(args[key])
    limit = args.get("max_candidates", 120 if mode == "single_edit" else default_limit)
    return engine.enumerate_medicinal_modifications(
        args["parent_notation"],
        scan_mode=mode,
        fixed_positions=args.get("fixed_positions"),
        pH=args.get("pH", 7.4) if mode == "single_edit" else float(args.get("pH", 7.4)),
        max_candidates=int(limit) if mode == "legacy" else limit,
        **options,
    )


def rank_edits(
    engine: MonomerOptimizationEngine, args: dict[str, Any], *, default_batch: int = 8
) -> dict[str, Any]:
    if "scan_mode" in args or any(k in args for k in _SWITCHES):
        raise ValueError("Select ranking strategies with edit_types")
    _check_fields(args, _RANK_FIELDS)
    mode = args.get("feature_mode", "legacy")
    options = _filters(args)
    single = is_single_edit_batch(args)
    if not single and (options or args.get("max_candidates", 240) != 240):
        raise ValueError(
            "Edit filters require residue_pairs, morgan3 or legacy with explicit edit_types"
        )
    size = args.get("batch_size", default_batch)
    history = args.get("history_records", [])
    objectives = args["objectives"]
    if single:
        if not isinstance(history, list) or not isinstance(objectives, list):
            raise ValueError("history_records and objectives must be arrays")
        options["max_candidates"] = args.get("max_candidates", 240)
    elif mode == "legacy":
        size = int(size)
    return engine.propose_surrogate_pareto_batch(
        parent_notation=args["parent_notation"],
        history_records=list(history or []),
        feature_mode=mode,
        objectives=list(objectives),
        batch_size=size,
        fixed_positions=args.get("fixed_positions"),
        pH=args.get("pH", 7.4) if single else float(args.get("pH", 7.4)),
        seed=int(args.get("seed", 42)),
        **options,
    )
