"""PepPilot: Physics-Gated Chemistry & Agentic Toolkit for Linear, Macrocyclic, and Crosslinked Bicyclic Peptides."""
from __future__ import annotations

from typing import Any

__version__ = "0.3.2"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "Broker": ("peppilot.jobs.broker", "Broker"),
    "MonomerOptimizationEngine": ("peppilot.design.generators", "MonomerOptimizationEngine"),
    "PepPilotAgent": ("peppilot.agent.runtime", "PepPilotAgent"),
    "PepPilotMCPServer": ("peppilot.mcp.server", "PepPilotMCPServer"),
    "TargetConditionedGenerator": ("peppilot.design.generators", "TargetConditionedGenerator"),
    "build_and_dock_pocket_macrocycle": ("peppilot.design.pocket_docking", "build_and_dock_pocket_macrocycle"),
    "build_flexible_llm_client": ("peppilot.agent.runtime", "build_flexible_llm_client"),
    "build_thioether_macrocycle_mol": ("peppilot.design.pocket_docking", "build_thioether_macrocycle_mol"),
    "list_public_databases": ("peppilot.datasets.hub", "list_public_databases"),
    "parse_notation": ("peppilot.chemistry.notation", "parse_notation"),
    "score_macrocycle_developability": ("peppilot.design.generators", "score_macrocycle_developability"),
}

__all__ = ["__version__", *_LAZY_EXPORTS.keys()]


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        import importlib

        mod_name, attr = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr)
    raise AttributeError(f"module 'peppilot' has no attribute {name!r}")
