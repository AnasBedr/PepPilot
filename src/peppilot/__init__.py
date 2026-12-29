"""PepPilot: Physics-Gated Chemistry & Agentic Toolkit for Linear, Macrocyclic, and Crosslinked Bicyclic Peptides."""
from __future__ import annotations

from peppilot.agent.runtime import PepPilotAgent, build_flexible_llm_client
from peppilot.chemistry.notation import compile_helm, parse_notation
from peppilot.datasets.hub import list_public_databases
from peppilot.design.generators import (
    MonomerOptimizationEngine,
    TargetConditionedGenerator,
    score_macrocycle_developability,
)
from peppilot.design.pocket_docking import (
    build_and_dock_pocket_macrocycle,
    build_thioether_macrocycle_mol,
)
from peppilot.jobs.broker import Broker
from peppilot.mcp.server import PepPilotMCPServer

__version__ = "0.3.0"

__all__ = [
    "__version__",
    "Broker",
    "MonomerOptimizationEngine",
    "PepPilotAgent",
    "PepPilotMCPServer",
    "TargetConditionedGenerator",
    "build_and_dock_pocket_macrocycle",
    "build_flexible_llm_client",
    "build_thioether_macrocycle_mol",
    "compile_helm",
    "list_public_databases",
    "parse_notation",
    "score_macrocycle_developability",
]
