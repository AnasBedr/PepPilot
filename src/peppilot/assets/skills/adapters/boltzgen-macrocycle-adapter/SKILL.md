---
name: boltzgen-macrocycle-adapter
tier: protocol-adapter
entrypoint: scripts/run.py
risk_tier: read_only
verification_tier: verified
description: Protocol adapter generating validated MIT BoltzGen macrocycle/bicycle YAML specs paired with RDKit chemical graph checks.
---

# `boltzgen-macrocycle-adapter` (`Tier 2: Ecosystem Protocol / Heuristic Adapter`)

> **Scope Transparency**: Protocol adapter generating validated MIT BoltzGen macrocycle/bicycle YAML specs paired with RDKit chemical graph checks. Core implementation lives in [`src/peppilot/ecosystem.py`](../../../src/peppilot/ecosystem.py) and [`src/peppilot/design/generators.py`](../../../src/peppilot/design/generators.py).
# Target-Conditioned De Novo Macrocycle & Bicycle Design (Heavy-CLI Skill)
Supports `--describe` and JSON via stdin: `{"raw_sequences": ["GSQWRSVQLVA"], "modality": "tbmb_bicyclic"}` or full BoltzGen YAML spec build.
