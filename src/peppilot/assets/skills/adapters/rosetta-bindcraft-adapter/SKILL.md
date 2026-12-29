---
name: rosetta-bindcraft-adapter
tier: protocol-adapter
entrypoint: scripts/run.py
risk_tier: read_only
verification_tier: verified
description: Protocol adapter generating RosettaScripts GenKIC PeptideCyclizeMover XMLs and BindCraft cyclic-binder JSON configs.
---

# `rosetta-bindcraft-adapter` (`Tier 2: Ecosystem Protocol / Heuristic Adapter`)

> **Scope Transparency**: Protocol adapter generating RosettaScripts GenKIC PeptideCyclizeMover XMLs and BindCraft cyclic-binder JSON configs. Core implementation lives in [`src/peppilot/ecosystem.py`](../../../src/peppilot/ecosystem.py) and [`src/peppilot/design/generators.py`](../../../src/peppilot/design/generators.py).
# Rosetta GenKIC Cyclic Closure & BindCraft Peptide Protocol Builder (Heavy-CLI Skill)
Supports `--describe` and JSON via stdin or `--input path.json`: `{"mode": "rosetta_kic", "cyclic_closure": true}` or `{"mode": "bindcraft_peptide", "hotspot_residues": [31, 35, 72]}`.
