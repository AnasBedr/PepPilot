---
name: pepinvent-chuckles-adapter
tier: protocol-adapter
entrypoint: scripts/run.py
risk_tier: read_only
verification_tier: verified
description: Protocol adapter compiling 322 pyPept monomers and masked slots (?) into AstraZeneca PepINVENT CHUCKLES configs.
---

# `pepinvent-chuckles-adapter` (`Tier 2: Ecosystem Protocol / Heuristic Adapter`)

> **Scope Transparency**: Protocol adapter compiling 322 pyPept monomers and masked slots (?) into AstraZeneca PepINVENT CHUCKLES configs. Core implementation lives in [`src/peppilot/ecosystem.py`](../../../src/peppilot/ecosystem.py) and [`src/peppilot/design/generators.py`](../../../src/peppilot/design/generators.py).
# pyPept 322-Monomer Search & PepINVENT CHUCKLES Inpainting Bridge (Heavy-CLI Skill)
Supports `--describe` and JSON via stdin or `--input path.json`: `{"action": "chuckles", "notation": "cyclo(G-dA-meL-V-P-F)", "mask_positions": [2, 4]}` or `{"action": "search_monomers", "query": "me"}`.
