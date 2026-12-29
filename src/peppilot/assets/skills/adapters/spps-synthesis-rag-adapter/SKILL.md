---
name: spps-synthesis-rag-adapter
tier: protocol-adapter
entrypoint: scripts/run.py
risk_tier: read_only
verification_tier: verified
description: Fmoc-SPPS route planner & 980-paper experimental synthesis precedent RAG adapter (MIT ndharms/peptide-agent corpus).
---

# `spps-synthesis-rag-adapter` (`Tier 2: Ecosystem Protocol / Heuristic Adapter`)

> **Scope Transparency**: Fmoc-SPPS route planner & 980-paper experimental synthesis precedent RAG adapter (MIT ndharms/peptide-agent corpus). Core implementation lives in [`src/peppilot/ecosystem.py`](../../../src/peppilot/ecosystem.py) and [`src/peppilot/design/generators.py`](../../../src/peppilot/design/generators.py).
# Fmoc-SPPS & Self-Assembly Literature RAG Planner (Heavy-CLI Skill)
Supports `--describe` and JSON via stdin or `--input path.json`: `{"notation": "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)", "target_morphology": "solution_monomer", "top_k_literature": 5}`.
