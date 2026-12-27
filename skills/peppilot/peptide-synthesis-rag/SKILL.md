---
name: peptide-synthesis-rag
description: Solid-phase peptide synthesis (Fmoc-SPPS) difficult-coupling, cleavage cocktail, macrolactamization, and TBMB-crosslinking route planner backed by the 980-record MIT peptide-agent experimental synthesis corpus.
risk_tier: read_only
entrypoint: scripts/run.py
backend: local_cpu
domain: synthesis_planning
source_origin: MIT ndharms/peptide-agent (MIT) x PepPilot
verification_tier: verified
---

# Fmoc-SPPS & Self-Assembly Literature RAG Planner (Heavy-CLI Skill)
Supports `--describe` and JSON via stdin or `--input path.json`: `{"notation": "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)", "target_morphology": "solution_monomer", "top_k_literature": 5}`.
