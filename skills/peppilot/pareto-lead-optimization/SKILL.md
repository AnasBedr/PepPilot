---
name: pareto-lead-optimization
description: Multi-objective cyclic and bicyclic peptide lead optimization combining anchor-protected monomer modifications (N-methylation, D-enantiomers, NNAAs) with censoring-aware Heteroscedastic Tobit-EI GP surrogate batch selection.
risk_tier: read_only
entrypoint: scripts/run.py
backend: local_cpu
domain: peptide_design
source_origin: PepPilot 脳 BioMA-Infra EP-CLE WorldModel (inspired by PepThink-R1, PepINVENT & Pepti-Agent)
verification_tier: verified
---

# Anchor-Protected Monomer-Level Pareto Lead Optimization (Heavy-CLI Skill)
Supports `--describe` and JSON via stdin: `{"parent_notation": "...", "objectives": [{"name": "pKd", "direction": "maximize"}], "history_records": [], "batch_size": 6}`.
