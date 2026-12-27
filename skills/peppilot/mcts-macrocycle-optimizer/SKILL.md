---
name: mcts-macrocycle-optimizer
description: Multi-step Monte Carlo Tree Search (MCTS-UCT) combinatorial optimizer over depth 2-4 simultaneous N-methylation, D-amino acid inversion, and NNAA substitutions with locked crosslink anchors.
risk_tier: read_only
entrypoint: scripts/run.py
backend: local_cpu
domain: lead_optimization
source_origin: MacromNex highplay_mcp (MIT) x PepPilot
verification_tier: verified
---

# Multi-Step MCTS Macrocycle & Bicycle Optimizer (Heavy-CLI Skill)
Supports `--describe` and JSON via stdin or `--input path.json`: `{"notation": "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)", "max_depth": 3, "iterations": 45, "top_k": 5}`.
