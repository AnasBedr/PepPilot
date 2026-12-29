---
name: mcts-heuristic-explorer
tier: protocol-adapter
entrypoint: scripts/run.py
risk_tier: read_only
verification_tier: verified
description: Lightweight heuristic UCT tree explorer over anchor-locked N-Me/D-AA/NNAA combinations (open bounty for full 3D physics rollouts).
---

# `mcts-heuristic-explorer` (`Tier 2: Ecosystem Protocol / Heuristic Adapter`)

> **Scope Transparency**: Lightweight heuristic UCT tree explorer over anchor-locked N-Me/D-AA/NNAA combinations (open bounty for full 3D physics rollouts). Core implementation lives in [`src/peppilot/ecosystem.py`](../../../src/peppilot/ecosystem.py) and [`src/peppilot/design/generators.py`](../../../src/peppilot/design/generators.py).
# Multi-Step MCTS Macrocycle & Bicycle Optimizer (Heavy-CLI Skill)
Supports `--describe` and JSON via stdin or `--input path.json`: `{"notation": "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)", "max_depth": 3, "iterations": 45, "top_k": 5}`.
