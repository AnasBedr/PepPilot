---
name: mcts-heuristic-explorer
tier: protocol-adapter
entrypoint: scripts/run.py
risk_tier: read_only
verification_tier: verified
description: Physics-Rollout MCTS macrocycle & bicycle optimizer (PUCT/UCB1) with pluggable RDKit 3D conformer, pocket docking, CPMP permeability, and Tobit-EI GP uncertainty evaluators plus batched parallel child evaluation.
---

# `mcts-heuristic-explorer` (`Tier 2: Physics-Rollout MCTS Macrocycle Optimizer`)

> **Capabilities**: Supports fast heuristic rollouts (`rollout_mode="heuristic"`), atomistic RDKit 3D `ETKDGv3 + MMFF94s + IMHB` rollouts (`rollout_mode="rdkit_3d"`), dual-solvent 3D-PSA macrocycle chameleonicity rollouts (`rollout_mode="chameleonic_3d"`), pocket-docking rollouts (`rollout_mode="pocket_docking"` via `build_and_dock_pocket_macrocycle`), local `CPMP` permeability rollouts (`rollout_mode="cpmp"`), censoring-aware Tobit-EI GP surrogate rollouts (`rollout_mode="gp_surrogate"`), and multi-channel `"hybrid"` rollouts with PUCT/UCB1 selection, virtual loss, and batched parallel evaluation. Core implementation lives in [`src/peppilot/design/mcts_physics.py`](../../../src/peppilot/design/mcts_physics.py) and [`src/peppilot/ecosystem.py`](../../../src/peppilot/ecosystem.py).

# Multi-Step Physics-Rollout MCTS Macrocycle & Bicycle Optimizer (Heavy-CLI Skill)
Supports `--describe` and JSON via stdin or `--input path.json`:
`{"notation": "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)", "rollout_mode": "rdkit_3d", "selection_policy": "puct", "max_depth": 3, "iterations": 24, "batch_size": 2, "max_workers": 2, "top_k": 5}`.
