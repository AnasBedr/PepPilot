---
name: four-stage-physics-validator
description: Four-stage deterministic, version-pinned scientific validators (graph/1.0, conformer_geometry/1.0, complex_interface/1.0, md_stability/1.0) enforcing stereochemistry, formal charge, clash absence, pocket retention, and multi-replica MD convergence.
risk_tier: read_only
entrypoint: scripts/run.py
backend: local_cpu
domain: structural_validation
source_origin: PepPilot 脳 BioMA-Peptide Native (extended with Adaptyv Bio Structure-QC metrics)
verification_tier: verified
---

# Four-Stage Deterministic Physics & Chemistry Validator (Heavy-CLI Skill)
Supports `--describe` and JSON via stdin or `--input path.json`: `{"validator_name": "complex_interface/1.0", "root_dir": "...", "artifact_paths": [...], "validator_spec": {...}}`.
