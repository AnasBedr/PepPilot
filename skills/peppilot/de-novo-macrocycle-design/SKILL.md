---
name: de-novo-macrocycle-design
description: Target-conditioned de novo generation of head-to-tail cyclic, disulfide, and TBMB bicyclic peptide binders using BoltzGen YAML protocols and authoritative RDKit BILN/HELM projection.
risk_tier: read_only
entrypoint: scripts/run.py
backend: local_gpu_or_cpu
domain: peptide_design
source_origin: PepPilot Native (integrating MIT BoltzGen protocol & PepPilot authoritative RDKit topology projection)
verification_tier: verified
---

# Target-Conditioned De Novo Macrocycle & Bicycle Design (Heavy-CLI Skill)
Supports `--describe` and JSON via stdin: `{"raw_sequences": ["GSQWRSVQLVA"], "modality": "tbmb_bicyclic"}` or full BoltzGen YAML spec build.
