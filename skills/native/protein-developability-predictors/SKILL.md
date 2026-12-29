---
id: protein-developability-predictors
name: protein-developability-predictors
title: ESM-2 Mutation Matrix, Contacts & Protein Developability Predictors
description: Score single/multi-mutant epistasis, residue contacts, and embeddings with ESM-2, and predict solubility (NetSolP), thermal stability Tm (PPTStab, DeepTP), optimal pH (EpHod), and structure-aware stability/binding (SaProt).
risk_tier: compute_moderate
backend: local_gpu_or_api
verification_tier: verified
domain: protein_properties
tags: [esm2, epistasis, contacts, embeddings, netsolp, pptstab, deeptp, ephod, saprot, developability]
entrypoint: scripts/run.py
---

# ESM-2 Mutation Matrix, Contacts & Protein Developability Predictors

Supports macromolecular peptide/minibinder/target property evaluation without fabricating simulated values when optional services or GPU weights are absent.

## Actions (`--input` JSON or `stdin`)
- `esm2_mutations` / `esm2_matrix` / `esm2_contacts` / `esm2_embeddings`
- `netsolp` / `pptstab` / `deeptp` / `ephod` / `saprot` (env-configured endpoints)
