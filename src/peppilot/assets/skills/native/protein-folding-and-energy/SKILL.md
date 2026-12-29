---
id: protein-folding-and-energy
name: protein-folding-and-energy
title: Protein & Peptide Folding, AMBER Relaxation & Energy Suite
description: Fold target receptors or long peptides via Local AlphaFold2 (ColabFold), ESMFold, OmegaFold, and MMseqs2 MSA, and run local OpenMM AMBER14 energy minimization / EvoEF2 stability scoring.
risk_tier: compute_moderate
backend: local_gpu_or_api
verification_tier: verified
domain: structure_prediction
tags: [alphafold2, esmfold, omegafold, mmseqs2, amber, openmm, evoef2, folding, energy]
entrypoint: scripts/run.py
---

# Protein & Peptide Folding, AMBER Relaxation & Energy Suite

Bridges macromolecular receptor/peptide structure prediction directly into PepPilot's macrocycle docking and validation pipeline.

## Actions (`--input` JSON or `stdin`)
- `alphafold2`: Local GPU ColabFold inference (`sequence`, `msa_mode`)
- `esmfold`: ESMFold structure prediction (`sequence`, `output_pdb_path`)
- `omegafold` / `mmseqs2` / `evoef2`: Configurable DryLabs service backends (`PEPPILOT_DRYLABS_API_BASE`)
- `amber_relax` / `amber_energy`: Local OpenMM `amber14-all` energy minimization and single-point potential energy (`pdb_content`, `max_iterations`)
