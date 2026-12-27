---
name: de-novo-macrocycle-design
description: Target-conditioned de novo generation of head-to-tail cyclic, disulfide, and TBMB bicyclic peptide binders using BoltzGen specifications and authoritative RDKit BILN/HELM projection.
risk_tier: read_only
backend: local_gpu_or_cpu
domain: peptide_design
verification_tier: verified
---

# Target-Conditioned De Novo Macrocycle & Bicycle Design

Use this skill when starting from a target protein structure (with no prior peptide lead) or expanding scaffold diversity around a binding hotspot.

## Protocol

1. **Inspect Experimental Target Structure**:
   Call `peppilot_assess_target_pdb` to inspect chains, missing loops, cofactors, and select target chains + hotspot residue numbers.
2. **Generate Reproducible BoltzGen Specification**:
   Call `peppilot_prepare_boltzgen_spec` with `target_structure_path`, `target_chains`, `hotspot_residues`, `min_length`, `max_length`, and `modality` (`cyclic`, `disulfide_cyclic`, or `tbmb_bicyclic`).
3. **Project Proposals into Authoritative RDKit Topologies**:
   Never feed raw diffusion/inverse-folding PDB coordinates directly into MD or affinity claims. Project candidate sequences via `peppilot_prepare_boltzgen_spec(..., raw_sequences_to_project=[...])` or `peppilot_compile_notation` to obtain exact BILN/HELM, stereochemistry, pH-dependent protonation microstate, and `chemical_hash`.
4. **Pre-Gate & Conformer/Complex Validation**:
   Screen proposals with `peppilot_score_developability`, submit `exploratory_template` topology/conformer jobs via `peppilot_job_submit`, and validate interfaces using `peppilot_validate_stage(validator_name="complex_interface/1.0", ...)`.
