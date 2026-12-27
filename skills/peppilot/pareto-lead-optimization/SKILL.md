---
name: pareto-lead-optimization
description: Multi-objective cyclic and bicyclic peptide lead optimization combining anchor-protected monomer modifications (N-methylation, D-enantiomers, NNAAs) with censoring-aware Laplace-Tobit GP surrogate selection and ATMS epistemic tracking.
risk_tier: read_only
backend: local_cpu
domain: peptide_design
verification_tier: verified
---

# Anchor-Protected Monomer-Level Pareto Lead Optimization

Use this skill to optimize an initial cyclic or crosslinked bicyclic peptide hit simultaneously for target potency, passive membrane permeability (PAMPA/Caco-2), and proteolytic stability.

## Protocol

1. **Baseline Audit**:
   Compile the parent lead via `peppilot_compile_notation` and run `peppilot_score_developability` to identify unprotected trypsin (`K/R`) / chymotrypsin (`F/W/Y`) cleavage sites, oxidation-liable non-anchor Met/Cys, and excess H-bond donors (`HBD > 6`).
2. **Anchor-Protected Monomer Modification Enumeration**:
   Call `peppilot_enumerate_modifications` to generate chemically valid BILN modifications while strictly locking crosslink/cyclization anchors (e.g., the 3 sulfonium Met anchors in TBMB bicycles):
   - Selective backbone N-methylation (`meX`) to cap exposed amide NHs (`-1 HBD`);
   - D-enantiomer inversions (`dX`) and `Aib` turn constraints against peptidases;
   - NNAA bioisosteres (`Nle` for non-anchor Met, `Orn` for Lys, `Cha`/`Nal` for aromatic packing).
3. **Censoring-Aware Surrogate Batch Proposal**:
   When prior experimental or physics-relaxed scores exist (including left/right-censored measurements like `Kd > 100 uM`), call `peppilot_propose_pareto_batch` (`CensoredMultiObjectiveGP`) to select a strategy-diverse next round.
4. **Epistemic Hypothesis & ATMS Governance**:
   Register SAR hypotheses via `peppilot_epistemic_claim(action="register", ...)`, ingest round evidence with exact Tobit sequential $e$-values, and trigger `action="rollback"` if an assay round is found contaminated.
