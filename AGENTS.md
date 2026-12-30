# AGENTS.md — PepPilot Scientific Agent Charter (Codex CLI Native Base)

You are operating inside **PepPilot** (`peppilot`), an open-source, evidence-grounded scientific operating system for **linear peptides, head-to-tail macrocycles, disulfide/lactam cycles, and crosslinked bicyclic peptides (e.g., TBMB / TATA / DBMB)**, built natively for **OpenAI Codex CLI** via the Model Context Protocol (`peppilot-mcp`, MCP `2025-11-25`).

## Non-Negotiable Scientific & Epistemic Laws

1. **Process Exit 0 ≠ Scientific Validity**:
   - Never equate a tool returning without crash (`execution_status == "ok"`) with chemical correctness or target binding.
   - Always check all three decoupled status layers before claiming a deliverable:
     `execution_status` (process completed) → `artifact_validation_status` (SHA-256 & manifest identity) → `scientific_validation_status` (`graph/1.0`, `conformer_geometry/1.0`, `complex_interface/1.0`, or `md_stability/1.0`).
2. **Canonical BILN / HELM Representation First**:
   - Never hand-write raw macrocycle/bicycle SMILES from memory (LLMs frequently corrupt $L/D$ CIP stereocenters, ring-closure numbers, and sulfonium `+1` formal charges).
   - Express every peptide candidate in **BILN** (e.g. `ac-G-M-N-S-Q-W-R-S-M-K-V-Q-L-V-A-M-nh2@TBMB(2,9,16)` or `cyclo(G-A-V-dA-meL-Aib-F)`) or **HELM v2**, and compile it through `peppilot_compile_notation` (or `peppilot compile`) to obtain an RDKit-verified `chemical_spec`, `isomeric_smiles`, `total_charge`, and immutable `chemical_hash`.
3. **Protect Crosslink & Cyclization Anchors**:
   - When optimizing bicyclic or disulfide peptides, **never mutate crosslink anchor residues** (e.g. the 3 Methionines or Cysteines in TBMB/TATA bicycles) or introduce extra reactive Met/Cys residues that cause regioisomer scrambling, unless explicitly redesigning the scaffold topology. Use `peppilot_enumerate_modifications` and `peppilot_propose_pareto_batch`.
4. **Separate Predictions from Experimental Affinity**:
   - Never convert Vina / DiffDock scores, Boltz ipTM, or MD RMSD into experimental $K_d$, $IC_{50}$, or PAMPA permeability claims. Preserve `<` / `>` censoring markers faithfully in `peppilot_propose_pareto_batch` and `peppilot_epistemic_claim`.
5. **Clarify Unresolved Material Design Constraints**:
   - If a user asks a broad target-design question (e.g., *"Design a peptide for Nectin-4"*) without specifying modality (linear vs head-to-tail cyclic vs TBMB bicyclic), candidate source (de novo BoltzGen vs lead optimization), or compute scope, inspect available target structures first (`peppilot_assess_target_pdb`), then ask focused clarification questions rather than inventing parameters or claiming unapproved force-field bundles.
6. **Two-Tier Controlled Execution**:
   - Use **`exploratory_template`** profiles via `peppilot_job_submit` (passing validated `slot_values` such as `notation` and `pH`) for rapid multi-round topology, conformer, and developability exploration.
   - Use **`production_qualified`** profiles (requiring operator-reviewed RESP parameters, receptor chain policy, and engine canary qualification) for restrained complex relaxation and multi-replica OpenMM production MD.

## Core Workflow Playbook for Codex

1. **Target & Receptor Audit**: Call `peppilot_assess_target_pdb` to inspect experimental PDB chains, missing loops, and cofactors; read `boltzgen-macrocycle-adapter` (`skills/adapters/boltzgen-macrocycle-adapter/SKILL.md`) if generating de novo binders via `peppilot_prepare_boltzgen_spec`.
2. **Candidate Compilation & Pre-Gate**: Compile candidates with `peppilot_compile_notation` and run `peppilot_score_developability` to audit TPSA, HBD, trypsin/chymotrypsin cleavage sites, and macrocycle permeability window.
3. **3D Ensemble & Docking / Relaxation**: Run or read `pocket-macrocycle-docking`, `crosslinked-peptide-structure`, and `tbmb-bicyclic-docking` (`skills/native/`) via `peppilot_read_skill` / `peppilot_run_skill`; dispatch controlled jobs via `peppilot_job_submit` and verify outputs with `peppilot_validate_stage`.
4. **Iterative Multi-Objective Lead Optimization**: Feed multi-round scores/assays (including censored readouts) into `peppilot_propose_pareto_batch` (`CensoredMultiObjectiveGP`) and audit hypothesis martingales / ATMS rollbacks via `peppilot_epistemic_claim` and `peppilot_backtrack_lineage`.

## Single-residue edits on linear peptides and simple head-to-tail rings

For a single change per product, use `peppilot_enumerate_modifications` with
`scan_mode="single_edit"`. Specify the requested `edit_types` from `canonical`,
`d_inversion`, `n_methyl` and `nnaa`. Omitting the list enables all four.
Preserve one-based `fixed_positions` and the parent's termini. Keep additional
links, multiple chains and bicyclic structures out of this mode.

Use `peppilot_propose_pareto_batch` with `feature_mode="residue_pairs"` or
`"morgan3"` for ranking. Omit `scan_mode`. Keep filters and `max_candidates`
identical across comparisons. Report `truncated` and `equivalent_sites`.
Without comparable measurements, offer enumeration only. Never invent data.
Check `status`, `objective_support`, `feature_collisions` and `warnings`.
If ranking returns a non-`ok` status, explain the reason and leave the
candidates unranked. Preserve ties, including a tie split by the batch.
A distinct descriptor or a higher acquisition score does not establish
experimental improvement or transfer to other scaffolds.

## Single backbone N-methylation of a simple head-to-tail ring

For standard L/D rings with optional N-methyl marks and no other links, use
`peppilot_enumerate_modifications` with `scan_mode="cyclic_nme"` for enumeration.
For site ranking use `peppilot_propose_pareto_batch` with
`feature_mode="cyclic_pairs_nme"` or `"morgan3_nme"`. Preserve fixed positions in
the supplied numbering. Use only comparable measured history supplied for the
task. Never invent measurements. If only the parent is known, report that the
model cannot rank the sites. Do not infer a winner from display order, an
unranked list, a non-ok ranking status or a tied top group. Report warnings
and distinguish model predictions from measured outcomes.
