# PepPilot

**Evidence-Grounded Peptide, Macrocycle & Bicyclic Discovery OS for OpenAI Codex Agents**

[中文说明](README_zh.md) · [Codex Agent Charter (`AGENTS.md`)](AGENTS.md) · [Controlled Job & Native Contracts](docs/peptide/README.md) · [Container Spec](containers/peppilot/Dockerfile)

**PepPilot** (`peppilot`) unifies **OpenAI Codex CLI** (as the agentic frontend via **MCP 2025-11-25**), **BioMA-Infra's zero-dependency epistemic & surrogate closed-loop kernel** (SHA-256 hash-chained `ScientificJournal`, `LineageGraph`, `EpistemicEngine` with Anytime-Valid Tobit $e$-values & ATMS rollback, and `CensoredMultiObjectiveGP`), and **BioMA-Peptide's fail-closed atomistic computation & four-stage scientific validation contracts** for **linear peptides, head-to-tail macrocycles, disulfide/lactam cycles, and TBMB/TATA/DBMB crosslinked bicyclic peptides**.

---

## Core Architecture & Six Key Capabilities

```mermaid
flowchart TD
    C[OpenAI Codex CLI + AGENTS.md Charter] <-->|MCP 2025-11-25 JSON-RPC stdio| M[peppilot-mcp Server - 16 Tools]
    M --> N[1. BILN & HELM Deterministic Compiler<br/>L/D-AA, N-Me, NNAAs, Macrocycles & TBMB Bicycles -> RDKit Graph]
    M --> G[2. Target-Conditioned Generation<br/>RCSB Target Audit + BoltzGen Spec -> Authoritative RDKit Projection]
    M --> O[3. Anchor-Protected Pareto Lead Optimizer<br/>N-Me / D-AA / NNAA Operators + Laplace-Tobit Censored GP]
    M --> B[4. Two-Tier Zero-Trust Job Broker<br/>exploratory_template Slots vs production_qualified Gate]
    B --> W[Detached Scientific Supervisor & Worker<br/>RDKit / Boltz-2 / GFN-xTB / P2Rank / DiffDock / AMBER+OpenMM / Vina]
    W --> V[5. Four-Stage Deterministic Validators<br/>graph/1.0 · conformer_geometry/1.0 · complex_interface/1.0 · md_stability/1.0]
    V --> E[6. Epistemic Martingales, ATMS Rollback & SHA-256 Lineage DAG]
```

### Why PepPilot?

1. **Deterministic BILN & HELM Macromolecular Compiler (`peppilot.chemistry.notation`)**:
   Eliminates LLM raw-SMILES stereochemistry corruption. Compiles extended **BILN** (e.g. `ac-G-M-N-S-Q-W-R-S-M-K-V-Q-L-V-A-M-nh2@TBMB(2,9,16)` or `cyclo(G-A-V-dA-meL-Aib-F)`) and **HELM v2** bidirectionally with exact pH-aware microstate formal charges (including `+1` alkylated sulfonium anchors), D-enantiomers, backbone N-methylation, and NNAAs (`Aib`, `Nle`, `Orn`, `Dab`, `Hyp`, `Cha`, `Nal`, `hSer`).
2. **Target-Conditioned De Novo Generation + Authoritative Topology Projection (`peppilot.design.generators`)**:
   Builds hash-pinned **BoltzGen** target-hotspot binder design YAML protocols while enforcing post-generation projection through RDKit so unverified 3D coordinates never bypass valence, chirality, or crosslink checks.
3. **Anchor-Protected Medicinal Chemistry Operators & Censoring-Aware Pareto GP**:
   Automatically locks cyclization/crosslink anchors (preventing regioisomer scrambling), enumerates permeability-boosting **N-methylations** (`-1 HBD`), protease-shielding **D-amino acids**, and **NNAA bioisosteres**, and selects diverse next-round batches using **Heteroscedastic Tobit-EI Gaussian Processes** supporting `<` / `>` censored $K_d$, $IC_{50}$, or PAMPA readouts.
4. **Four-Stage Deterministic Scientific Validators (`peppilot.validators.suite`)**:
   Strictly separates `execution_status` (exit code 0) from `artifact_validation_status` (SHA-256 manifest) and `scientific_validation_status`:
   - `graph/1.0`: Pinned-RDKit canonical isomeric SMILES, formal charge, and single-component connectedness;
   - `conformer_geometry/1.0`: 3D bond-length distortion, internal heavy-atom clash, and non-proline cis-amide planarity;
   - `complex_interface/1.0`: Inter-chain steric clash absence, buried contact count, polar H-bond network, pocket retention, and crosslinker covalent bond geometry (`SD-CM`);
   - `md_stability/1.0`: Multi-replica thermostat stability, receptor backbone RMSD, and late-trajectory ligand pose RMSD drift slope.
5. **Two-Tier Zero-Trust Persistent Job Broker (`peppilot.jobs.broker`)**:
   - **`exploratory_template`**: Operator locks executables, source hashes, and resource caps while exposing typed parameter slots (`notation`, `pH`, `seed`) for rapid multi-round agentic exploration;
   - **`production_qualified`**: Requires operator-reviewed RESP parameter bundles (`MSU/NMU/CMU/TMB`), receptor chain retention policy, and GPU engine canary qualification before multi-replica OpenMM MD.
6. **Codex-Native MCP 2025-11-25 Server, Tamper-Evident Lineage & Containerized Sandbox**:
   Zero external MCP SDK bloat (`peppilot-mcp`), coupled with `AGENTS.md`, curated `skills/peppilot/`, append-only SHA-256 `journal.jsonl` + `lineage.json`, Anytime-Valid Tobit $e$-values / ATMS rollback, and `containers/peppilot/Dockerfile`.

---

## Quickstart (Codex CLI + Scientific Python)

### 1. Install PepPilot

```bash
git clone https://github.com/YuyangSunshine/bioma-peptide.git
cd bioma-peptide
pip install -e ".[peptide,dev]"
peppilot doctor
```

### 2. Bind `peppilot-mcp` into OpenAI Codex CLI

```bash
# Print or automatically register PepPilot MCP server into Codex CLI
peppilot mcp --print-codex-cmd
peppilot mcp --install-codex

# Launch Codex inside the repository (automatically loads AGENTS.md + 16 peppilot_* MCP tools)
codex
```

### 3. CLI Examples

```bash
# Compile a TBMB bicyclic peptide from shorthand BILN into RDKit-verified chemical_spec + bRo5 developability
peppilot compile "ac-G-M-N-S-Q-W-R-S-M-K-V-Q-L-V-A-M-nh2@TBMB(2,9,16)" --pH 7.4 --developability

# Enumerate anchor-protected N-methyl, D-enantiomer, and NNAA modifications
peppilot optimize "ac-G-M-N-S-Q-W-R-S-M-K-V-Q-L-V-A-M-nh2@TBMB(2,9,16)" --max-candidates 40

# Inspect the 14 hash-pinned atomistic domain tools
peppilot catalog
```

---

## Exposed MCP Toolset (16 Tools)

| Category | MCP Tools |
|---|---|
| **BILN/HELM & Developability** | `peppilot_compile_notation`, `peppilot_score_developability` |
| **Target Audit & De Novo / Pareto Design** | `peppilot_assess_target_pdb`, `peppilot_prepare_boltzgen_spec`, `peppilot_enumerate_modifications`, `peppilot_propose_pareto_batch` |
| **4-Stage Scientific Validators** | `peppilot_validate_stage` (`graph/1.0`, `conformer_geometry/1.0`, `complex_interface/1.0`, `md_stability/1.0`) |
| **2-Tier Controlled Jobs** | `peppilot_catalog_domain_tools`, `peppilot_job_profiles`, `peppilot_job_submit`, `peppilot_job_manage` |
| **Epistemic, ATMS & Provenance** | `peppilot_epistemic_claim`, `peppilot_fork_audit`, `peppilot_search_skills`, `peppilot_read_skill`, `peppilot_backtrack_lineage` |

## Run Tests

```bash
pytest tests/peptide -q
```

## License

MIT License.
