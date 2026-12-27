<div align="center">

# 🧬 PepPilot

**The Open-Source, Evidence-Grounded Scientific Agent OS for Linear Peptides, Macrocycles & Crosslinked Bicyclic Peptides**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](#quickstart)
[![MCP 2025-11-25](https://img.shields.io/badge/MCP-2025--11--25-00A67E.svg)](#exposed-mcp-2025-11-25-toolset-20-tools)
[![Agent Base](https://img.shields.io/badge/Agent_Base-OpenAI_Codex_CLI_%7C_Native_Python-FF6B35.svg)](#dual-engine-agent-architecture--100-llm-freedom)
[![LLM Agnostic](https://img.shields.io/badge/LLM-DeepSeek_%7C_Qwen_vLLM_%7C_Claude_%7C_GPT-purple.svg)](#switching-underlying-llms-zero-vendor-lock-in)
[![Tests](https://img.shields.io/badge/Tests-104%2B_Passed-brightgreen.svg)](#peppilot-bench-v10-empirical-results)

[**中文文档 (`README_zh.md`)**](README_zh.md) · [**Agent Charter (`AGENTS.md`)**](AGENTS.md) · [**Controlled Execution Spec**](docs/peptide/README.md) · [**Container Spec**](containers/peppilot/Dockerfile) · [**Benchmark JSON**](benchmarks/results/peppilot_bench_v1_summary.json)

</div>

---

## 🌟 Why PepPilot?

Most open-source biological agents chain together scripts and treat **`exit_code == 0` as scientific truth**—hallucinating invalid cyclic SMILES, mutating crosslink anchors, pooling incompatible $K_d$/MIC/PAMPA units, or collapsing when wet-lab assays produce `<`/`>` censored readouts.

**PepPilot** (`peppilot`) is a purpose-built, **zero-vendor-lock-in Peptide Discovery Operating System** that fuses:
1. **Dual Open-Source Agent Runtimes (100% LLM-Agnostic)**: Plug natively into the open-source **OpenAI Codex CLI** (`apache-2.0` local terminal harness via `peppilot-mcp` + `AGENTS.md`), **Claude Code**, OR run standalone via **PepPilot's pure-Python `PepPilotAgent`** with **any OpenAI-compatible LLM** (*DeepSeek-V3/V4/R1, local vLLM/SGLang/Ollama Qwen3/Llama-3.3, Claude, or GPT*).
2. **Epistemic, Causal Memory & Surrogate Closed-Loop Kernel** (distilled from `BioMA-Infra`, 100% pure Python stdlib): Append-only SHA-256 hash-chained `ScientificJournal`, `LineageGraph` DAG provenance, **4-Layer Causal Scientific Memory** (`Working → Episodic → Semantic → Procedural` with Doubly Robust Catoni-AIPW gating), **Anytime-Valid Tobit Sequential $e$-Values**, dependency-directed **ATMS Rollback** of contaminated rounds, and **Censored-Aware Tobit-EI Gaussian Processes**.
3. **Atomistic Peptide, Macrocycle & Bicyclic Physics Engine**: Deterministic **BILN ↔ HELM v2** macromolecular compilation (supporting D-amino acids, backbone N-methylation, 8 NNAAs, head-to-tail cycles, disulfides, lactams, and **TBMB/TATA/DBMB 3-arm crosslinked bicycles**), **BoltzGen** target-conditioned binder generation, **14 hash-pinned atomistic tools** (`RDKit`, `Boltz-2`, `GFN-xTB`, `P2Rank`, `DiffDock`, `AMBER ff14SB/TLEaP + OpenMM`, `Vina`, `CPMP`), and **Four-Stage Deterministic Physics Validators**.

---

## 🏗️ Dual-Engine Agent Architecture & 100% LLM Freedom

PepPilot **never locks you into a proprietary cloud agent or commercial model API**:

```mermaid
flowchart TB
    subgraph L0["Any Underlying LLM (100% Swappable — Cloud or Local On-Premise)"]
        LLM1["DeepSeek-V3 / V4 / R1<br/>(Official API or Volcengine Ark)"]
        LLM2["Local vLLM / SGLang / Ollama<br/>(Qwen3, Llama-3.3, DeepSeek-Distill)"]
        LLM3["OpenAI GPT / Anthropic Claude<br/>(Direct or OpenRouter)"]
    end

    subgraph L1["Dual Open-Source Agent Runtimes"]
        R1["Engine A: Open-Source Codex CLI (`openai/codex`)<br/>Reads `AGENTS.md` + Connects via MCP 2025-11-25 stdio"]
        R2["Engine B: Standalone Python `PepPilotAgent`<br/>`peppilot agent '...'` + `ResilientLLMClient` Failover"]
    end

    subgraph L2["PepPilot Scientific OS Kernel (`peppilot-mcp` — 20 Tools & 19 Skills)"]
        K1["BILN ↔ HELM Compiler<br/>L/D, N-Me, NNAAs, TBMB Bicycles"]
        K2["12-DB Public Peptide Hub<br/>CycPeptMPDB · DBAASP · ChEMBL"]
        K3["De Novo BoltzGen +<br/>Tobit-GP Pareto Optimizer"]
        K4["4-Layer Causal Memory +<br/>ATMS Rollback & SHA-256 Lineage"]
    end

    subgraph L3["Two-Tier Controlled Execution & 4-Stage Deterministic Physics Gates"]
        B["Two-Tier Broker (`exploratory_template` Slots vs `production_qualified` Gate)"]
        T["14 Atomistic Engines: RDKit · Boltz-2 · GFN-xTB · P2Rank · DiffDock · AMBER/TLEaP · OpenMM · Vina · CPMP · ESM-2"]
        V["4-Stage Validators: `graph/1.0` · `conformer_geometry/1.0` · `complex_interface/1.0` · `md_stability/1.0`"]
    end

    L0 --> L1 --> L2 --> B --> T --> V --> K4
```

### Switching Underlying LLMs (Zero Vendor Lock-In)

- **Mode A — Pure Python Native Agent (`peppilot agent`)**:
  ```bash
  # 1. Local vLLM / Ollama (e.g. Qwen3-32B, $0 cost, 100% air-gapped on-premise)
  peppilot agent "Compile cyclo(G-dA-meL-V-P-Aib-F) and propose 6 PAMPA-optimized variants" \
    --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-32B

  # 2. DeepSeek Official or Volcengine Ark (with automatic transient-error failover)
  peppilot agent "Search CycPeptMPDB for N-methylated cyclic hexapeptides with PAMPA > -5.0" \
    --base-url https://api.deepseek.com/v1 --model deepseek-chat --api-key-env DEEPSEEK_API_KEY
  ```
- **Mode B — Open-Source Codex CLI (`codex` + `peppilot-mcp`)**:
  Configure any custom `[model_providers.*]` (`base_url`, `env_key`) in `~/.codex/config.toml`, run `peppilot mcp --install-codex`, and launch `codex` inside the repository.

---

## 🛠️ Complete Inventory: Underlying Atomistic Tools (14 Domain Engines + 20 MCP Tools)

PepPilot strictly separates **`execution_status`** (process ran) from **`artifact_validation_status`** (SHA-256 manifest verified) and **`scientific_validation_status`** (independent physics validator passed).

### A. 14 Hash-Pinned Atomistic Peptide Computation Tools (`peppilot catalog`)

| Stage | Registered Tool Name | Underlying Engine | Scientific Contract & Physical Output |
| :--- | :--- | :--- | :--- |
| **1. Covalent Topology** | `build_crosslinked_peptide_topology` | **RDKit** (`2025.9+`) | Authoritative atomistic graph, caps (`Ac`/`NH2`), formal charges (`+1` sulfonium / pH microstates), chirality & crosslinks (`TBMB`/`TATA`/disulfide) |
| **2a. Distance-Geometry Ensemble** | `generate_rdkit_conformer_ensemble` | **RDKit ETKDGv3** | Macrocycle-aware distance-geometry 3D conformer sampling (`~200` raw conformers for $K=10$) |
| **2b. Neural Ensemble** | `generate_boltz_conformer_ensemble` | **Boltz-2** | Diffusion 3D coordinate proposals projected strictly onto the authoritative RDKit chemical graph |
| **2c. Complex Folding** | `predict_cyclic_peptide_structure` | **Boltz-2** (`cyclic: true`) | Head-to-tail cyclic monomer or target-peptide complex mmCIF prediction |
| **3a. Semiempirical QM** | `optimize_conformer_ensemble_with_xtb` | **GFN2-xTB** (`ALPB`) | Two-stage (`normal` → `tight`) implicit-solvent quantum mechanical geometry optimization with restartable checkpoints |
| **3b. Geometric Clustering** | `validate_cluster_select_conformers` | **RDKit + RMSD** | Heavy-atom RMSD deduplication, bond/clash validation, and farthest-point diversity selection |
| **3c. Ensemble Export** | `export_structure_ensemble` | **PepPilot Exporter** | Final $K$-representative PDB, SDF, energy CSV, and hash-bound stage manifest |
| **4a. Receptor Cleanup** | `prepare_receptor` | **BioPython / PDBFixer** | Chain-scoped polymer retention, missing-residue audit, and AMBER-compatible receptor PDB |
| **4b. Pocket Hypotheses** | `detect_pockets` | **P2Rank** | Druggable/peptide surface pocket centroids and score hypotheses |
| **5. Global Docking** | `diffdock_screen` | **DiffDock** | Global blind diffusion docking mapped to P2Rank pockets with pre-relaxation chemistry filtering |
| **6a. Scaffold RESP Seal** | `parameterize_tbmb_scaffold` | **AmberTools (`tleap`)** | Seals reviewer-approved multi-conformer RESP charges (`MSU/NMU/CMU/TMB`) and crosslink `frcmod` into a SHA-256 bundle |
| **6b. Restrained Relaxation** | `relax_complexes` | **AMBER ff14SB + OpenMM** | Sequence-specific `tleap` assembly (explicit `SD-CM` covalent bonds) + GPU/CPU OpenMM restrained energy/force relaxation |
| **7. Local Rescoring** | `vina_refine` | **AutoDock Vina + Meeko** | Pose-centered `--score_only` and `--local_only` refinement over OpenMM-relaxed complexes |
| **8. Membrane Permeability** | `predict_cyclic_peptide_permeability` | **CPMP** | Deep-learning PAMPA, Caco-2, RRCK, and MDCK permeability prediction for cyclic SMILES |

*(Plus multi-replica restartable 1 ns-segmented OpenMM NPT production MD in `tools/our_tools/tbmb_md_{stage_a,build,minimize,equilibrate,production}.py`, governed by `production_gate` admission).*

### B. Exposed MCP `2025-11-25` Toolset (20 Agent Tools)

| Functional Plane | MCP Tool Names (`peppilot_*`) |
| :--- | :--- |
| **BILN/HELM & Pre-Gate** | `peppilot_compile_notation`, `peppilot_score_developability` |
| **12-DB Public Peptide Hub** | `peppilot_list_public_dbs`, `peppilot_query_public_db` |
| **Target Audit & De Novo / Pareto** | `peppilot_assess_target_pdb`, `peppilot_prepare_boltzgen_spec`, `peppilot_enumerate_modifications`, `peppilot_propose_pareto_batch` |
| **4-Stage Physics Validators** | `peppilot_validate_stage` (`graph/1.0`, `conformer_geometry/1.0`, `complex_interface/1.0`, `md_stability/1.0`) |
| **2-Tier Controlled Job Broker** | `peppilot_catalog_domain_tools`, `peppilot_job_profiles`, `peppilot_job_submit`, `peppilot_job_manage` |
| **Heavy-CLI Plug-and-Play Skills** | `peppilot_search_skills`, `peppilot_read_skill`, `peppilot_run_skill` |
| **Epistemic, Causal Memory & Lineage** | `peppilot_epistemic_claim`, `peppilot_causal_memory`, `peppilot_fork_audit`, `peppilot_backtrack_lineage` |

---

## 🧩 Curated Peptide Skills Catalog & Provenance (19 Modules, Zero Bloat)

Every skill in `skills/` is curated exclusively for peptide/structural discovery. **7 core skills follow the self-contained *"Light-Prompt, Heavy-CLI"* standard** (`SKILL.md` + `scripts/*.py` supporting `--describe` introspection, `ProcessScope` isolation, and portable copy-paste use in Claude Code, Codex, Cursor, or OpenHands):

| Skill ID | Type | Provenance / Architectural Origin | Core Capability |
| :--- | :--- | :--- | :--- |
| **`biln-helm-compiler`** | ⚡ **Heavy-CLI** (`scripts/run.py`) | **PepPilot Native** *(inspired by Boehringer-Ingelheim `pyPept` BILN & Pistoia `HELM v2`)* | Bidirectional BILN ↔ HELM compilation, L/D, N-Me, 8 NNAAs, macrocycles & TBMB bicycles → RDKit graph + bRo5 developability |
| **`de-novo-macrocycle-design`** | ⚡ **Heavy-CLI** (`scripts/run.py`) | **PepPilot Native** *(integrating MIT `BoltzGen` YAML spec + authoritative RDKit projection)* | Target-hotspot conditioned cyclic/disulfide/TBMB-bicyclic binder generation & chemical graph projection |
| **`pareto-lead-optimization`** | ⚡ **Heavy-CLI** (`scripts/run.py`) | **PepPilot × BioMA-Infra** *(inspired by Merck `PepThink-R1`, AstraZeneca `PepINVENT` & CMU `Pepti-Agent`)* | Anchor-protected N-methylation, D-AA protease shielding, NNAA bioisosteres + Heteroscedastic Tobit-EI GP batch selection |
| **`four-stage-physics-validator`** | ⚡ **Heavy-CLI** (`scripts/run.py`) | **PepPilot × BioMA-Peptide** *(extended with Adaptyv Bio structure-QC metrics)* | Deterministic `graph/1.0`, `conformer_geometry/1.0`, `complex_interface/1.0`, and `md_stability/1.0` physics gates |
| **`public-peptide-db-retriever`** | ⚡ **Heavy-CLI** (`scripts/run.py`) | **PepPilot × OpenPepAtlas** *(12-database semantic & epistemic harmonization registry)* | Offline/online SAR retrieval across `CycPeptMPDB` (8,466 macrocycles), `DBAASP v3`, and `ChEMBL` with unit/assay guards |
| **`peptide-biophysics-gate`** | ⚡ **Heavy-CLI** (`scripts/screen_peptides.py`) | **BioMA-Infra Core** *(verified zero-dependency CPU biophysics filter)* | Net charge, Eisenberg $\alpha$-helical hydrophobic moment, Boman index, trypsin/chymotrypsin sites & hemolysis pre-filter |
| **`esm2-local-scorer`** | ⚡ **Heavy-CLI** (`scripts/score_esm2.py`) | **BioMA-Infra Core** *(Meta `ESM-2` local GPU/CPU PLL & embedding adapter)* | Zero-shot evolutionary pseudo-log-likelihood (PLL) mutation scoring with busy-GPU auto-fallback |
| **`crosslinked-peptide-structure`** | 📋 **Workflow SOP** (`SKILL.md` + 3 refs) | **BioMA-Peptide Core** *(validated 9-step dual-route conformer protocol)* | End-to-end RDKit + Boltz + GFN-xTB (`normal` → `tight`) crosslinked conformer ensemble SOP & stopping rules |
| **`tbmb-bicyclic-peptide-docking`** | 📋 **Workflow SOP** (`SKILL.md`) | **BioMA-Peptide Core** *(validated receptor-only TBMB bicycle screening SOP)* | RESP scaffold sealing, receptor cleanup, P2Rank, DiffDock, restrained AMBER/OpenMM relaxation & Vina rescoring |
| **`cyclic-peptide-structure`** | 📋 **Workflow SOP** | **BioMA-Peptide Core** | Boltz-based cyclic monomer & receptor-peptide complex folding guide |
| **`cyclic-peptide-permeability`** | 📋 **Workflow SOP** | **BioMA-Peptide Core** | CPMP PAMPA / Caco-2 / MDCK / RRCK permeability profiling guide |
| *+ 7 Structural Support SOPs* | 📋 **Workflow SOPs** | **BioMA-Peptide Core** | `target-structure-retrieval`, `binding-pocket-detection`, `protein-structure-reasoning`, `protein-sequence-engineering`, `protein-developability-screening`, `small-molecule-analysis`, `sequence-level-dna-analysis` |

---

## 🗄️ Harmonized Public Peptide Datasets (12 Databases + Epistemic Pitfall Guards)

PepPilot harmonizes **12 public peptide & macrocycle databases** (`peppilot dbs` / `peppilot_list_public_dbs`) with built-in **Epistemic Tiering (`E1` Surrogate → `E4` Enrichment → `E5` Quantitative Wet-Lab)** and **Assay-Pooling Pitfall Guards**:

| Database | Scale & Modality | Native Encoding | Primary Endpoints | Enforced Epistemic & Assay Pitfall Guard |
| :--- | :--- | :--- | :--- | :--- |
| **`CycPeptMPDB`** *(Local + Bundled Gold)* | **8,466** N-Me / cyclic / depsipeptide macrocycles | `HELM` + Isomeric `SMILES` | `PAMPA`, `Caco-2`, `MDCK`, `RRCK` ($\log P_e$) | Never pool passive `PAMPA` with transporter-confounded `Caco-2`/`MDCK` without assay stratification |
| **`DBAASP v3`** *(Local + Bundled)* | **22,000+** linear, cyclic, D-AA & disulfide AMPs | Modified `FASTA` + Intrachain Bonds | `MIC`, `MBC`, `HC50` (Hemolysis) | Require exact-MW conversion from $\mu\text{g/mL}$ to $\mu\text{M}$; cellular MIC $\neq$ target $K_d$ |
| **`GRAMPA`** | **51,345** peptide–bacterium pairs | Canonical/Amidated `FASTA` | $\log_{10}(\text{MIC }\mu\text{M})$ | Guard against cross-database (`APD` vs `DBAASP`) and cross-species negative transfer via CATE scoping |
| **`ChEMBL_Peptide`** *(Live REST)* | **45,000+** therapeutic peptide bioactivities | `HELM` + `SMILES` + ChEMBL ID | $K_d$, $K_i$, $IC_{50}$, $EC_{50}$ | Route $K_d/K_i/IC_{50}$ into disjoint `measurement_kind` buckets; preserve `<` and `>` censoring |
| **`PepBDB` / `Propedia v2.3` / `BioLiP2`** | **13k–40k+** 3D protein–peptide complexes | `mmCIF` / `PDB` + Interface Clusters | 3D Contacts, $\Delta\text{SASA}$, $K_d/K_i$ | Enforce cluster-disjoint splits (`check_split`) to eliminate family/homolog leakage |
| **`BDB` (Biopanning Data Bank)** | **3,200+** phage/mRNA display panning sets | Library `FASTA` (`C..C`, `3-Met`) + NGS Reads | Read Frequency / Enrichment | Tagged **`E4_screening_enrichment`** — phage read count is *never* treated as equilibrium $K_d$ (`E5`) |
| **`CyclicPepedia` / `THPdb2` / `BIOPEP` / `RCSB_UniProt`** | **1.2k–220k+** clinical & structural records | `HELM` / `mmCIF` / Swiss-Prot | Half-life, PK, Missing Loops | Preserve uncertain Swiss-Prot endpoints (`?`, `<`, `>`) via `feature_validation.py` |

---

## 📊 `PepPilot-Bench v1.0` Empirical Results

Reproducible in ~10 seconds on a single workstation via `peppilot bench --out-json benchmarks/results/peppilot_bench_v1_summary.json` (verified on Python `3.11.16`, RDKit `2026.03.1`, and **500 real wet-lab macrocycles from `CycPeptMPDB`**):

### Track B1 · Multi-Topology BILN ↔ HELM Compilation & Valence Trap Benchmark (`24` Topologies)
| Metric | Result | Scope Covered |
| :--- | :---: | :--- |
| **Valid Macrocycle & Bicycle RDKit Compilation** | **`20 / 20 (100.0%)`** | Linear, head-to-tail cyclic, disulfide, lactam, `DBMB` monocyclic, and `TBMB`/`TATA` 3-arm bicyclic (`+5` sulfonium & thioether) across pH `5.0–7.4` with `D-AA`, `N-Me`, and 8 `NNAAs` |
| **BILN ↔ HELM v2 Round-Trip `chemical_hash` & Isomeric SMILES Invariance** | **`20 / 20 (100.0%)`** | Zero stereocenter loss (`@H`/`@@H`) or ring-closure drift across format translations |
| **Adversarial Valence & Topology Trap Interception** | **`4 / 4 (100.0%)`** | Deterministically rejects `N-Me-Proline`, `N-Me-Hyp`, capped head-to-tail cycles, and non-Met/Cys TBMB anchors |

### Track B2 · Four-Stage Deterministic Physics Validator Gate Benchmark (`10` Controls & Adversarial Traps)
| Validator Stage | Valid Control Acceptance | Adversarial Defect Interception (`100%`) | False Accept Rate |
| :--- | :---: | :--- | :---: |
| **`graph/1.0`** | ✅ Pass | Intercepts single $L \to D$ stereocenter flip & formal charge mismatch | **`0.0%`** |
| **`conformer_geometry/1.0`** | ✅ Pass | Intercepts stretched covalent bonds (`>2.35 Å`), internal clashes & non-Pro cis-amides | **`0.0%`** |
| **`complex_interface/1.0`** | ✅ Pass | Intercepts inter-chain steric clashes (`<1.95 Å`) & out-of-pocket pose drift (`>12 Å`) | **`0.0%`** |
| **`md_stability/1.0`** | ✅ Pass | Intercepts dissociating trajectories across 3 MD replicas via pose-RMSD drift slope | **`0.0%`** |

### Track B3 · Real Wet-Lab `CycPeptMPDB` Censored Closed-Loop Permeability Optimization
*Protocol: `500` real experimental macrocycles from `CycPeptMPDB`, `10` random seeds × `4` DBTL rounds × `6` macrocycles/round starting from low-permeability hits, under realistic **30% lower-LOD PAMPA left-censoring** ($\log P_e \le -4.92$), targeting Top-10% high-permeability oral-like macrocycles ($\log P_e \ge -4.36$).*

| Closed-Loop Acquisition Policy | Mean Top-10% High-Permeability Hits Discovered | Relative Hit Gain | Mean Best Discovered PAMPA ($\log P_e$) |
| :--- | :---: | :---: | :---: |
| `Naive Drop-Censored GP` *(discards `< LOD` wells — survivorship bias)* | `1.00` | `0.43×` *(collapses)* | `-4.451` |
| `Random Search` *(uninformed uniform baseline)* | `2.30` | `1.00×` | `-4.254` |
| **`PepPilot Heteroscedastic Tobit-EI GP`** *(censoring-aware)* | **`4.10`** | **`1.78×` vs Random / `4.10×` vs Naive GP** | **`-4.265`** |

### Track B4 · Epistemic Governance, ATMS Poison Rollback & Anchor Integrity
- **Circular LLM Self-Echo Blocking**: **`100.0%`** (`e_support = 1.0`, tagged `CIRCULAR_NO_WEIGHT` — LLM prose can never self-certify scientific support).
- **ATMS Contaminated-Round Rollback**: **`100.0%`** automatic quarantine of downstream poisoned packets and exact analytical reset of affected claim martingales (`M_sup → 1.000`).
- **Bicyclic Crosslink Anchor Scrambling Rate**: **`0 / 80 (0.0%)`** across automated `N-Me`, `D-AA`, `NNAA`, and point-mutation enumerations.

---

## 🔌 Extensibility: Add New Chemistry, Skills, or Predictors in 5 Minutes

PepPilot is architected as an **open, modular scientific OS** with four clean extension points:

1. **Drop-In *"Light-Prompt, Heavy-CLI"* Skill (`skills/peppilot/<your-skill>/`)**:
   Create a folder with `SKILL.md` (YAML frontmatter `entrypoint: scripts/run.py`) and an executable `scripts/run.py` supporting `--describe` and JSON `stdin`. `PepPilot` auto-discovers it in `peppilot_search_skills` and executes it inside `ProcessScope` with automatic SHA-256 `journal.jsonl` & `lineage.json` receipts—zero server code changes required.
2. **Register Custom Non-Natural Monomers & Crosslinkers (`src/peppilot/chemistry/notation.py`)**:
   Append a 1-line monomer entry to `NNAA_MONOMERS` (e.g., $\beta$-amino acids, stapled alkenyl sidechains) or a multi-arm linker SMILES to `CROSSLINK_COMPONENTS` (e.g., `TBAB`, `DCA`), and it immediately works across BILN/HELM compilation, RDKit verification, and Pareto modification operators.
3. **Plug In Custom Surrogates / Structure Predictors (`peppilot.infra.world_model.SubprocessWorldModelAdapter`)**:
   Wrap any external GPU predictor (e.g., ` ESM-3`, `Chai-1`, `LigandMPNN`, custom Chemprop QSAR) over JSON-stdio without polluting PepPilot's core dependencies.
4. **Add Stage-Specific Physics Validators (`src/peppilot/validators/suite.py`)**:
   Register a deterministic function `(root, refs, identity) -> verdict` in `VALIDATOR_REGISTRY` and reference its name in any operator job profile.

---

## 🚀 Quickstart

```bash
# 1. Clone & install
git clone https://github.com/YuyangSunshine/bioma-peptide.git
cd bioma-peptide
pip install -e ".[peptide,dev]"

# 2. Audit environment, 14 atomistic engines, 19 skills & 12 public DBs
peppilot doctor

# 3. Compile a TBMB bicyclic peptide from BILN & run bRo5 / protease pre-gate
peppilot compile "ac-G-M-N-S-Q-W-R-S-M-K-V-Q-L-V-A-M-nh2@TBMB(2,9,16)" --pH 7.4 --developability

# 4. Query experimental N-methylated macrocycles from CycPeptMPDB
peppilot dbs --query-db cycpeptmpdb --assay PAMPA --min-log-pe -5.0 --limit 5

# 5. Bind to Open-Source Codex CLI (or run `peppilot agent "..."` with any LLM)
peppilot mcp --install-codex
codex

# 6. Reproduce PepPilot-Bench v1.0 & run the 104+ pytest suite
peppilot bench
pytest tests/peptide -q
```

## 📄 License

Released under the **MIT License**.
