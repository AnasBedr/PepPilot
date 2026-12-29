<div align="center">

<img src="docs/assets/peppilot_logo.png" alt="PepPilot Logo" width="160" />

# PepPilot

**The Open-Source, Evidence-Grounded Scientific Agent OS for Linear Peptides, Macrocycles & Crosslinked Bicyclic Peptides**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](#quickstart)
[![MCP 2025-11-25](https://img.shields.io/badge/MCP-2025--11--25_25_Tools-00A67E.svg)](#complete-underlying-tools-inventory-14-atomistic-engines--25-mcp-tools)
[![Agent Base](https://img.shields.io/badge/Agent_Base-OpenAI_Codex_CLI_%7C_Native_Python-FF6B35.svg)](#dual-engine-agent-architecture--100-llm-freedom)
[![LLM Agnostic](https://img.shields.io/badge/LLM-DeepSeek_%7C_Qwen_vLLM_%7C_Claude_%7C_GPT-purple.svg)](#switching-underlying-llms-zero-vendor-lock-in)
[![Skills](https://img.shields.io/badge/Peptide_Skills-25_Unified_(10_Native_+_5_Adapters)-9B59B6.svg)](#unified-3-tier-skills-catalog-honest-maturity-classification)

[**中文文档 (`README_zh.md`)**](README_zh.md) · [**Contributing & Open Bounties (`CONTRIBUTING.md`)**](CONTRIBUTING.md) · [**Codex Charter (`AGENTS.md`)**](AGENTS.md) · [**30s Quickstart Script**](examples/quickstart_pipeline.py) · [**Engine Contracts**](docs/peptide/README.md) · [**Container Spec**](containers/peppilot/Dockerfile)

</div>

---

## 🌟 What is PepPilot?

Most biological LLM agents chain together scripts and treat **`exit_code == 0` as scientific truth**—corrupting $L/D$ stereocenters in cyclic SMILES, mutating crosslink anchors, pooling incompatible $K_d$/MIC/PAMPA units, or failing on `<`/`>` censored assay readouts.

**PepPilot** (`peppilot`) is a **zero-vendor-lock-in, open-source Peptide Discovery Operating System** that unifies **11 premier open-source peptide/protein design ecosystems** with **fail-closed physical chemistry verification and causal scientific memory**:

1. **Dual Open-Source Agent Runtimes (100% Swappable LLMs)**:
   - Run natively inside the open-source **OpenAI Codex CLI** (`openai/codex`, Apache-2.0 local terminal harness via `peppilot-mcp` + `AGENTS.md`) or **Claude Code**;
   - OR run standalone via **PepPilot's pure-Python `PepPilotAgent`** (`peppilot agent "..."`) connected to **any OpenAI-compatible LLM** (*DeepSeek-V3/V4/R1, local air-gapped vLLM/SGLang/Ollama Qwen3/Llama-3.3, Claude, or GPT*).
2. **Epistemic, Causal Memory & Surrogate Closed-Loop Kernel** (100% pure Python stdlib):
   - Tamper-evident SHA-256 hash-chained `ScientificJournal` + `LineageGraph` DAG provenance;
   - **4-Layer Causal Scientific Memory** (`Working → Episodic → Semantic → Procedural` with Doubly Robust Catoni-AIPW gating);
   - **Anytime-Valid Tobit Sequential $e$-Values** + dependency-directed **ATMS Rollback** of contaminated rounds + **Heteroscedastic Tobit-EI Gaussian Processes** for `<`/`>` censored assays.
3. **Full-Lifecycle Peptide, Macrocycle & Bicyclic Chemistry + Integrated Open-Source Ecosystem**:
   - Forward **BILN ↔ HELM v2** compilation (`322+` monomers from **Boehringer-Ingelheim `pyPept`** + **TBMB/TATA/DBMB 3-arm crosslinked bicycles**) AND reverse **SMILES → Monomer/Ring Graph Decomposition** (**DFW Lab `cyclicpeptide`**);
   - Target-conditioned de novo generation (**MIT `BoltzGen`**, **`BindCraft`**, **`Rosetta GenKIC`**, **Adaptyv Bio `RFdiffusion / LigandMPNN / Chai-1 / Protein-QC`**);
   - Anchor-protected medicinal chemistry optimization via **Tobit-EI GP**, **Multi-Step MCTS** (**MacromNex `highplay_mcp`**), and **CHUCKLES Masked Inpainting** (**AstraZeneca `PepINVENT`**);
   - Literature-backed **Fmoc-SPPS & Cyclization Synthesis Planning** (**MIT `ndharms/peptide-agent` 980-record experimental corpus**) + **14 hash-pinned atomistic engines** (`RDKit`, `Boltz-2`, `GFN2-xTB`, `P2Rank`, `DiffDock`, `AMBER ff14SB/TLEaP + OpenMM`, `Vina`, `CPMP`) gated by **Four-Stage Deterministic Physics Validators**.

---

## 🏗️ Dual-Engine Agent Architecture & 100% LLM Freedom

<p align="center">
  <img src="docs/assets/peppilot_architecture_en.svg" alt="PepPilot Full-Stack Architecture" width="100%" />
</p>

### Switching Underlying LLMs (Zero Vendor Lock-In)

```bash
# 1. Pure Local On-Premise vLLM / Ollama (e.g. Qwen3-32B, $0 API cost, zero cloud dependency)
peppilot agent "Compile ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8), run MCTS depth-3 optimization, and plan Fmoc-SPPS synthesis" \
  --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-32B

# 2. DeepSeek Official or Volcengine Ark
peppilot agent "Search CycPeptMPDB for N-methylated macrocycles with PAMPA > -5.0 and decompose top SMILES" \
  --base-url https://api.deepseek.com/v1 --model deepseek-chat --api-key-env DEEPSEEK_API_KEY

# 3. Open-Source Codex CLI (`codex` + custom `[model_providers.*]` in ~/.codex/config.toml)
peppilot mcp --install-codex
codex
```

---

## 🧩 Unified 3-Tier Skills Catalog (Honest Maturity Classification)

PepPilot enforces **one unified `skills/` architecture** (zero opaque hash folders or static JSON registries) and **honestly separates heavy native engines from lightweight protocol adapters and open co-building bounties** (see [`skills/README.md`](skills/README.md) & [`CONTRIBUTING.md`](CONTRIBUTING.md)):

### Tier 1 — Native Executable Peptide Engines (`skills/native/` · `10` Heavy-CLI Skills)
*Backed by substantial local chemistry, physics, or ML engines in `src/peppilot/` (`--describe` + JSON `stdin` + SHA-256 receipts):*

| Skill ID (`skills/native/`) | Core Engine Module & Provenance | Real Local Computation Performed |
| :--- | :--- | :--- |
| **`tbmb-bicyclic-docking`** | [`src/peppilot/engines/tbmb_bicyclic_docking.py`](src/peppilot/engines/tbmb_bicyclic_docking.py) & [`tbmb_parameter_source.py`](src/peppilot/engines/tbmb_parameter_source.py) *(515 KB)* | 3-arm `TBMB/TATA/DBMB` bicyclic scaffold AMBER RESP force-field sealing (`MSU/TMB`), receptor/pocket QC, `DiffDock/Vina` & `OpenMM` MD contracts |
| **`crosslinked-peptide-structure`** | [`src/peppilot/engines/crosslinked_peptide_structure.py`](src/peppilot/engines/crosslinked_peptide_structure.py) & [`_crosslinked_impl/`](src/peppilot/engines/_crosslinked_impl) *(173 KB)* | Atomistic covalent crosslinked topology + 3D `RDKit ETKDGv3` conformer ensemble embedding, geometry/chirality gates & `Boltz-2 / GFN2-xTB` stages |
| **`pocket-macrocycle-docking`** | [`src/peppilot/design/pocket_docking.py`](src/peppilot/design/pocket_docking.py) *(35.6 KB, PepPilot Native)* | 3D thioether & internal-Cys lariat macrocycle builder (`L/D`, `N-Me`, pH 7.4 ionization) + 128-pose cavity clash-clearing & `ProLIF` optimization |
| **`biln-helm-compiler`** | [`src/peppilot/chemistry/notation.py`](src/peppilot/chemistry/notation.py) *(44.5 KB, × Boehringer-Ingelheim [`pyPept`](https://github.com/Boehringer-Ingelheim/pyPept) 322 monomers)* | Deterministic bidirectional `BILN ↔ HELM v2` compiler for L/D, N-Me, NNAAs, macrocycles & `TBMB/TATA/DBMB` 3-arm bicycles → RDKit graph & bRo5 |
| **`four-stage-physics-validator`** | [`src/peppilot/validators/suite.py`](src/peppilot/validators/suite.py) *(27.4 KB, PepPilot Native)* | Deterministic `RDKit` chirality, bond-length, trans-amide ($\omega$), heavy-atom clash, interface, and MD stability gates |
| **`pareto-lead-optimization`** | [`src/peppilot/design/generators.py`](src/peppilot/design/generators.py) & [`gaussian_process.py`](src/peppilot/infra/world_model/gaussian_process.py) *(61 KB)* | Crosslink-anchor-locked monomer enumeration + censoring-aware Heteroscedastic **Tobit-EI Gaussian Process** batch optimization |
| **`esm2-local-scorer`** | [`skills/native/esm2-local-scorer/scripts/score_esm2.py`](skills/native/esm2-local-scorer/scripts/score_esm2.py) *(8.2 KB, Meta `ESM-2`)* | Local GPU/CPU evolutionary pseudo-log-likelihood ($\Delta\text{LL}$) zero-shot peptide mutation scoring |
| **`peptide-biophysics-gate`** | [`skills/native/peptide-biophysics-gate/scripts/screen_peptides.py`](skills/native/peptide-biophysics-gate/scripts/screen_peptides.py) *(6.4 KB)* | Zero-dependency CPU net charge, Eisenberg hydrophobic moment, trypsin/chymotrypsin cleavage, and hemolysis pre-filter |
| **`cyclicpeptide-graph-analyzer`** | [`src/peppilot/ecosystem.py`](src/peppilot/ecosystem.py) *(× DFW Lab [`cyclicpeptide`](https://github.com/dfwlab/cyclicpeptide))* | Reverse cyclic/branched peptide SMILES → monomer boundary, N-methylation, CIP stereocenter & macrocycle ring-size graph decomposition |
| **`public-peptide-db-retriever`** | [`src/peppilot/datasets/hub.py`](src/peppilot/datasets/hub.py) *(21.7 KB, PepPilot Native)* | Unit-, censoring-, and assay-guarded SAR retrieval across `CycPeptMPDB` (8,466 macrocycles), `DBAASP v3`, and `ChEMBL` |

### Tier 2 — Ecosystem Protocol & Corpus Adapters (`skills/adapters/` · `5` Executable Adapters)
*Executable CLI adapters generating validated specs/XMLs for external engines or fast heuristic pre-exploration:*

| Adapter ID (`skills/adapters/`) | Upstream Ecosystem | Scope & Honest Boundary |
| :--- | :--- | :--- |
| **`boltzgen-macrocycle-adapter`** | MIT [`HannesStark/boltzgen`](https://github.com/HannesStark/boltzgen) | Generates hotspot-conditioned cyclic/disulfide/TBMB `BoltzGen` YAML specs verified against RDKit topology |
| **`rosetta-bindcraft-adapter`** | MacromNex `rosetta_kic_mcp` & [`BindCraft`](https://github.com/martinpacesa/BindCraft) | Generates RosettaScripts `GenKIC` / `PeptideCyclizeMover` XMLs and `BindCraft` cyclic-peptide binder JSON configs |
| **`pepinvent-chuckles-adapter`** | AstraZeneca [`MolecularAI/PepINVENT`](https://github.com/MolecularAI/PepINVENT) | Searches 322 `pyPept` monomers and formats masked slots (`?`) into `PepINVENT` CHUCKLES strings & RL configs |
| **`spps-synthesis-rag-adapter`** | MIT [`ndharms/peptide-agent`](https://github.com/ndharms/peptide-agent) *(980 records)* | Fmoc-SPPS difficult-coupling/cyclization route heuristics + experimental synthesis precedent retrieval |
| **`mcts-heuristic-explorer`** | MacromNex [`highplay_mcp`](https://github.com/MacromNex/highplay_mcp) | Fast bRo5/N-Me/chiral heuristic UCT tree explorer *(Open Bounty #2 in [`CONTRIBUTING.md`](CONTRIBUTING.md) upgrades rollouts to full 3D physics)* |

### Tier 3 — Upstream Community Reference SOPs (`skills/community/adaptyvbio/` · `10` Skills) & Open Bounties
- **10 Reference SOPs from Adaptyv Bio [`adaptyvbio/protein-design-skills`](https://github.com/adaptyvbio/protein-design-skills) (MIT)**: `protein-qc`, `binder-design`, `boltzgen`, `bindcraft`, `chai`, `ligandmpnn`, `proteinmpnn`, `rfdiffusion`, `ipsae`, `cell-free-expression`.
- **5 Open Co-Building Bounties ([`CONTRIBUTING.md`](CONTRIBUTING.md))**: GPU `Boltz-2 + OpenMM` induced-fit loop for all 10 `AnewDesignBench` cyclic peptide tasks, physics-rollout MCTS, stapled-peptide/peptoid RESP bundles, new `Tier 1` ADMET/MS skills, and `PepPilot-Reasoner` trajectory distillation.

---

## 🛠️ Complete Underlying Tools Inventory: 14 Atomistic Engines + 25 MCP Tools

### A. 14 Hash-Pinned Atomistic Peptide Computation Tools (`peppilot catalog`)

| Stage | Registered Tool | Underlying Engine | Enforced Scientific Contract |
| :--- | :--- | :--- | :--- |
| **1. Covalent Topology** | `build_crosslinked_peptide_topology` | **RDKit** (`2025.9+`) | Authoritative atomistic graph, caps (`Ac`/`NH2`), pH microstate charges (`+1` sulfonium), chirality & `TBMB`/`TATA`/disulfide crosslinks |
| **2. Conformer & Complex Sampling** | `generate_rdkit_conformer_ensemble`<br/>`generate_boltz_conformer_ensemble`<br/>`predict_cyclic_peptide_structure` | **RDKit ETKDGv3**<br/>**Boltz-2** | Macrocycle distance-geometry + Boltz-2 diffusion 3D proposals projected strictly onto the authoritative RDKit chemical graph |
| **3. Semiempirical QM & Clustering** | `optimize_conformer_ensemble_with_xtb`<br/>`validate_cluster_select_conformers`<br/>`export_structure_ensemble` | **GFN2-xTB (`ALPB`)**<br/>**RDKit RMSD** | Two-stage (`normal` → `tight`) implicit-solvent QM geometry optimization, restartable checkpoints & RMSD farthest-point clustering |
| **4–5. Receptor, Pocket & Docking** | `prepare_receptor` · `detect_pockets` · `diffdock_screen` | **BioPython** · **P2Rank** · **DiffDock** | Chain/cofactor-scoped receptor cleanup, pocket centroid hypotheses & global blind docking |
| **6–7. RESP Force-Field Relaxation & Vina** | `parameterize_tbmb_scaffold`<br/>`relax_complexes` · `vina_refine` | **AmberTools `tleap`**<br/>**OpenMM (`ff14SB`)** · **Vina** | Reviewer-approved multi-conformer RESP bundle (`MSU/NMU/CMU/TMB`), explicit `SD-CM` bond assembly, OpenMM relaxation & local Vina rescoring |
| **8. Permeability & Segmented MD** | `predict_cyclic_peptide_permeability`<br/>`tbmb_md_production` *(admission-gated)* | **CPMP**<br/>**OpenMM CUDA/CPU** | PAMPA/Caco-2/MDCK/RRCK permeability + 3-replica 1 ns-segmented hash-checked NPT molecular dynamics |

### B. 25 MCP `2025-11-25` Tools (`peppilot-mcp`)

| Functional Plane | MCP Tool Names (`peppilot_*`) |
| :--- | :--- |
| **Forward & Reverse Chemistry** | `peppilot_compile_notation`, `peppilot_reverse_decompose_smiles`, `peppilot_score_developability` |
| **12-DB Public Peptide Hub** | `peppilot_list_public_dbs`, `peppilot_query_public_db` |
| **De Novo, 3D Pocket Macrocycle, Pareto GP, MCTS & SPPS** | `peppilot_assess_target_pdb`, `peppilot_prepare_boltzgen_spec`, `peppilot_build_pocket_macrocycle`, `peppilot_enumerate_modifications`, `peppilot_propose_pareto_batch`, `peppilot_mcts_optimize`, `peppilot_synthesis_plan`, `peppilot_ecosystem_bridge` |
| **4-Stage Physics Validators** | `peppilot_validate_stage` (`graph/1.0`, `conformer_geometry/1.0`, `complex_interface/1.0`, `md_stability/1.0`) |
| **2-Tier Controlled Job Broker** | `peppilot_catalog_domain_tools`, `peppilot_job_profiles`, `peppilot_job_submit`, `peppilot_job_manage` |
| **Heavy-CLI Plug-and-Play Skills** | `peppilot_search_skills`, `peppilot_read_skill`, `peppilot_run_skill` |
| **Epistemic, Causal Memory & Lineage** | `peppilot_epistemic_claim`, `peppilot_causal_memory`, `peppilot_fork_audit`, `peppilot_backtrack_lineage` |

---

## 🗄️ Harmonized Public Peptide Datasets & Community Benchmarks

### 1. 12 Public Peptide Databases with Epistemic & Assay-Pooling Guards (`peppilot dbs`)

| Database | Scale & Modality | Native Encoding | Primary Endpoints | Enforced Epistemic & Assay Pitfall Guard |
| :--- | :--- | :--- | :--- | :--- |
| **`CycPeptMPDB`** | **8,466** N-Me / cyclic / depsipeptide macrocycles | `HELM` + `SMILES` | `PAMPA`, `Caco-2`, `MDCK`, `RRCK` | Never pool passive `PAMPA` with efflux-affected `Caco-2`/`MDCK` without assay stratification |
| **`DBAASP v3`** | **22,000+** linear, cyclic, D-AA & disulfide AMPs | Modified `FASTA` + Bonds | `MIC`, `MBC`, `HC50` (Hemolysis) | Convert $\mu\text{g/mL} \to \mu\text{M}$ via exact MW; cellular MIC $\neq$ target $K_d$ |
| **`GRAMPA`** | **51,345** peptide–bacterium pairs | `FASTA` | $\log_{10}(\text{MIC }\mu\text{M})$ | Guard against cross-DB (`APD` vs `DBAASP`) and cross-species negative transfer via CATE scoping |
| **`ChEMBL_Peptide`** | **45,000+** therapeutic peptide bioactivities | `HELM` + `SMILES` | $K_d$, $K_i$, $IC_{50}$, $EC_{50}$ | Disjoint `measurement_kind` routing; lossless preservation of `<` and `>` censoring |
| **`PepBDB` / `Propedia v2.3` / `BioLiP2`** | **13k–40k+** 3D protein–peptide complexes | `mmCIF` / `PDB` | 3D Contacts, $\Delta\text{SASA}$, $K_d/K_i$ | Cluster/family-disjoint split checker (`peppilot.jobs.data.check_split`) prevents homolog leakage |
| **`BDB` (Biopanning Data Bank)** | **3,200+** phage/mRNA display sets (`C..C`, `3-Met`) | Library `FASTA` + Reads | Panning Enrichment / NGS Reads | Tagged **`E4_screening_enrichment`** — phage read frequency is *never* treated as equilibrium $K_d$ (`E5`) |
| **`CyclicPepedia` / `THPdb2` / `BIOPEP` / `RCSB_UniProt`** | **1.2k–220k+** clinical & crystal structures | `HELM` / `mmCIF` / Swiss-Prot | PK Half-Life, Missing Loops | Preserve uncertain Swiss-Prot endpoints (`?`, `<`, `>`) via `feature_validation.py` |

### 2. Compatible Public Evaluation & Benchmark Datasets

Rather than inventing synthetic toy benchmarks, PepPilot connects directly to established community benchmarks via its lossless data & split-leakage contracts (`src/peppilot/jobs/data.py`):
- **Macrocycle Permeability & Oral Developability**: [`CycPeptMPDB`](http://cycpeptmpdb.com/) (PAMPA / Caco-2 / MDCK regression & censored hit discovery) and **Merck `PepThink-R1` CycPeptMPDB LogD/MRT/SIF splits**;
- **Structure-Guided Cyclic Peptide & Binder Design**: [`PepBDB`](http://huanglab.phys.hust.edu.cn/pepbdb/), [`Propedia v2.3`](http://bioinfo.dcc.ufmg.br/propedia2/), **AlphaFold-Cyclic / `BoltzGen` macrocycle complex recovery sets**, and [`AnewDesignBench`](https://huggingface.co/datasets/AnewLabs/AnewDesignBench) cyclic peptide tasks;
- **Antimicrobial & Multi-Property Optimization**: [`GRAMPA`](https://github.com/zswitten/Antimicrobial-Peptides), [`DBAASP v3`](https://dbaasp.org/) (potency × hemolysis selectivity), and **CMU `Pepti-Agent` solubility / non-hemolysis / non-fouling multi-objective tasks**.

### 3. Multi-Model 4-Arm Zero-Leakage Ablation on Official `AnewDesignBench` Macrocyclic Peptide Tasks

Leveraging PepPilot's **100% swappable LLM runtime**, we ran a **strictly zero-leakage, Apples-to-Apples 4-arm controlled ablation** across **4 live LLM backbones** (`DeepSeek-V4-Pro`, `GLM-5.4`, `Kimi-K3.1-Pro`, and `DeepSeek-V4.1-Flash`) on both public thioether-closed (`C–S–C`) macrocyclic peptide tasks in [`AnewLabs/AnewDesignBench`](https://huggingface.co/datasets/AnewLabs/AnewDesignBench), graded blindly by the **unmodified official `tests/runtime/scorer.py::measure` verifier** (`RDKit` + `ProLIF 2.2.3`, **0–40 offline static interaction points**; script: [`examples/evaluate_anewdesignbench_peptides.py`](examples/evaluate_anewdesignbench_peptides.py), full 4-model × 4-arm scorecard: [`examples/results/anewdesignbench_peptide_ablation.json`](examples/results/anewdesignbench_peptide_ablation.json)):

- **Strict Fairness & Zero-Leakage Protocol**:
  - **Zero Reference / Selection Leakage**: No arm ever accesses `tests/reference/` (`PermissionError` barrier enforced at runtime). Multi-sample `Arm 3 (Best-of-4)` and `Arm 4 (PepPilot Agent)` select their single final `candidate.mae` **strictly by local `environment/data/` physical feedback** before invoking `scorer.py::measure` **exactly once**.
  - **Matched 3D Pose Optimizer (`Arm 2` vs `Arm 3` vs `Arm 4`)**: `Arm 2` (`One-Shot LLM`), `Arm 3` (`Best-of-4 LLM`, no closed-loop feedback), and `Arm 4` (`PepPilot Closed-Loop Agent`, stock 25-tool `PepPilotMCPServer`, `max_steps=8`) all share the **exact same native physiological-pH 3D macrocycle conformer & pocket pose optimizer** (`src/peppilot/design/pocket_docking.py` supporting L/D chirality, N-methylation, and internal-Cys lariat thioethers)—isolating the pure gain of PepPilot's multi-turn closed-loop reasoning.

| Swappable LLM Backbone | `Arm 1`: Bare Centroid<br/>*(No Pose Opt)* | `Arm 2`: 1-Shot +<br/>**Same 3D Pose Opt** | `Arm 3`: Best-of-4 +<br/>**Same 3D Pose Opt** | **`Arm 4`: `PepPilot` Agent (Mean / 40)**<br/>*(BRD4 · IL-1$\beta$ · Mean Contact Recall)* |
| :--- | :---: | :---: | :---: | :---: |
| **`DeepSeek-V4-Pro`** *(Official `deepseek-v4-pro`)* | `0.00 / 40.0`<br/>*(100% valid · `-1880` clash)* | `10.67 / 40.0`<br/>*(26.7% recall · `0.0` clash)* | `10.67 / 40.0`<br/>*(26.7% recall · `0.0` clash)* | **`18.00 / 40.0`** 🏆 *(**`+68.8%`** vs Arm 3 · `0.0` clash)*<br/>*(BRD4 **`20.00`** [6/12] · IL-1$\beta$ **`16.00`** 🏆 [6/15 lariat] · **45.0% recall**)* |
| **`GLM-5.4`** *(Volcengine Ark `glm-5-4-261123`)* | `0.00 / 40.0`<br/>*(100% valid · `-2170` clash)* | `10.33 / 40.0`<br/>*(25.8% recall · `0.0` clash)* | `8.33 / 40.0`<br/>*(30.8% recall · `-10` clash)* | **`15.00 / 40.0`** *(**`+80.0%`** vs Arm 3 · **`+45.2%`** vs Arm 2 · `0.0` clash)*<br/>*(BRD4 `16.67` [5/12 lariat] · IL-1$\beta$ **`13.33`** [5/15] · **37.5% recall**)* |
| **`Kimi-K3.1-Pro`** *(Volcengine Ark `kimi-k3-1-pro`)* | `0.00 / 40.0`<br/>*(100% valid · `-2245` clash)* | `12.00 / 40.0`<br/>*(30.0% recall · `0.0` clash)* | `10.33 / 40.0`<br/>*(38.3% recall · `-5` clash)* | **`13.00 / 40.0`** *(**`+25.8%`** vs Arm 3 · **45.0% recall**)*<br/>*(BRD4 **`20.00`** 🏆 [6/12] · IL-1$\beta$ `6.00`* [6/15 lariat, 1 edge clash])* |
| **`DeepSeek-V4.1-Flash`** *(Ark `deepseek-v4-1-flash`)* | `0.00 / 40.0`<br/>*(100% valid · `-2430` clash)* | `14.33 / 40.0`<br/>*(35.8% recall · `0.0` clash)* | `10.00 / 40.0`<br/>*(37.5% recall · `-5` clash)* | **`12.67 / 40.0`** *(**`+26.7%`** vs Arm 3 · **44.2% recall**)*<br/>*(BRD4 `16.67` [5/12] · IL-1$\beta$ `8.67`* [**7/15 = 46.7%** contacts, 1 edge clash])* |

> **Transparent Context vs. Official `AnewDesignBench` Leaderboard & Scientific Findings**:
> - **Why Bare LLMs (`Arm 1`) Score `0.00` & Why Blind `Best-of-4` (`Arm 3`) Stalls**: On the official AnewDesignBench full Harbor leaderboard (**40 static points + 60 cloud `AnewMD` 10 ns MD points**, requiring **`Reward >= 0.85` [`85/100`]** to pass), **5 of 7 evaluated frontier LLMs—including bare `DeepSeek V4.1` (`0.0%`), `GPT-6 Astra` (`0.0%`), `Claude Opus 5` (`0.0%`), and `Qwen4 Max` (`0.0%`)—scored a `0.0%` pass rate on Cyclic Peptides** (only `Gemini 4 Neon` [`30.0%`] and `Kimi K3.1` [`10.0%`] recorded passing designs). Even when given the **exact same 3D pocket pose optimizer**, blind multi-sampling without iterative physical feedback (`Arm 3 Best-of-4`: `8.33–10.67 / 40.0`) fails to improve over one-shot generation.
> - **Closed-Loop Non-Natural & Lariat Topology Discovery (`Arm 4`)**: Across **all 4 models**, PepPilot's closed-loop agent achieves the **highest official target interaction recall (`37.5%–45.0%`)** and outperforms matched-tool `Best-of-4` by **`+25.8%` to `+80.0%`**. Crucially, full-scale **`DeepSeek-V4-Pro` (`18.00 / 40.0`, `0.0` clash, `0.0` cis-amide)** leverages per-residue salt-bridge/H-bond deficit feedback to discover **D-amino acid macrocycles** (`clac-W-L-Y-dK-N-dQ-F-V-C@thioether(1,9)`, **`20.00 / 40.0`** on BRD4) and **internal-Cys7 lariat macrocycles with dual-acidic tails** (`clac-W-dF-E-Q-Y-D-C-T-W-D-S@thioether(1,7)`, **`16.00 / 40.0`** on IL-1$\beta$—**2.0×** its matched-tool `Best-of-4` baseline).
> - **Honest Gap to the `>= 85/100` Official Pass Threshold**: Because `peppilot_build_pocket_macrocycle` runs **fast CPU-only rigid-body RDKit `ETKDGv3` conformer placement** (without proprietary cloud `AnewMD` 10 ns simulations or multi-hour GPU induced-fit pocket relaxation), `18.00 / 40.0` (`45.0%` contact recall) still sits below the `~34+/40` static recall required to clear `85/100`—directly motivating GPU `Boltz-2` co-folding + `OpenMM AMBER ff14SB` induced-fit relaxation in heavy production campaigns.

---

## 🔌 Extensibility: Add New Monomers, Skills, or GPU Models in 5 Minutes

1. **Drop-In *"Light-Prompt, Heavy-CLI"* Skill (`skills/native/<your-skill>/` or `skills/adapters/<your-skill>/`)**:
   Add `SKILL.md` + `scripts/run.py` (implementing `--describe` and JSON `stdin`). PepPilot auto-discovers it in `peppilot_search_skills` and executes it inside `ProcessScope` with automatic SHA-256 `journal.jsonl` & `lineage.json` provenance—zero core code edits needed.
2. **Extend Non-Natural Monomers & Multi-Arm Crosslinkers (`src/peppilot/chemistry/notation.py` & `assets/pypept_monomers.csv`)**:
   Add a monomer SMILES entry to `NNAA_MONOMERS` / `pypept_monomers.csv` or a new crosslinker (e.g., `TBAB`, `DCA`, stapled olefin) to `CROSSLINK_COMPONENTS` to unlock instant BILN/HELM compilation, MCTS search, and RDKit graph validation.
3. **Hot-Swap External Deep-Learning Predictors (`SubprocessWorldModelAdapter`)**:
   Connect any external Conda/Docker model (`ESM-3`, `Chai-1`, `ProTEUS`, `Chemprop`) over JSON-stdio without polluting PepPilot's core environment.
4. **Register Custom Physics Validators (`src/peppilot/validators/suite.py`)**:
   Add deterministic structural/energetic checkers to `VALIDATOR_REGISTRY` for fail-closed job qualification.

---

## 🚀 Quickstart

```bash
# 1. Install (works both as standard wheel `pip install .` and editable `pip install -e .`) & run 30s offline quickstart
git clone https://github.com/YuyangSunshine/PepPilot.git
cd PepPilot
pip install ".[peptide,dev]"
peppilot doctor
python examples/quickstart_pipeline.py

# 2. Forward compile a TBMB bicyclic peptide & reverse-decompose a macrocycle SMILES
peppilot compile "ac-G-M-N-S-Q-W-R-S-M-K-V-Q-L-V-A-M-nh2@TBMB(2,9,16)" --pH 7.4 --developability
peppilot decompose "CC(=O)N[C@@H](C)C(=O)N(C)[C@@H](CC(C)C)C(=O)N"

# 3. Run multi-step MCTS combinatorial optimization & Fmoc-SPPS synthesis planning
peppilot mcts "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)" --depth 3 --iterations 45
peppilot synthesis "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)"

# 4. Bind to Open-Source Codex CLI (or use `peppilot agent "..."` with any LLM)
peppilot mcp --install-codex
codex

# 5. Run the pure-PepPilot deterministic chemistry, engine-contract, validator & ecosystem pytest suite
pytest tests/ -q
```

## 📄 License & Acknowledgements

Released under the **MIT License**. PepPilot gratefully acknowledges and integrates open-source contributions, protocols, and skill specifications from `Boehringer-Ingelheim/pyPept`, `dfwlab/cyclicpeptide`, `adaptyvbio/protein-design-skills`, `MolecularAI/PepINVENT`, `MSDLLCpapers/PepThink-R1`, `houxuc-rgb/AgentPeptide`, `ndharms/peptide-agent`, `HannesStark/boltzgen`, `martinpacesa/BindCraft`, and `MacromNex`.
