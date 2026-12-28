<div align="center">

<img src="docs/assets/peppilot_logo.png" alt="PepPilot Logo" width="160" />

# PepPilot

**The Open-Source, Evidence-Grounded Scientific Agent OS for Linear Peptides, Macrocycles & Crosslinked Bicyclic Peptides**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](#quickstart)
[![MCP 2025-11-25](https://img.shields.io/badge/MCP-2025--11--25_24_Tools-00A67E.svg)](#complete-underlying-tools-inventory-14-atomistic-engines--24-mcp-tools)
[![Agent Base](https://img.shields.io/badge/Agent_Base-OpenAI_Codex_CLI_%7C_Native_Python-FF6B35.svg)](#dual-engine-agent-architecture--100-llm-freedom)
[![LLM Agnostic](https://img.shields.io/badge/LLM-DeepSeek_%7C_Qwen_vLLM_%7C_Claude_%7C_GPT-purple.svg)](#switching-underlying-llms-zero-vendor-lock-in)
[![Skills](https://img.shields.io/badge/Peptide_Skills-33_Curated_(12_Heavy--CLI)-9B59B6.svg)](#open-source-ecosystem--skills-catalog-33-modules-with-full-provenance)

[**中文文档 (`README_zh.md`)**](README_zh.md) · [**Codex Agent Charter (`AGENTS.md`)**](AGENTS.md) · [**Controlled Job Contracts**](docs/peptide/README.md) · [**Container Spec**](containers/peppilot/Dockerfile)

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

## 🧩 Open-Source Ecosystem & Skills Catalog (33 Modules with Full Provenance)

PepPilot integrates capabilities and skills from **11 open-source computational biology projects**. **12 core modules are packaged as portable *"Light-Prompt, Heavy-CLI"* executable skills** (`SKILL.md` + `scripts/*.py` supporting `--describe`, `ProcessScope` isolation, and SHA-256 receipts—usable standalone in Codex, Claude Code, Cursor, or OpenHands):

### A. 12 Executable *"Light-Prompt, Heavy-CLI"* Peptide Skills (`skills/peppilot/`)

| Skill ID | Upstream Open-Source Origin & License | Capability & Executable Entrypoint |
| :--- | :--- | :--- |
| **`biln-helm-compiler`** | **PepPilot × Boehringer-Ingelheim [`pyPept`](https://github.com/Boehringer-Ingelheim/pyPept)** *(MIT, 322 monomers)* | Bidirectional BILN ↔ HELM v2 compiler for L/D, N-Me, NNAAs, macrocycles & TBMB/TATA/DBMB bicycles → RDKit graph & bRo5 metrics |
| **`cyclicpeptide-graph-analyzer`** | **DFW Lab [`dfwlab/cyclicpeptide`](https://github.com/dfwlab/cyclicpeptide)** *(MIT)* | **Reverse Structure → Sequence**: decomposes arbitrary cyclic/branched peptide SMILES into monomers, CIP stereocenters & ring sizes |
| **`mcts-macrocycle-optimizer`** | **MacromNex [`highplay_mcp`](https://github.com/MacromNex/highplay_mcp)** *(MIT)* | **Multi-step Monte Carlo Tree Search (UCT)** over depth 2–4 combinatorial N-Me + D-AA + NNAA modifications with locked anchors |
| **`peptide-synthesis-rag`** | **MIT [`ndharms/peptide-agent`](https://github.com/ndharms/peptide-agent)** *(MIT, 980-record synthesis corpus)* | Fmoc-SPPS difficult-coupling / cleavage / macrolactamization / TBMB-crosslinking route planner + experimental literature precedent RAG |
| **`pepinvent-chuckles-bridge`** | **AstraZeneca [`MolecularAI/PepINVENT`](https://github.com/MolecularAI/PepINVENT)** *(Apache-2.0)* | Searches 322 `pyPept` monomers and formats masked residue slots (`?`) into `PepINVENT` **CHUCKLES** strings & RL MPO configs |
| **`rosetta-bindcraft-protocols`** | **MacromNex [`rosetta_kic_mcp`](https://github.com/MacromNex/rosetta_kic_mcp) & [`bindcraft_mcp`](https://github.com/MacromNex/bindcraft_mcp)** | Generates authentic RosettaScripts GenKIC / `PeptideCyclizeMover` XMLs and `martinpacesa/BindCraft` peptide-binder JSON configs |
| **`de-novo-macrocycle-design`** | **MIT [`HannesStark/boltzgen`](https://github.com/HannesStark/boltzgen) × PepPilot** *(MIT)* | Target-hotspot conditioned cyclic/disulfide/TBMB-bicyclic `BoltzGen` YAML builder + authoritative RDKit topology projection |
| **`pareto-lead-optimization`** | **PepPilot Native** *(integrating Merck [`PepThink-R1`](https://github.com/MSDLLCpapers/PepThink-R1) & CMU [`Pepti-Agent`](https://github.com/houxuc-rgb/AgentPeptide) protocols)* | Anchor-protected SAR modifications + censoring-aware Heteroscedastic Tobit-EI Gaussian Process multi-objective batch selection |
| **`four-stage-physics-validator`** | **PepPilot Native** *(MIT)* | Deterministic `graph/1.0`, `conformer_geometry/1.0`, `complex_interface/1.0`, and `md_stability/1.0` physical chemistry gates |
| **`public-peptide-db-retriever`** | **PepPilot Native** *(MIT)* | Federated SAR query across 12 public peptide databases (`CycPeptMPDB` 8,466 macrocycles, `DBAASP v3`, `ChEMBL`) with unit guards |
| **`peptide-biophysics-gate` & `esm2-local-scorer`** | **PepPilot Native × Meta `ESM-2`** *(MIT / Apache-2.0)* | Fast CPU developability/protease/hemolysis filter + local GPU/CPU `ESM-2` evolutionary pseudo-log-likelihood ($\Delta\text{LL}$) mutation scoring |

### B. 21 Workflow SOP Skills (`skills/community/adaptyvbio/` & `skills/*/our-skills/`)

- **10 Upstream Skills from Adaptyv Bio [`adaptyvbio/protein-design-skills`](https://github.com/adaptyvbio/protein-design-skills) (MIT)**:
  `protein-qc` (ipTM / pAE / shape complementarity / aggregation QC), `binder-design`, `boltzgen`, `bindcraft`, `chai` (Chai-1 complex folding), `ligandmpnn` (small-molecule/crosslinker-aware inverse folding), `proteinmpnn`, `rfdiffusion`, `ipsae` (interface pSAE scoring), and `cell-free-expression`.
- **11 PepPilot Native Domain SOPs**:
  `crosslinked-peptide-structure` (9-step RDKit + Boltz + GFN2-xTB conformer ensemble SOP), `tbmb-bicyclic-peptide-docking` (RESP scaffold seal + P2Rank + DiffDock + AMBER/OpenMM relaxation + Vina SOP), `cyclic-peptide-structure`, `cyclic-peptide-permeability`, `target-structure-retrieval`, `binding-pocket-detection`, `protein-structure-reasoning`, `protein-sequence-engineering`, `protein-developability-screening`, `small-molecule-analysis`, `sequence-level-dna-analysis`.

---

## 🛠️ Complete Underlying Tools Inventory: 14 Atomistic Engines + 24 MCP Tools

### A. 14 Hash-Pinned Atomistic Peptide Computation Tools (`peppilot catalog`)

| Stage | Registered Tool | Underlying Engine | Enforced Scientific Contract |
| :--- | :--- | :--- | :--- |
| **1. Covalent Topology** | `build_crosslinked_peptide_topology` | **RDKit** (`2025.9+`) | Authoritative atomistic graph, caps (`Ac`/`NH2`), pH microstate charges (`+1` sulfonium), chirality & `TBMB`/`TATA`/disulfide crosslinks |
| **2. Conformer & Complex Sampling** | `generate_rdkit_conformer_ensemble`<br/>`generate_boltz_conformer_ensemble`<br/>`predict_cyclic_peptide_structure` | **RDKit ETKDGv3**<br/>**Boltz-2** | Macrocycle distance-geometry + Boltz-2 diffusion 3D proposals projected strictly onto the authoritative RDKit chemical graph |
| **3. Semiempirical QM & Clustering** | `optimize_conformer_ensemble_with_xtb`<br/>`validate_cluster_select_conformers`<br/>`export_structure_ensemble` | **GFN2-xTB (`ALPB`)**<br/>**RDKit RMSD** | Two-stage (`normal` → `tight`) implicit-solvent QM geometry optimization, restartable checkpoints & RMSD farthest-point clustering |
| **4–5. Receptor, Pocket & Docking** | `prepare_receptor` · `detect_pockets` · `diffdock_screen` | **BioPython** · **P2Rank** · **DiffDock** | Chain/cofactor-scoped receptor cleanup, pocket centroid hypotheses & global blind docking |
| **6–7. RESP Force-Field Relaxation & Vina** | `parameterize_tbmb_scaffold`<br/>`relax_complexes` · `vina_refine` | **AmberTools `tleap`**<br/>**OpenMM (`ff14SB`)** · **Vina** | Reviewer-approved multi-conformer RESP bundle (`MSU/NMU/CMU/TMB`), explicit `SD-CM` bond assembly, OpenMM relaxation & local Vina rescoring |
| **8. Permeability & Segmented MD** | `predict_cyclic_peptide_permeability`<br/>`tbmb_md_production` *(admission-gated)* | **CPMP**<br/>**OpenMM CUDA/CPU** | PAMPA/Caco-2/MDCK/RRCK permeability + 3-replica 1 ns-segmented hash-checked NPT molecular dynamics |

### B. 24 MCP `2025-11-25` Tools (`peppilot-mcp`)

| Functional Plane | MCP Tool Names (`peppilot_*`) |
| :--- | :--- |
| **Forward & Reverse Chemistry** | `peppilot_compile_notation`, `peppilot_reverse_decompose_smiles`, `peppilot_score_developability` |
| **12-DB Public Peptide Hub** | `peppilot_list_public_dbs`, `peppilot_query_public_db` |
| **De Novo, Pareto GP, MCTS & SPPS** | `peppilot_assess_target_pdb`, `peppilot_prepare_boltzgen_spec`, `peppilot_enumerate_modifications`, `peppilot_propose_pareto_batch`, `peppilot_mcts_optimize`, `peppilot_synthesis_plan`, `peppilot_ecosystem_bridge` |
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

### 3. Multi-Model Live Ablation on Official `AnewDesignBench` Macrocyclic Peptide Tasks (with Honest Leaderboard Context)

Leveraging PepPilot's **100% swappable LLM runtime**, we evaluated **4 distinct live LLM backbones** (`GLM-5.4`, `DeepSeek-V4.1-Flash`, `DeepSeek-V4-Pro`, and `Kimi-K3.1-Pro`) head-to-head against their own bare LLM baselines (`Bare One-Shot` & `Bare Best-of-4`, 40 total bare trials) on both public thioether-closed (`C–S–C`) macrocyclic peptide tasks in [`AnewLabs/AnewDesignBench`](https://huggingface.co/datasets/AnewLabs/AnewDesignBench), graded blindly by the **unmodified official `tests/runtime/scorer.py::measure` verifier** (`RDKit` + `ProLIF 2.2.3`, **0–40 offline static interaction points**; script: [`examples/evaluate_anewdesignbench_peptides.py`](examples/evaluate_anewdesignbench_peptides.py), full 4-model scorecard: [`examples/results/anewdesignbench_peptide_ablation.json`](examples/results/anewdesignbench_peptide_ablation.json)):

| Swappable Underlying LLM Backbone | `Bare One-Shot` & `Best-of-4`<br/>*(No PepPilot Tools)* | **`PepPilot Agent` on BRD4**<br/>*(`cp-core-o60885-p3--thioether`)* | **`PepPilot Agent` on IL-1$\beta$**<br/>*(`cp-core-p01584-p1--thioether`)* | **Mean Official Static Score**<br/>*(`/ 40.0` · Clash / Cis Penalty)* |
| :--- | :---: | :---: | :---: | :---: |
| **`GLM-5.4`** *(Volcengine Ark `glm-5-4-261123`)* | `0.00` / `0.00`<br/>*(Clash `-1650` to `-2060`)* | **`20.00 / 40.0`** 🏆 (`QFNRIWSC`)<br/>*(**50.0%** [6/12] contacts · 28 tool calls)* | `8.00 / 40.0` (`WFLSDNQVYKC`)<br/>*(20.0% [3/15] contacts · 24 tool calls)* | **`14.00 / 40.0`** 🏆<br/>*(**`0.0`** clash · **`0.0`** cis-amide)* |
| **`DeepSeek-V4.1-Flash`** *(Ark `deepseek-v4-1-flash`)* | `0.00` / `0.00`<br/>*(Clash `-1900` to `-2020`)* | **`16.67 / 40.0`** (`FRWYQKVNLFC`)<br/>*(41.7% [5/12] contacts · 16 tool calls)* | `8.00 / 40.0` (`WLYFELVDSC`)<br/>*(20.0% [3/15] contacts · 16 tool calls)* | **`12.33 / 40.0`**<br/>*(**`0.0`** clash · **`0.0`** cis-amide)* |
| **`DeepSeek-V4-Pro`** *(Official `deepseek-v4-pro`)* | `0.00` / `0.00`<br/>*(Reasoning truncated / `0.0`)* | **`13.33 / 40.0`** (`RSNQYWKFLTC`)<br/>*(33.3% [4/12] contacts · 9 tool calls)* | `8.00 / 40.0` (`DWLSEFQYLSTC`)<br/>*(20.0% [3/15] contacts · 9 tool calls)* | **`10.67 / 40.0`**<br/>*(**`0.0`** clash · **`0.0`** cis-amide)* |
| **`Kimi-K3.1-Pro`** *(Volcengine Ark `kimi-k3-1-pro`)* | `0.00` / `0.00`<br/>*(Clash `-1960` to `-2510`)* | `10.00 / 40.0` (`RQNFYWSFLC`)<br/>*(25.0% [3/12] contacts · 5 tool calls)* | **`10.67 / 40.0`** 🏆 (`DWSFYSETNLSC`)<br/>*(**26.7%** [4/15] contacts · 5 tool calls)* | **`10.33 / 40.0`**<br/>*(**`0.0`** clash · **`0.0`** cis-amide)* |
| **Best-of-Backbones (`GLM-5.4` + `Kimi-K3.1-Pro`)** | `0.00 / 40.0` *(0/40 bare trials > 0)* | **`20.00 / 40.0`** *(6/12 contacts)* | **`10.67 / 40.0`** *(4/15 contacts)* | **`15.33 / 40.0`** *(100% Novelty & Lineage)* |

> **Transparent Context vs. Official `AnewDesignBench` Leaderboard & Multi-Model Insights**:
> - **Why All 40 Bare LLM Trials Score `0.00`**: On the official AnewDesignBench full Harbor leaderboard (**40 static points + 60 cloud `AnewMD` 10 ns MD points**, requiring **`Reward >= 0.85` [`85/100`]** to pass), **5 of 7 evaluated frontier LLMs—including bare `DeepSeek V4.1` (`0.0%`), `GPT-6 Astra` (`0.0%`), `Claude Opus 5` (`0.0%`), and `Qwen4 Max` (`0.0%`)—scored a `0.0%` pass rate on Cyclic Peptides** (only `Gemini 4 Neon` [`30.0%`] and `Kimi K3.1` [`10.0%`] recorded passing designs). Without 3D physical feedback, every bare LLM produces ~200 heavy-atom receptor clashes (`-1650` to `-2510` penalty points).
> - **Complementary Strengths Across Swappable Pro Models**: Under PepPilot, **every tested backbone achieves `0.0` clash penalty, `0.0` cis-amide penalty, and `100%` novelty/lineage pass**, while exhibiting distinct agentic behaviors under the fixed 8-step budget: **`GLM-5.4`** aggressively dispatches parallel macrocycle builds (`24–28` tool calls/task), discovering compact 8-mer `QFNRIWSC` to reach **`20.00 / 40.0` (`50%` recall) on BRD4**; **`Kimi-K3.1-Pro`** breaks the `3/15` ceiling on the dispersed **IL-1$\beta$** interface in just `4` targeted builds to score the highest **`10.67 / 40.0`** on Task 2.
> - **Honest Gap to the `>= 85/100` Official Pass Threshold**: Because this fast reproducible script uses **CPU-only rigid-body RDKit `ETKDGv3` conformer placement** (without proprietary cloud `AnewMD` 10 ns simulations or multi-hour GPU induced-fit relaxation), `14.00–15.33 / 40.0` still falls well short of the `~34+/40` static recall needed to cross `85/100`—motivating GPU `Boltz-2` co-folding + `OpenMM AMBER ff14SB` pocket relaxation in production campaigns.

---

## 🔌 Extensibility: Add New Monomers, Skills, or GPU Models in 5 Minutes

1. **Drop-In *"Light-Prompt, Heavy-CLI"* Skill (`skills/peppilot/<your-skill>/`)**:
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
# 1. Install & audit environment (14 atomistic tools, 33 skills, 12 public DBs)
git clone https://github.com/YuyangSunshine/PepPilot.git
cd PepPilot
pip install -e ".[peptide,dev]"
peppilot doctor

# 2. Forward compile a TBMB bicyclic peptide & reverse-decompose a macrocycle SMILES
peppilot compile "ac-G-M-N-S-Q-W-R-S-M-K-V-Q-L-V-A-M-nh2@TBMB(2,9,16)" --pH 7.4 --developability
peppilot decompose "CC(=O)N[C@@H](C)C(=O)N(C)[C@@H](CC(C)C)C(=O)N"

# 3. Run multi-step MCTS combinatorial optimization & Fmoc-SPPS synthesis planning
peppilot mcts "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)" --depth 3 --iterations 45
peppilot synthesis "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)"

# 4. Bind to Open-Source Codex CLI (or use `peppilot agent "..."` with any LLM)
peppilot mcp --install-codex
codex

# 5. Run the 110+ deterministic chemistry, job-broker, validator & ecosystem pytest suite
pytest tests/peptide -q
```

## 📄 License & Acknowledgements

Released under the **MIT License**. PepPilot gratefully acknowledges and integrates open-source contributions, protocols, and skill specifications from `Boehringer-Ingelheim/pyPept`, `dfwlab/cyclicpeptide`, `adaptyvbio/protein-design-skills`, `MolecularAI/PepINVENT`, `MSDLLCpapers/PepThink-R1`, `houxuc-rgb/AgentPeptide`, `ndharms/peptide-agent`, `HannesStark/boltzgen`, `martinpacesa/BindCraft`, and `MacromNex`.
