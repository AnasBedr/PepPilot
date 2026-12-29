<div align="center">

<img src="docs/assets/peppilot_logo.png" alt="PepPilot Logo" width="160" />

# PepPilot

**A Verifiable Representation, Physics-Gated Structure Checking & Traceable Computation Toolkit for Macrocyclic and Crosslinked Bicyclic Peptides (CLI · Python SDK · MCP)**

[![CI](https://github.com/YuyangSunshine/PepPilot/actions/workflows/peppilot-ci.yml/badge.svg)](https://github.com/YuyangSunshine/PepPilot/actions/workflows/peppilot-ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Version](https://img.shields.io/badge/Release-v0.3.1_Research_Preview-teal.svg)](CITATION.cff)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](#30-second-quickstart--fail-closed-verification-demo)
[![MCP 2025-11-25](https://img.shields.io/badge/MCP-2025--11--25_25_Tools-00A67E.svg)](#complete-underlying-tools-inventory-14-atomistic-engines--25-mcp-tools)
[![Skills](https://img.shields.io/badge/Peptide_Skills-25_Unified_(10_Native_+_5_Adapters)-9B59B6.svg)](#unified-3-tier-skills-catalog-honest-maturity-classification)

[**中文文档 (`README_zh.md`)**](README_zh.md) · [**30s Offline Quickstart**](examples/quickstart_pipeline.py) · [**Read-Only Scorecard Verifier**](examples/recompute_ablation_table.py) · [**Contributing & Bounties (`CONTRIBUTING.md`)**](CONTRIBUTING.md) · [**Citation (`CITATION.cff`)**](CITATION.cff)

</div>

---

## ⚡ 30-Second Quickstart & Fail-Closed Verification Demo

PepPilot separates **process completion (`execution_status`)**, **artifact hash integrity (`artifact_validation_status`)**, and **independent physical chemistry verification (`scientific_validation_status`)**—so corrupted stereocenters, mutated crosslink anchors, or duplicate MD replicas fail closed (`deliverable: false`).

```bash
# Works both as a standard wheel (`pip install .`) and editable checkout (`pip install -e .`); zero API keys needed
git clone https://github.com/YuyangSunshine/PepPilot.git
cd PepPilot
pip install ".[peptide,dev]"

# 1. Passing Case: Compile a 3-arm TBMB bicyclic peptide & an internal-Cys7 lariat thioether macrocycle (BILN <-> HELM v2)
peppilot compile "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)" --pH 7.4 --developability
peppilot compile "clac-W-dF-E-Q-Y-D-C-T-W-D-S@thioether(1,7)" --pH 7.4 --developability

# 2. Correctly Rejected Negative Case: Out-of-range or non-Cys/Met crosslink anchor fails closed immediately
python -c "
import peppilot
try:
    peppilot.parse_notation('ac-G-A-R-M-K-V-M-nh2@TBMB(2,4,7)')  # Residue 2 is Ala ('A'), not Met/Cys!
except ValueError as err:
    print('FAIL-CLOSED REJECTION:', err)
"

# 3. Run the 30-second end-to-end offline pipeline & recompute the published benchmark table
python examples/quickstart_pipeline.py
python examples/recompute_ablation_table.py
```

---

## 🌟 Positioning & Core Design Principles

While [`pyPept`](https://github.com/Boehringer-Ingelheim/pyPept) provides peptide line-notation conversion and [`Pepti-Agent`](https://github.com/houxuc-rgb/AgentPeptide) demonstrates MCP-based multi-objective iteration, **PepPilot** (*Research Preview `v0.3.1`*) focuses first on **verifiable chemical identity, explicit rejection diagnostics, and tamper-evident provenance across complex macrocyclic and crosslinked bicyclic peptide workflows**, while providing a swappable-LLM agent testbed to evaluate closed-loop discovery hypotheses:

1. **Verifiable Non-Natural, Macrocyclic & Bicyclic Chemistry (`src/peppilot/chemistry/notation.py`)**:
   - Deterministic bidirectional **BILN ↔ HELM v2** compilation with RDKit atomistic graph & pH microstate charge verification across **head-to-tail lactams**, **disulfides**, **side-chain lactams**, **`N`-chloroacetyl-to-Cys thioethers (`clac-...@thioether(1,k)`, both full-ring and internal-Cys lariat topologies)**, and **`TBMB / TATA / DBMB` 3-arm crosslinked bicycles**.
   - **Transparent Monomer Support Scope**: Bundles `322` `pyPept` monomer definitions (`assets/pypept_monomers.csv`) for catalog search & `PepINVENT` CHUCKLES masking, while full RDKit atomistic compilation + pH microstate charge verification natively covers all `20` canonical L/D amino acids, their backbone `N`-methylated variants (`meX` / `medX`), `8` medicinal NNAAs (`Aib, Nle, Orn, Dab, Hyp, Cha, Nal, hSer`), and `4` covalent cyclization/crosslinking chemistries.
2. **Three-Layer Fail-Closed Contracts & Tamper-Evident Audit Trail (`src/peppilot/jobs/` & `src/peppilot/infra/`)**:
   - `exit_code == 0` never certifies scientific validity: every controlled job independently reports `execution_status`, `artifact_validation_status` (SHA-256 & path confinement), and `scientific_validation_status` (`graph/1.0`, `conformer_geometry/1.0`, `complex_interface/1.0`, `md_stability/1.0` with replica path & content-hash deduplication).
   - Append-only SHA-256 `ScientificJournal` + cross-process persistent `LineageGraph` (`lineage.json`) + idempotent `EpistemicEngine` $e$-value tracking with dependency-directed **ATMS rollback** of contaminated rounds.
3. **Dual Open-Source Agent Runtimes with Strict Local Privacy (`src/peppilot/agent/` & `src/peppilot/mcp/`)**:
   - Mounts into open-source **OpenAI Codex CLI** / **Claude Code** via zero-dependency **MCP `2025-11-25`** (`25` `peppilot_*` tools), OR runs standalone via pure-Python `PepPilotAgent` (`peppilot agent "..."`).
   - **Privacy-by-Default Routing**: Local endpoints (e.g., `http://127.0.0.1:8000/v1` vLLM/Ollama) **never** silently fail over to cloud API keys on timeout or rate-limit unless `--allow-cloud-fallback` is explicitly passed. Minimal installs without optional 3D dependencies (`pip install .`) still boot `peppilot doctor`, `peppilot dbs`, and the MCP server cleanly.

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
| **`pareto-lead-optimization`** | [`src/peppilot/design/generators.py`](src/peppilot/design/generators.py) & [`gaussian_process.py`](src/peppilot/infra/world_model/gaussian_process.py) *(61 KB)* | Crosslink-anchor-locked monomer enumeration + censoring-aware heteroscedastic GP multi-objective ranking *(pseudo-target shift & inflated variance approximation for `<`/`>` bounds)* |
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

### 1. 12 Public Peptide Databases with Assay-Pooling Guards & Explicit Mount Contracts (`peppilot dbs`)

`peppilot_list_public_dbs` catalogs **12 public peptide databases** with assay-pooling & unit guards; **`peppilot_query_public_db` provides unified live retrieval for 3 databases** (`CycPeptMPDB` via `PEPPILOT_CYCPEPTMPDB_CSV`, `DBAASP` via `PEPPILOT_DBAASP_DIR`, and `ChEMBL_Peptide` via live EBI REST returning molecules + $K_d/K_i/IC_{50}$ activities). Unmounted local databases return explicit `status="unmounted"` with `0` hits by default—never mixing demo fixtures into live search results.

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

### 3. Exploratory Offline Static Evaluation on Two Public `AnewDesignBench` Thioether Macrocycle Tasks

To test how multi-turn physical feedback behaves across swappable LLMs, we evaluated **4 LLM backbones** (`DeepSeek-V4-Pro`, `GLM-5.4`, `Kimi-K3.1-Pro`, `DeepSeek-V4.1-Flash`) on the **2 publicly released thioether (`C–S–C`) macrocyclic peptide tasks** in [`AnewLabs/AnewDesignBench`](https://huggingface.co/datasets/AnewLabs/AnewDesignBench) (`cp-core-o60885-p3--thioether` [BRD4] & `cp-core-p01584-p1--thioether` [IL-1$\beta$]) using the **unmodified official `tests/runtime/scorer.py::measure` offline static verifier** (`RDKit` + `ProLIF 2.2.3`, **0–40 static points**; runner: [`examples/evaluate_anewdesignbench_peptides.py`](examples/evaluate_anewdesignbench_peptides.py), combiner: [`examples/aggregate_anewdesignbench_results.py`](examples/aggregate_anewdesignbench_results.py), zero-dependency table verifier: [`examples/recompute_ablation_table.py`](examples/recompute_ablation_table.py), scorecard: [`examples/results/anewdesignbench_peptide_ablation.json`](examples/results/anewdesignbench_peptide_ablation.json)):

- **Controlled Design & Candidate Selection**:
  - `Arm 1` places the 1-shot conformer at the pocket centroid without rotational pose optimization; `Arm 2` (`1-Shot`), `Arm 3` (`Best-of-4` independent proposals, no feedback), and `Arm 4` (`PepPilot` closed-loop agent, `max_steps=8`) all call the **exact same native 3D macrocycle & pocket pose optimizer** (`src/peppilot/design/pocket_docking.py`) and select their single final submission strictly by the local `environment/data/` proxy score before running `scorer.py::measure` once. All 16 selected `clac-...@thioether(1,k)` sequences in `Arm 3` and `Arm 4` round-trip losslessly through `peppilot_compile_notation` (`tests/test_review_01_to_07_regressions.py`).

| Swappable LLM Backbone | `Arm 1`: Bare Centroid<br/>*(No Pose Opt)* | `Arm 2`: 1-Shot +<br/>**Same 3D Pose Opt** | `Arm 3`: Best-of-4 +<br/>**Same 3D Pose Opt** *(4 builds/task)* | **`Arm 4`: `PepPilot` Closed-Loop (Mean / 40)**<br/>*(BRD4 [builds] · IL-1$\beta$ [builds] · Recall)* |
| :--- | :---: | :---: | :---: | :---: |
| **`DeepSeek-V4-Pro`** *(Official)* | `0.00 / 40.0` | `10.67 / 40.0`<br/>*(`13.33` / `8.00`)* | `10.67 / 40.0`<br/>*(`13.33` / `8.00`)* | **`18.00 / 40.0`** *(`0.0` clash)*<br/>*(BRD4 **`20.00`** [30b] · IL-1$\beta$ **`16.00`** [40b, Cys7 lariat] · **45.0% recall**)* |
| **`GLM-5.4`** *(Volcengine Ark)* | `0.00 / 40.0` | `10.33 / 40.0`<br/>*(`10.00` / `10.67`)* | `8.33 / 40.0`<br/>*(`16.67` / `0.00`)* | **`15.00 / 40.0`** *(`0.0` clash)*<br/>*(BRD4 `16.67` [48b, Cys7 lariat] · IL-1$\beta$ `13.33` [32b] · **37.5% recall**)* |
| **`Kimi-K3.1-Pro`** *(Volcengine Ark)* | `0.00 / 40.0` | `12.00 / 40.0`<br/>*(`13.33` / `10.67`)* | `10.33 / 40.0`<br/>*(`20.00` / `0.67`)* | **`13.00 / 40.0`** *(`-5.0` mean clash)*<br/>*(BRD4 **`20.00`** [25b] · IL-1$\beta$ `6.00`* [19b, 6/15 lariat, `-10` clash] · **45.0% recall**)* |
| **`DeepSeek-V4.1-Flash`** *(Ark)* | `0.00 / 40.0` | `14.33 / 40.0`<br/>*(`23.33` / `5.33`)* | `10.00 / 40.0`<br/>*(`16.67` / `3.33`)* | **`12.67 / 40.0`** *(`-5.0` mean clash)*<br/>*(BRD4 `16.67` [39b] · IL-1$\beta$ `8.67`* [42b, 7/15 contacts, `-10` clash] · **44.2% recall**)* |
| **Equal-Weight Mean Across 8 Model×Task Pairs** | **`0.00 / 40.0`** | **`11.83 / 40.0`** | **`9.83 / 40.0`** *(32 builds)* | **`14.67 / 40.0`** *(275 builds · 5W-3T-0L vs Arm 3; 6W-0T-2L vs Arm 2)* |

> **Rigorous Interpretation, Confounders & Relationship to Official Leaderboard**:
> - **Per-Target Gain Stratification (`P01584` vs `O60885`)**: Stratifying `Arm 3 (Best-of-4)` vs `Arm 4 (PepPilot)` by target (`python examples/recompute_ablation_table.py`) shows heterogeneous closed-loop benefit: on `O60885` (BRD4), mean score rises modestly from `16.67` to `18.33` (`+1.67`, `1W-3T-0L`), whereas on `P01584` (IL-1$\beta$, a shallow PPI interface where independent sampling collapses to `3.00`), closed-loop feedback lifts mean score to `11.00` (`+8.00`, `4W-0T-0L`)—accounting for **82.8% of the cumulative score gain**.
> - **Search Budget & Prompt Scope Disclosure**: Because `PepPilotAgent` allows parallel tool calls within its 8-turn cap, `Arm 4` executed `275` total 3D builds across the 8 model×task runs (`19–48` builds/run) compared with `32` builds (`4`/run) in `Arm 3` (~8.6× more evaluations), and the task prompt explicitly documented internal-Cys lariat syntax as part of the allowed design space. Thus `Arm 4` selects high-scoring `D`-AA and internal-Cys lariat candidates *within a specified grammar under larger build budgets* rather than inventing new chemistry from scratch. (Truncating both `Arm 3` and `Arm 4` post-hoc to their first 4 builds yields local proxy means of `12.00` vs `14.33`; testing whether history-guided feedback consistently outperforms independent sampling **under strictly matched compute budgets across a broader unseen target set** is our primary next experimental milestone.)
> - **Official Leaderboard Gap (`>= 85 / 100` Pass Threshold)**: The full official AnewDesignBench Cyclic Peptide track comprises `10` tasks graded on **40 static points + 60 cloud `AnewMD` 10 ns MD points** (`Pass >= 85/100`, where 5 of 7 evaluated frontier models scored `0.0%` pass rate). Even with perfect `60/60` MD persistence, our highest offline static score (`20.00 / 40.0` via fast CPU rigid-body conformer placement) would cap at `80.0 / 100` (`0%` binary pass)—motivating Bounty #1 (GPU `Boltz-2` induced-fit co-folding + `OpenMM` MD refinement) in [`CONTRIBUTING.md`](CONTRIBUTING.md).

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
