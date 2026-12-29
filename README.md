<div align="center">

<img src="docs/assets/peppilot_logo.png" alt="PepPilot Logo" width="150" />

# PepPilot

### **Autonomous Scientific Agent for Macrocyclic, Lariat & Crosslinked Bicyclic Peptide Design**

*End-to-end peptide discovery from target PDB to physics-verified 3D leads—unifying non-canonical chemistry, Boltz-2 / ETKDGv3 folding, GFN2-xTB quantum relaxation, pocket docking, OpenMM MD, censored Pareto optimization, and Fmoc-SPPS synthesis planning under any local or cloud LLM.*

[![CI](https://github.com/YuyangSunshine/PepPilot/actions/workflows/peppilot-ci.yml/badge.svg)](https://github.com/YuyangSunshine/PepPilot/actions/workflows/peppilot-ci.yml)
[![Release](https://img.shields.io/badge/Release-v0.3.2_Research_Preview-0F766E.svg)](https://github.com/YuyangSunshine/PepPilot/releases/tag/v0.3.2)
[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](#quick-start)
[![MCP 2025-11-25](https://img.shields.io/badge/MCP_Tools-25_Peptide_Tools-059669.svg)](#complete-mcp-tool-suite-25-agent-tools)
[![Atomistic Engines](https://img.shields.io/badge/Atomistic_Engines-14_Physics_%26_ML_Pipelines-D97706.svg)](#14-atomistic-folding-qm-docking--md-engines)
[![Skills](https://img.shields.io/badge/Peptide_Skills-25_Unified_Modules-7C3AED.svg)](#25-plug-and-play-peptide-skills-3-tier-ecosystem)

[**中文主页 (`README_zh.md`)**](README_zh.md) · [**Core Capabilities**](#full-stack-peptide-capabilities-at-a-glance) · [**14 Physics & ML Engines**](#14-atomistic-folding-qm-docking--md-engines) · [**25 Skills**](#25-plug-and-play-peptide-skills-3-tier-ecosystem) · [**12 Peptide Databases**](#12-harmonized-public-peptide-databases--benchmarks) · [**Closed-Loop Evaluation**](#closed-loop-benchmark-evaluation) · [**Quick Start**](#quick-start)

</div>

---

<p align="center">
  <img src="docs/assets/peppilot_architecture_en.svg" alt="PepPilot Architecture: Physics-Gated Autonomous Agent for Macrocyclic & Bicyclic Peptide Design" width="100%" />
</p>

## Why PepPilot?

General-purpose LLMs and standard protein agents break down on **drug-like non-canonical peptides**: they scramble `D`-amino acid chirality, corrupt macrocycle ring closures, mutate covalent crosslink anchors during lead optimization, mix incompatible assay endpoints (e.g., passive `PAMPA` vs. efflux `Caco-2`, or phage enrichment vs. equilibrium $K_d$), and accept clashing 3D poses whenever a script exits cleanly.

**PepPilot** solves this by pairing **any swappable LLM** (local `vLLM`/`Ollama`, `DeepSeek`, `GLM`, `Kimi`, `Claude`, `GPT`, or **OpenAI Codex CLI / Claude Code** via MCP) with a **full-stack atomistic peptide discovery suite** and a **4-stage fail-closed physics gate**:

- **25 Native MCP Agent Tools** covering forward/reverse cyclic chemistry, 3D pocket macrocycle docking, BoltzGen/Rosetta/PepINVENT adapters, censoring-aware Pareto GP, MCTS, and Fmoc-SPPS synthesis.
- **14 Atomistic Folding, Quantum, Docking & MD Engines**: `RDKit ETKDGv3` · `Boltz-2` · `GFN2-xTB (ALPB)` · `P2Rank` · `DiffDock` · `AmberTools tleap (RESP)` · `OpenMM (ff14SB)` · `AutoDock Vina` · `CPMP` · `ProLIF` · `ESM-2`.
- **25 Unified Modular Skills** (`10` native executable engines + `5` open-source protocol adapters + `10` Adaptyv Bio community design SOPs), packaged cleanly in both source installs and standalone wheels.
- **12 Harmonized Public Peptide Databases** with assay-pooling, unit-conversion, and homolog-leakage guards (`CycPeptMPDB`, `DBAASP v3`, `GRAMPA`, `ChEMBL`, `PepBDB`, `Propedia v2.3`, `BioLiP2`, `BDB`, `CyclicPepedia`, `THPdb2`, `BIOPEP_UWM`, `RCSB/UniProt`).

---

## Full-Stack Peptide Capabilities at a Glance

| Discovery Pillar | What PepPilot Can Do Out of the Box | Representative Tools & Backends |
| :--- | :--- | :--- |
| **1. Non-Canonical & Crosslinked Chemistry** | Lossless bidirectional **`BILN ↔ HELM v2`** compilation, reverse cyclic SMILES graph decomposition, physiological pH 7.4 microstate ionization, and bRo5 permeability / protease-cleavage profiling across **head-to-tail lactams**, **disulfides**, **side-chain lactams**, **internal-Cys lariat thioethers (`clac-...@thioether(1,k)`)**, and **`TBMB / TATA / DBMB` 3-arm bicycles**. | `RDKit`, `pyPept` (322 monomer library), `cyclicpeptide` graph decomposer |
| **2. 3D Folding, Conformer & Quantum Refinement** | Build authoritative covalent crosslinked topologies, generate 3D macrocycle ensembles via **RDKit `ETKDGv3`** and **Boltz-2** co-folding, run two-stage implicit-solvent **`GFN2-xTB` (`ALPB`)** quantum geometry optimization, and cluster representative low-energy conformers by heavy-atom RMSD. | `Boltz-2`, `RDKit ETKDGv3`, `GFN2-xTB`, `MMFF94s` |
| **3. Target-Conditioned De Novo & Pocket Docking** | Audit experimental PDB chains/cofactors/missing loops, detect pockets with **`P2Rank`**, run global **`DiffDock`** blind screening, generate **`BoltzGen` / `Rosetta GenKIC` / `BindCraft`** cyclic binder protocols, and run PepPilot's native 128-pose **3D lariat/thioether pocket optimizer** with **`ProLIF`** residue-contact diagnostics. | `P2Rank`, `DiffDock`, `AutoDock Vina`, `BoltzGen`, `Rosetta GenKIC`, `BindCraft`, `ProLIF` |
| **4. Force-Field Parameterization, Relaxation & MD** | Parameterize 3-arm `TBMB` bicyclic scaffolds with multi-conformer **AMBER RESP** charges (`MSU/NMU/CMU/TMB`) via **`AmberTools tleap`**, run restrained **`OpenMM` (`ff14SB`)** complex relaxation, and execute multi-replica restartable **NPT molecular dynamics** with independent stability gating. | `AmberTools tleap`, `OpenMM (CUDA/CPU)`, `MDAnalysis` |
| **5. Multi-Objective SAR, MCTS & Wet-Lab Synthesis** | Lock covalent crosslink anchors while enumerating `D`-AA, backbone `N`-methyl, and NNAA analogs; rank batches with **censoring-aware (`<` / `>`) heteroscedastic GP**, **multi-step MCTS**, and **local `ESM-2`** scoring; plan **Fmoc-SPPS** coupling/cleavage/cyclization routes backed by 980 literature precedents. | Censored GP, UCT-MCTS, Meta `ESM-2`, `CPMP`, `PepINVENT`, `ndharms/peptide-agent` corpus |
| **6. Closed-Loop Verification & Scientific Memory** | Gate every candidate across **4 independent physics validators** (stereochemistry & crosslink graph → 3D bond/trans-amide $\omega$ geometry → pocket clash & contacts → multi-replica MD stability), track claims via **anytime-valid Tobit sequential $e$-values**, and persist **4-layer causal memory** with **ATMS rollback** of contaminated experimental rounds. | 4-Stage Validator Suite, `EpistemicEngine`, `CausalFourLayerMemory`, MCP `2025-11-25` |

---

## 14 Atomistic Folding, QM, Docking & MD Engines

Every physical engine in `src/peppilot/engines/` (`peppilot catalog`) enforces strict chemical identity—so coordinates proposed by diffusion or docking models are always verified against the authoritative stereochemical and covalent-crosslink graph:

| Pipeline Stage | Engine Name | Scientific Backend | Key Capability & Enforced Physical Invariant |
| :--- | :--- | :--- | :--- |
| **1. Covalent Topology** | `build_crosslinked_peptide_topology` | **RDKit** (`2025.9+`) | Authoritative atomistic graph, terminal caps (`Ac`/`NH2`), pH microstate charges (including `+1` sulfonium anchors), C$\alpha$ chirality & `TBMB`/`TATA`/disulfide crosslinks |
| **2. 3D Folding & Conformers** | `generate_rdkit_conformer_ensemble`<br/>`generate_boltz_conformer_ensemble`<br/>`predict_cyclic_peptide_structure` | **RDKit `ETKDGv3`**<br/>**Boltz-2** | Macrocycle distance-geometry sampling + Boltz-2 diffusion 3D structure prediction projected back onto the verified covalent topology |
| **3. Quantum Opt & Clustering** | `optimize_conformer_ensemble_with_xtb`<br/>`validate_cluster_select_conformers`<br/>`export_structure_ensemble` | **GFN2-xTB (`ALPB`)**<br/>**RDKit RMSD** | Two-stage (`normal` → `tight`) implicit-solvent semiempirical QM relaxation, checkpoint restart & farthest-point RMSD clustering |
| **4. Receptor & Pocket Audit** | `prepare_receptor`<br/>`detect_pockets` | **BioPython**<br/>**P2Rank** | Chain & explicit-cofactor retention audit, missing-loop inventory, and binding-cavity centroid hypotheses |
| **5. Global & Local Docking** | `diffdock_screen`<br/>`vina_refine` | **DiffDock**<br/>**AutoDock Vina** | Global blind diffusion docking across detected pockets followed by local score-only / refined pose evaluation |
| **6. RESP Force Field & Relaxation** | `parameterize_tbmb_scaffold`<br/>`relax_complexes` | **AmberTools `tleap`**<br/>**OpenMM (`ff14SB`)** | Multi-conformer RESP parameter bundle (`MSU/NMU/CMU/TMB`), explicit `SD–CM` covalent bond assembly, and restrained OpenMM complex minimization |
| **7. Permeability & Production MD** | `predict_cyclic_peptide_permeability`<br/>`tbmb_md_production` *(admission-gated)* | **CPMP**<br/>**OpenMM (CUDA/CPU)** | Cyclic peptide passive permeability (`PAMPA`/`Caco-2`/`MDCK`/`RRCK`) + 3-replica segmented restartable NPT MD stability trajectories |

---

## 25 Plug-and-Play Peptide Skills (3-Tier Ecosystem)

PepPilot uses a single unified `skills/` specification (100% bundled in both source checkouts and standalone wheels; auto-discovered by `PepPilotAgent`, Codex CLI, and Claude Code):

### Tier 1 — 10 Native Executable Peptide Engines (`skills/native/`)

| Skill ID | Core Implementation | Real Local Computation |
| :--- | :--- | :--- |
| **`tbmb-bicyclic-docking`** | [`engines/tbmb_bicyclic_docking.py`](src/peppilot/engines/tbmb_bicyclic_docking.py) & [`tbmb_parameter_source.py`](src/peppilot/engines/tbmb_parameter_source.py) | 3-arm `TBMB/TATA/DBMB` RESP force-field parameterization, pocket QC, `DiffDock/Vina` & `OpenMM` MD orchestration |
| **`crosslinked-peptide-structure`** | [`engines/crosslinked_peptide_structure.py`](src/peppilot/engines/crosslinked_peptide_structure.py) & [`_crosslinked_impl/`](src/peppilot/engines/_crosslinked_impl) | Crosslinked covalent topology + `RDKit ETKDGv3` conformer ensemble, chirality gates & `Boltz-2 / GFN2-xTB` pipelines |
| **`pocket-macrocycle-docking`** | [`design/pocket_docking.py`](src/peppilot/design/pocket_docking.py) | 3D explicit-H thioether & internal-Cys lariat builder (`L/D`, `N-Me`, pH 7.4) + 128-pose cavity clash-clearing & `ProLIF` contact refinement |
| **`biln-helm-compiler`** | [`chemistry/notation.py`](src/peppilot/chemistry/notation.py) *(× [`pyPept`](https://github.com/Boehringer-Ingelheim/pyPept))* | Deterministic `BILN ↔ HELM v2` compiler (`L/D`, `N-Me`, 8 medicinal NNAAs, lariats, 3-arm bicycles) → RDKit graph, microstate charge & bRo5 |
| **`four-stage-physics-validator`** | [`validators/suite.py`](src/peppilot/validators/suite.py) | Independent deterministic checks for chirality/crosslinks, 3D bond strain & trans-amide ($\omega$), pocket clash/contacts & multi-replica MD |
| **`pareto-lead-optimization`** | [`design/generators.py`](src/peppilot/design/generators.py) & [`gaussian_process.py`](src/peppilot/infra/world_model/gaussian_process.py) | Crosslink-anchor-locked analog enumeration + censoring-aware (`<`/`>`) heteroscedastic GP multi-objective batch ranking *(pseudo-target shift & variance inflation approximation)* |
| **`esm2-local-scorer`** | [`esm2-local-scorer/scripts/score_esm2.py`](skills/native/esm2-local-scorer/scripts/score_esm2.py) | Local GPU/CPU Meta `ESM-2` evolutionary pseudo-log-likelihood ($\Delta\text{LL}$) zero-shot peptide mutation scoring |
| **`peptide-biophysics-gate`** | [`peptide-biophysics-gate/scripts/screen_peptides.py`](skills/native/peptide-biophysics-gate/scripts/screen_peptides.py) | Zero-dependency CPU net charge, Eisenberg hydrophobic moment, trypsin/chymotrypsin cleavage & hemolysis pre-screening |
| **`cyclicpeptide-graph-analyzer`** | [`ecosystem.py`](src/peppilot/ecosystem.py) *(× [`dfwlab/cyclicpeptide`](https://github.com/dfwlab/cyclicpeptide))* | Reverse cyclic/branched SMILES → residue boundaries, `N`-methyl count, CIP stereocenters & macrocycle ring-size decomposition |
| **`public-peptide-db-retriever`** | [`datasets/hub.py`](src/peppilot/datasets/hub.py) | Assay- & censoring-guarded SAR retrieval across `CycPeptMPDB` (`PEPPILOT_CYCPEPTMPDB_CSV`), `DBAASP` (`PEPPILOT_DBAASP_DIR`), and live `ChEMBL` |

### Tier 2 — 5 Open-Source Ecosystem Protocol Adapters (`skills/adapters/`)

| Adapter ID | Upstream Ecosystem | What It Generates / Executes |
| :--- | :--- | :--- |
| **`boltzgen-macrocycle-adapter`** | MIT [`HannesStark/boltzgen`](https://github.com/HannesStark/boltzgen) | Target hotspot-conditioned cyclic, disulfide & TBMB bicyclic `BoltzGen` YAML specifications verified against RDKit topology |
| **`rosetta-bindcraft-adapter`** | `Rosetta GenKIC` & [`BindCraft`](https://github.com/martinpacesa/BindCraft) | RosettaScripts `GenKIC` / `PeptideCyclizeMover` closure XMLs and `BindCraft` cyclic-peptide binder configs |
| **`pepinvent-chuckles-adapter`** | AstraZeneca [`PepINVENT`](https://github.com/MolecularAI/PepINVENT) | Queries 322 `pyPept` monomers and formats masked slots (`?`) into `PepINVENT` CHUCKLES strings & RL sampling specs |
| **`spps-synthesis-rag-adapter`** | MIT [`ndharms/peptide-agent`](https://github.com/ndharms/peptide-agent) | Fmoc-SPPS difficult-coupling, cleavage & cyclization route diagnosis + retrieval over 980 experimental literature precedents |
| **`mcts-heuristic-explorer`** | MacromNex [`highplay_mcp`](https://github.com/MacromNex/highplay_mcp) | Depth 2–4 UCT Monte Carlo Tree Search over combinatorial `N`-Me / `D`-AA / NNAA modifications while locking crosslink anchors |

### Tier 3 — 10 Community Structural Design SOPs (`skills/community/adaptyvbio/`)

Integrates 10 MIT design protocols from [`adaptyvbio/protein-design-skills`](https://github.com/adaptyvbio/protein-design-skills): `protein-qc`, `binder-design`, `boltzgen`, `bindcraft`, `chai`, `ligandmpnn`, `proteinmpnn`, `rfdiffusion`, `ipsae`, and `cell-free-expression`.

> **Transparent Monomer Coverage**: The bundled `322`-monomer `pyPept` library supports catalog search and `PepINVENT` CHUCKLES masking, while full native RDKit atomistic compilation and pH microstate charge calculation cover all `20` canonical L/D amino acids, all backbone `N`-methyl variants (`meX`/`medX`), `8` medicinal NNAAs (`Aib, Nle, Orn, Dab, Hyp, Cha, Nal, hSer`), and `4` covalent cyclization/crosslinking chemistries.

---

## Complete MCP Tool Suite (25 Agent Tools)

All capabilities are exposed over pure-stdlib **MCP `2025-11-25`** (`peppilot-mcp`) for **OpenAI Codex CLI**, **Claude Code**, and **`PepPilotAgent`**:

| Capability Domain | MCP Tools (`peppilot_*`) |
| :--- | :--- |
| **Forward & Reverse Peptide Chemistry** | `peppilot_compile_notation` · `peppilot_reverse_decompose_smiles` · `peppilot_score_developability` |
| **3D Structure, Docking & De Novo Design** | `peppilot_assess_target_pdb` · `peppilot_prepare_boltzgen_spec` · `peppilot_build_pocket_macrocycle` · `peppilot_ecosystem_bridge` |
| **SAR Optimization & Synthesis Planning** | `peppilot_enumerate_modifications` · `peppilot_propose_pareto_batch` · `peppilot_mcts_optimize` · `peppilot_synthesis_plan` |
| **12-DB Public Peptide Retrieval** | `peppilot_list_public_dbs` · `peppilot_query_public_db` |
| **4-Stage Physics Gates & Controlled Jobs** | `peppilot_validate_stage` · `peppilot_catalog_domain_tools` · `peppilot_job_profiles` · `peppilot_job_submit` · `peppilot_job_manage` |
| **Plug-and-Play Skills & Lab Memory** | `peppilot_search_skills` · `peppilot_read_skill` · `peppilot_run_skill` · `peppilot_epistemic_claim` · `peppilot_causal_memory` · `peppilot_fork_audit` · `peppilot_backtrack_lineage` |

---

## 12 Harmonized Public Peptide Databases & Benchmarks

`peppilot_list_public_dbs` enforces assay-pooling, unit-conversion, and split-leakage contracts across **12 public peptide resources** (`peppilot_query_public_db` provides unified live retrieval for `CycPeptMPDB` via `PEPPILOT_CYCPEPTMPDB_CSV`, `DBAASP` via `PEPPILOT_DBAASP_DIR`, and live `ChEMBL` bioactivities; unmounted local databases return explicit `status="unmounted"` with `0` hits by default):

| Database | Scale & Modality | Primary Endpoints | Enforced Scientific Guard |
| :--- | :--- | :--- | :--- |
| **`CycPeptMPDB`** | **8,466** N-Me / cyclic / depsipeptides | `PAMPA`, `Caco-2`, `MDCK`, `RRCK` | Never pool passive `PAMPA` with efflux-affected `Caco-2`/`MDCK` without stratification |
| **`DBAASP v3`** | **22,000+** linear, cyclic, D-AA & disulfide AMPs | `MIC`, `MBC`, `HC50` (Hemolysis) | Exact MW conversion ($\mu\text{g/mL}\to\mu\text{M}$); cellular MIC $\neq$ target $K_d$ |
| **`GRAMPA`** | **51,345** peptide–bacterium pairs | $\log_{10}(\text{MIC }\mu\text{M})$ | Cross-DB & cross-species negative-transfer scoping |
| **`ChEMBL_Peptide`** | **45,000+** therapeutic peptide bioactivities | $K_d$, $K_i$, $IC_{50}$, $EC_{50}$ | Live REST retrieval preserving `<` / `>` censoring bounds |
| **`PepBDB` · `Propedia v2.3` · `BioLiP2`** | **13k–40k+** 3D protein–peptide complexes | 3D Contacts, $\Delta\text{SASA}$, $K_d/K_i$ | Cluster/family-disjoint split checker (`peppilot.jobs.data.check_split`) prevents homolog leakage |
| **`BDB` (Biopanning DB)** | **3,200+** phage/mRNA display libraries | Panning Enrichment / NGS Reads | Tagged `E4_screening_enrichment`—never pooled as equilibrium $K_d$ (`E5`) |
| **`CyclicPepedia` · `THPdb2` · `BIOPEP` · `RCSB/UniProt`** | **1.2k–220k+** clinical & crystal records | PK Half-Life, Missing Loops | Preserves uncertain endpoints (`?`, `<`, `>`) without silent coercion |

---

## Closed-Loop Benchmark Evaluation

We evaluated **4 swappable LLM backbones** (`DeepSeek-V4-Pro`, `GLM-5.4`, `Kimi-K3.1-Pro`, `DeepSeek-V4.1-Flash`) on the **2 publicly released thioether (`C–S–C`) macrocycle tasks** in [`AnewLabs/AnewDesignBench`](https://huggingface.co/datasets/AnewLabs/AnewDesignBench) (`O60885` BRD4 pocket & `P01584` IL-1$\beta$ shallow PPI interface) using AnewLabs' **unmodified official `tests/runtime/scorer.py::measure` offline static scorer** (`0–40` points; zero-dependency audit script: `python examples/recompute_ablation_table.py`).

<p align="center">
  <img src="docs/assets/peppilot_ablation_chart.svg" alt="PepPilot Multi-Model & Per-Target Ablation on Public AnewDesignBench Tasks" width="98%" />
</p>

| Swappable LLM Backbone | `Arm 1`: Bare Centroid<br/>*(No Pose Opt)* | `Arm 2`: 1-Shot +<br/>**Same 3D Pose Opt** | `Arm 3`: Best-of-4 +<br/>**Same 3D Pose Opt** *(4 builds/task)* | **`Arm 4`: `PepPilot` Closed-Loop Agent (/ 40)**<br/>*(BRD4 [builds] · IL-1$\beta$ [builds] · Contact Recall)* |
| :--- | :---: | :---: | :---: | :---: |
| **`DeepSeek-V4-Pro`** *(Official)* | `0.00` | `10.67` *(`13.33` / `8.00`)* | `10.67` *(`13.33` / `8.00`)* | **`18.00`** *(BRD4 **`20.00`** [30b] · IL-1$\beta$ **`16.00`** [40b, Cys7 lariat] · **45.0%**)* |
| **`GLM-5.4`** *(Volcengine Ark)* | `0.00` | `10.33` *(`10.00` / `10.67`)* | `8.33` *(`16.67` / `0.00`)* | **`15.00`** *(BRD4 `16.67` [48b, Cys7 lariat] · IL-1$\beta$ `13.33` [32b] · **37.5%**)* |
| **`Kimi-K3.1-Pro`** *(Volcengine Ark)* | `0.00` | `12.00` *(`13.33` / `10.67`)* | `10.33` *(`20.00` / `0.67`)* | **`13.00`** *(BRD4 **`20.00`** [25b] · IL-1$\beta$ `6.00`* [19b, `-10` clash] · **45.0%**)* |
| **`DeepSeek-V4.1-Flash`** *(Ark)* | `0.00` | `14.33` *(`23.33` / `5.33`)* | `10.00` *(`16.67` / `3.33`)* | **`12.67`** *(BRD4 `16.67` [39b] · IL-1$\beta$ `8.67`* [42b, `-10` clash] · **44.2%**)* |
| **8-Pair Equal-Weight Mean** | **`0.00`** | **`11.83 / 40.0`** | **`9.83 / 40.0`** *(32 builds)* | **`14.67 / 40.0`** *(275 builds · **5W-3T-0L** vs Arm 3; **6W-0T-2L** vs Arm 2)* |

> **Scientific Findings & Scope Boundaries**:
> - **Where Feedback Matters Most**: On the regular BRD4 pocket (`O60885`), `Best-of-4` already scores `16.67` (`PepPilot`: `18.33`, `+1.67`). On the shallow IL-1$\beta$ PPI interface (`P01584`), unguided sampling collapses to `3.00`, whereas closed-loop missing-contact diagnostics lift mean score to `11.00` (`+8.00`, `4W-0T-0L`—**82.8% of total score gain**). All 16 selected `clac-...@thioether(1,k)` leads round-trip losslessly through `peppilot_compile_notation`.
> - **Compute Budget & Leaderboard Gap**: `Arm 4` executed `275` total 3D builds vs `32` in `Arm 3` (~8.6× evaluations; post-hoc first-4-build local proxy means: `14.33` vs `12.00`) within a prompt-documented `D`-AA/lariat grammar. Furthermore, AnewDesignBench's full 10-task pass threshold (`>= 85/100`) adds `60` cloud `AnewMD` 10 ns MD points on top of `40` static points—motivating strictly budget-matched multi-target evaluations and GPU `Boltz-2 + OpenMM` induced-fit refinement (see [`CONTRIBUTING.md`](CONTRIBUTING.md)).

---

## Quick Start

Both wheel (`pip install .`) and editable (`pip install -e .`) installs bundle all **25 skills** and **14 engine contracts**; offline chemistry and 3D conformer validation require **zero API keys**:

```bash
git clone https://github.com/YuyangSunshine/PepPilot.git
cd PepPilot
pip install ".[peptide,dev]"

# 1. Run the 10-second end-to-end 3D pipeline (TBMB bicycle -> Censored GP -> 3D Lariat Conformer Gate)
python examples/quickstart_pipeline.py

# 2. Compile non-canonical macrocycles & 3-arm bicycles, run MCTS, and plan Fmoc-SPPS synthesis
peppilot compile "clac-W-dF-E-Q-Y-D-C-T-W-D-S@thioether(1,7)" --pH 7.4 --developability
peppilot compile "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)" --pH 7.4 --developability
peppilot mcts "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)" --depth 3 --iterations 45
peppilot synthesis "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)"

# 3. Inspect all 14 atomistic engines, 25 skills, and 12 public peptide databases
peppilot doctor
peppilot catalog
peppilot dbs
```

### Run as an Autonomous Agent with Any Local or Cloud LLM

```bash
# Local on-premise vLLM / Ollama (100% private, zero silent cloud fallback unless --allow-cloud-fallback is passed)
peppilot agent "Compile ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8), run depth-3 MCTS optimization, and plan Fmoc-SPPS synthesis" \
  --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-32B

# Cloud reasoning models (DeepSeek Official / Volcengine Ark / OpenAI-compatible)
peppilot agent "Query live ChEMBL bioactivities for cyclosporin analogs and decompose top cyclic SMILES" \
  --base-url https://api.deepseek.com/v1 --model deepseek-chat --api-key-env DEEPSEEK_API_KEY

# Mount all 25 MCP tools & 25 skills directly into OpenAI Codex CLI or Claude Code
peppilot mcp --install-codex
codex
```

---

## Contributing, Open Bounties & License

- **Drop-In Extensibility**: Add a new skill (`skills/native/<name>/SKILL.md` + `scripts/run.py`), register new non-natural monomers/crosslinkers (`src/peppilot/chemistry/notation.py`), or plug in external GPU models via `SubprocessWorldModelAdapter`.
- **Open Co-Building Bounties ([`CONTRIBUTING.md`](CONTRIBUTING.md))**: We welcome collaborators (including technical report co-authorship) on GPU `Boltz-2 + OpenMM` induced-fit refinement, 3D physics-rollout MCTS, stapled-peptide RESP parameters, and budget-matched multi-target benchmarks.
- **License & Citation**: Released under the **MIT License** ([`LICENSE`](LICENSE), third-party attributions in [`NOTICE`](NOTICE), citation metadata in [`CITATION.cff`](CITATION.cff)). Built upon open-source foundations from `Boehringer-Ingelheim/pyPept`, `dfwlab/cyclicpeptide`, `adaptyvbio/protein-design-skills`, `MolecularAI/PepINVENT`, `ndharms/peptide-agent`, `HannesStark/boltzgen`, `martinpacesa/BindCraft`, `MSDLLCpapers/PepThink-R1`, `houxuc-rgb/AgentPeptide`, and `MacromNex`.
