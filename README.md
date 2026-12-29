<div align="center">

<img src="docs/assets/peppilot_logo.png" alt="PepPilot Logo" width="148" />

# PepPilot

### **The Physics-Gated Autonomous Agent for Macrocyclic & Bicyclic Peptide Design**

*Turn target structures and assay constraints into chemically verified, docked, and synthesis-ready cyclic peptides—powered by any local or cloud LLM.*

[![CI](https://github.com/YuyangSunshine/PepPilot/actions/workflows/peppilot-ci.yml/badge.svg)](https://github.com/YuyangSunshine/PepPilot/actions/workflows/peppilot-ci.yml)
[![Release](https://img.shields.io/badge/Release-v0.3.2_Research_Preview-0F766E.svg)](https://github.com/YuyangSunshine/PepPilot/releases/tag/v0.3.2)
[![License: MIT](https://img.shields.io/badge/License-MIT-2563EB.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](#quickstart-in-30-seconds)
[![MCP 2025-11-25](https://img.shields.io/badge/MCP_Agent_Bus-25_Tools_&_25_Skills-059669.svg)](#modular-skills--atomistic-engines)

[**中文主页 (`README_zh.md`)**](README_zh.md) · [**Quickstart**](#quickstart-in-30-seconds) · [**How PepPilot Works**](#how-peppilot-works) · [**Benchmark & Ablation**](#benchmark--closed-loop-ablation) · [**Contributing & Open Bounties**](CONTRIBUTING.md) · [**Citation**](CITATION.cff)

</div>

---

<p align="center">
  <img src="docs/assets/peppilot_architecture_en.svg" alt="PepPilot Closed-Loop Scientific Agent Architecture" width="100%" />
</p>

## What is PepPilot?

Most AI agents hallucinate broken chemistry when asked to design **non-canonical peptides**—scrambling `D`-amino acid stereocenters, breaking macrocycle ring closures, mutating covalent crosslink anchors, or silently accepting clashing 3D poses because a script exited with code `0`.

**PepPilot** is an **open-source scientific agent and MCP runtime** built specifically for **macrocyclic, lariat, and 3-arm crosslinked bicyclic peptides**:

- **Design complex peptides LLMs cannot write reliably by hand**: Natively compiles and edits `D`-amino acids, backbone `N`-methylation (`meX`), medicinal non-natural amino acids, internal-Cys lariat thioethers (`clac-...@thioether(1,k)`), and `TBMB / TATA / DBMB` 3-arm bicyclic peptides (`BILN ↔ HELM v2`).
- **Fail-closed 4-stage physics gate**: Every candidate must pass deterministic checks for **stereochemistry & crosslink topology**, **3D bond strain & trans-amide ($\omega$) planarity**, **pocket steric clash & `ProLIF` residue contacts**, and **SHA-256 deduplicated multi-replica MD stability**. Rejected designs return structured physical diagnostics that drive the agent's next redesign turn.
- **Bring any LLM, keep proprietary structures private**: Run standalone via `peppilot agent "..."` or mount directly into **OpenAI Codex CLI / Claude Code** over **MCP `2025-11-25`**. Local endpoints (`vLLM` / `Ollama` / `SGLang`) **never** silently fail over to cloud APIs unless `--allow-cloud-fallback` is explicitly enabled.

### What Can You Do With One Command?

| Workflow | Example Command / Agent Prompt | What PepPilot Executes & Verifies |
| :--- | :--- | :--- |
| **1. Target-Pocket Macrocycle Design** | `peppilot agent "Design a lariat thioether macrocycle for IL-1β pocket receptor.mae and recover missing salt bridges"` | Builds 3D `C–S–C` macrocycles (`L/D`, `N-Me`, pH 7.4 ionization), optimizes 128 cavity poses, scores `ProLIF` contacts, and iterates on missing interactions. |
| **2. Crosslinked Bicycle Lead Optimization** | `peppilot optimize "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)"` | Locks `TBMB(2,5,8)` sulfonium anchors, enumerates protease-shielding `D`-AA / `N-Me` / NNAA analogs, and ranks batches via censoring-aware (`<` / `>`) GP or MCTS. |
| **3. Non-Natural Notation & Permeability Audit** | `peppilot compile "clac-W-dF-E-Q-Y-D-C-T-W-D-S@thioether(1,7)" --developability` | Round-trips `BILN ↔ HELM v2`, verifies RDKit atomistic graph & physiological microstate charge, and scores bRo5 passive permeability & protease liabilities. |
| **4. Synthesis Route & Public SAR Retrieval** | `peppilot synthesis "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)"` | Diagnoses difficult Fmoc-SPPS couplings, cyclization dilution routes, and retrieves closest literature protocols + `CycPeptMPDB` / `DBAASP` / live `ChEMBL` SAR. |

---

## Quickstart in 30 Seconds

Works out of the box with standard `pip install` (both wheel and editable installs bundle all **25 peptide skills**, **14 atomistic tool contracts**, and monomer/synthesis corpora—zero API keys required for offline chemistry & 3D verification):

```bash
git clone https://github.com/YuyangSunshine/PepPilot.git
cd PepPilot
pip install ".[peptide,dev]"

# 1. Run the 10-second end-to-end 3D pipeline (TBMB bicycle -> Censored GP -> 3D Lariat Conformer Gate)
python examples/quickstart_pipeline.py

# 2. See Fail-Closed Physics Verification in action (invalid Ala2 crosslink anchor is caught immediately)
python -c "
import peppilot
spec = peppilot.parse_notation('clac-W-dF-E-Q-Y-D-C-T-W-D-S@thioether(1,7)', verify_rdkit=True)
print('Verified Lariat HELM:', spec.canonical_helm)

try:
    peppilot.parse_notation('ac-G-A-R-M-K-V-M-nh2@TBMB(2,4,7)')  # Residue 2 is Ala ('A'), not Met/Cys!
except ValueError as err:
    print('Fail-Closed Rejection:', err)
"
```

### Connect Your Own LLM or Coding Agent

```bash
# Option A: Pure local on-premise vLLM / Ollama (100% offline privacy, $0 API cost, zero cloud fallback)
peppilot agent "Compile ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8), run depth-3 MCTS optimization, and plan Fmoc-SPPS synthesis" \
  --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-32B

# Option B: Cloud reasoning APIs (DeepSeek / Volcengine Ark / OpenAI-compatible)
peppilot agent "Query live ChEMBL bioactivities for cyclosporin analogs and decompose top cyclic SMILES" \
  --base-url https://api.deepseek.com/v1 --model deepseek-chat --api-key-env DEEPSEEK_API_KEY

# Option C: Mount PepPilot's 25 MCP tools & 25 skills into OpenAI Codex CLI or Claude Code
peppilot mcp --install-codex
codex
```

---

## How PepPilot Works

Unlike thin prompt wrappers, PepPilot enforces **three independent verification barriers** between an LLM's proposal and an accepted scientific lead:

1. **Lossless Non-Canonical Chemistry (`src/peppilot/chemistry/notation.py`)**:
   - Deterministic bidirectional **`BILN ↔ HELM v2`** compiler across head-to-tail lactams, disulfides, side-chain lactams, `N`-chloroacetyl-to-Cys full/lariat thioethers (`clac-...@thioether(1,k)`), and `TBMB / TATA / DBMB` 3-arm bicycles.
   - **Exact Monomer Coverage**: Bundles `322` `pyPept` monomers (`assets/pypept_monomers.csv`) for catalog lookup & `PepINVENT` CHUCKLES masking, while full RDKit atomistic graph & pH microstate charge compilation natively covers all `20` canonical L/D amino acids, all backbone `N`-methyl variants (`meX` / `medX`), `8` medicinal NNAAs (`Aib, Nle, Orn, Dab, Hyp, Cha, Nal, hSer`), and `4` covalent ring/crosslink chemistries.
2. **Three-Layer Fail-Closed Job & Validator Architecture (`src/peppilot/validators/` & `src/peppilot/jobs/`)**:
   - Separates **`execution_status`** (process completion), **`artifact_validation_status`** (SHA-256 & path confinement), and **`scientific_validation_status`** (`graph/1.0`, `conformer_geometry/1.0`, `complex_interface/1.0`, and `md_stability/1.0` with strict replica path & SHA-256 content deduplication).
3. **Cross-Session Causal Lab Memory & Epistemic Audit (`src/peppilot/infra/core/`)**:
   - Persists tamper-evident SHA-256 `journal.jsonl`, cross-process `lineage.json` DAGs, 4-layer `causal_memory.json` (preserving unrecorded observational propensities as `None`), and `epistemic_state.json` (idempotent anytime-valid Tobit sequential $e$-values with dependency-directed **ATMS rollback** of contaminated experimental rounds).

---

## Benchmark & Closed-Loop Ablation

We evaluated **4 swappable LLM backbones** (`DeepSeek-V4-Pro`, `GLM-5.4`, `Kimi-K3.1-Pro`, `DeepSeek-V4.1-Flash`) on the **2 publicly released thioether (`C–S–C`) macrocycle design tasks** in [`AnewLabs/AnewDesignBench`](https://huggingface.co/datasets/AnewLabs/AnewDesignBench) (`cp-core-o60885-p3--thioether` [BRD4 pocket] and `cp-core-p01584-p1--thioether` [IL-1$\beta$ shallow PPI interface]) using AnewLabs' **unmodified official `tests/runtime/scorer.py::measure` offline static scorer** (`0–40` static points).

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

- **100% Reproducible & Auditable**: Run `python examples/recompute_ablation_table.py` (zero external dependencies) to audit every number, candidate selection rule, and per-target breakdown from [`examples/results/anewdesignbench_peptide_ablation.json`](examples/results/anewdesignbench_peptide_ablation.json). All 16 selected `clac-...@thioether(1,k)` leads in `Arm 3` & `Arm 4` round-trip losslessly through `peppilot_compile_notation`.
- **Key Scientific Finding & Transparent Boundaries**:
  1. **Where Closed-Loop Feedback Helps Most**: On the well-defined BRD4 pocket (`O60885`), independent `Best-of-4` sampling already reaches `16.67` (`PepPilot`: `18.33`, `+1.67`). On the shallow IL-1$\beta$ PPI interface (`P01584`), unguided sampling collapses to `3.00`, whereas closed-loop missing-contact diagnostics lift mean score to `11.00` (`+8.00`, `4W-0T-0L`—**82.8% of total score gain**).
  2. **Compute-Budget & Prompt Scope**: Because `PepPilotAgent` issues parallel tool calls within an 8-turn cap, `Arm 4` executed `275` 3D builds vs `32` in `Arm 3` (~8.6× evaluations) within a prompt-documented `D`-AA and internal-Cys lariat grammar (post-hoc first-4-build local proxy means: `14.33` vs `12.00`). Testing strictly **budget-matched (`4/8/16/32`-build) multi-seed comparisons across unseen targets** is our primary next experimental study.
  3. **Official Leaderboard Gap (`Pass >= 85/100`)**: The full 10-task AnewDesignBench Cyclic Peptide track adds **60 cloud `AnewMD` 10 ns MD points** to the **40 static points** (`Pass >= 85/100`; 5 of 7 frontier models score `0.0%`). Capping at `20.00 / 40.0` with fast CPU rigid-body placement bounds total score to `<= 80 / 100` (`0%` pass), directly motivating **Open Bounty #1** (`Boltz-2` induced-fit co-folding + `OpenMM` 10 ns MD) in [`CONTRIBUTING.md`](CONTRIBUTING.md).

---

## Modular Skills & Atomistic Engines

PepPilot ships **25 unified `SKILL.md` modules** (packaged inside both source checkouts and standalone wheels) alongside **14 hash-pinned atomistic engines** and **25 MCP `2025-11-25` tools**:

### 1. Tier 1 — 10 Native Executable Peptide Engines (`skills/native/`)

| Native Skill ID | Core Module | Local Scientific Computation |
| :--- | :--- | :--- |
| **`tbmb-bicyclic-docking`** | [`engines/tbmb_bicyclic_docking.py`](src/peppilot/engines/tbmb_bicyclic_docking.py) | 3-arm `TBMB/TATA/DBMB` AMBER RESP force-field sealing (`MSU/TMB`), pocket QC, `DiffDock/Vina` & `OpenMM` MD contracts |
| **`crosslinked-peptide-structure`** | [`engines/crosslinked_peptide_structure.py`](src/peppilot/engines/crosslinked_peptide_structure.py) | Covalent crosslinked RDKit graph + `ETKDGv3` 3D conformer sampling, chirality gates & `Boltz-2 / GFN2-xTB` stages |
| **`pocket-macrocycle-docking`** | [`design/pocket_docking.py`](src/peppilot/design/pocket_docking.py) | 3D thioether & internal-Cys lariat builder (`L/D`, `N-Me`, pH 7.4) + 128-pose clash clearing & `ProLIF` contact optimization |
| **`biln-helm-compiler`** | [`chemistry/notation.py`](src/peppilot/chemistry/notation.py) | Bidirectional `BILN ↔ HELM v2` compiler (`L/D`, `N-Me`, NNAAs, lariats, bicycles) → RDKit graph, charge & bRo5 metrics |
| **`four-stage-physics-validator`** | [`validators/suite.py`](src/peppilot/validators/suite.py) | Deterministic chirality, bond-strain, trans-amide ($\omega$), steric clash, pocket contact & SHA-256 deduplicated MD gates |
| **`pareto-lead-optimization`** | [`design/generators.py`](src/peppilot/design/generators.py) | Crosslink-anchor-locked SAR enumeration + censoring-aware heteroscedastic GP ranking *(pseudo-target shift & variance inflation for `<`/`>`)* |
| **`esm2-local-scorer`** | [`esm2-local-scorer/scripts/score_esm2.py`](skills/native/esm2-local-scorer/scripts/score_esm2.py) | Local GPU/CPU Meta `ESM-2` pseudo-log-likelihood ($\Delta\text{LL}$) zero-shot evolutionary mutation scoring |
| **`peptide-biophysics-gate`** | [`peptide-biophysics-gate/scripts/screen_peptides.py`](skills/native/peptide-biophysics-gate/scripts/screen_peptides.py) | Zero-dependency CPU net charge, Eisenberg hydrophobic moment, protease cleavage & hemolysis risk pre-filter |
| **`cyclicpeptide-graph-analyzer`** | [`ecosystem.py`](src/peppilot/ecosystem.py) | Reverse cyclic/branched SMILES → monomer boundaries, `N`-Me count, CIP stereocenters & macrocycle ring-size decomposition |
| **`public-peptide-db-retriever`** | [`datasets/hub.py`](src/peppilot/datasets/hub.py) | Assay- & censoring-guarded retrieval for `CycPeptMPDB` (`PEPPILOT_CYCPEPTMPDB_CSV`), `DBAASP` (`PEPPILOT_DBAASP_DIR`), and live `ChEMBL` |

### 2. Tier 2 (5 Ecosystem Protocol Adapters) & Tier 3 (10 Community Design SOPs)

- **Tier 2 Executable Adapters (`skills/adapters/`)**: `boltzgen-macrocycle-adapter` (RDKit-checked `BoltzGen` YAML), `rosetta-bindcraft-adapter` (`GenKIC` XML & `BindCraft` configs), `pepinvent-chuckles-adapter` (`pyPept` 322-monomer masked CHUCKLES), `spps-synthesis-rag-adapter` (Fmoc-SPPS rules + 980-entry synthesis corpus), and `mcts-heuristic-explorer` (fast UCT combinatorial tree pre-explorer).
- **Tier 3 Community Reference SOPs (`skills/community/adaptyvbio/`)**: 10 MIT design guides from [`adaptyvbio/protein-design-skills`](https://github.com/adaptyvbio/protein-design-skills) (`protein-qc`, `binder-design`, `boltzgen`, `bindcraft`, `chai`, `ligandmpnn`, `proteinmpnn`, `rfdiffusion`, `ipsae`, `cell-free-expression`).

<details>
<summary><b>Click to expand: Full Inventory of 14 Atomistic Engines, 25 MCP Tools & 12 Harmonized Public Peptide DBs</b></summary>

#### A. 14 Hash-Pinned Atomistic Computation Engines (`peppilot catalog`)
- **Topology & Conformers**: `build_crosslinked_peptide_topology` (RDKit), `generate_rdkit_conformer_ensemble` (ETKDGv3), `generate_boltz_conformer_ensemble` (Boltz-2), `predict_cyclic_peptide_structure` (Boltz-2).
- **QM, Clustering & Permeability**: `optimize_conformer_ensemble_with_xtb` (GFN2-xTB ALPB), `validate_cluster_select_conformers`, `export_structure_ensemble`, `predict_cyclic_peptide_permeability` (CPMP).
- **Receptor, Docking, RESP & MD**: `prepare_receptor`, `detect_pockets` (P2Rank), `diffdock_screen` (DiffDock), `parameterize_tbmb_scaffold` (AmberTools RESP `MSU/TMB`), `relax_complexes` (OpenMM `ff14SB`), `vina_refine` (AutoDock Vina), plus admission-gated `tbmb_md_production` (3-replica segmented NPT MD).

#### B. 25 MCP `2025-11-25` Agent Tools (`peppilot-mcp`)
- **Chemistry & Developability**: `peppilot_compile_notation`, `peppilot_reverse_decompose_smiles`, `peppilot_score_developability`
- **Public Peptide DB Hub**: `peppilot_list_public_dbs` (12-DB assay-pooling contracts), `peppilot_query_public_db` (live `chembl` $K_d/K_i/IC_{50}$ + local mounted `cycpeptmpdb` & `dbaasp`; unmounted DBs return honest `status="unmounted"` with `0` fake hits)
- **3D Design, SAR & Synthesis**: `peppilot_assess_target_pdb`, `peppilot_prepare_boltzgen_spec`, `peppilot_build_pocket_macrocycle`, `peppilot_enumerate_modifications`, `peppilot_propose_pareto_batch`, `peppilot_mcts_optimize`, `peppilot_synthesis_plan`, `peppilot_ecosystem_bridge`
- **Physics Gates, Jobs, Skills & Lab Memory**: `peppilot_validate_stage`, `peppilot_catalog_domain_tools`, `peppilot_job_profiles`, `peppilot_job_submit`, `peppilot_job_manage`, `peppilot_search_skills`, `peppilot_read_skill`, `peppilot_run_skill`, `peppilot_epistemic_claim`, `peppilot_causal_memory`, `peppilot_fork_audit`, `peppilot_backtrack_lineage`

#### C. 12 Harmonized Public Peptide Databases (`peppilot dbs`)
`CycPeptMPDB` (8,466 macrocycles; PAMPA vs efflux Caco-2/MDCK guard), `DBAASP v3` (22k+ AMPs; $\mu\text{g/mL}\to\mu\text{M}$ guard), `GRAMPA` (51k+ MIC pairs), `ChEMBL_Peptide` (live REST $K_d/K_i/IC_{50}$ with `<`/`>` censoring), `PepBDB`, `Propedia v2.3`, `BioLiP2` (homolog-leakage split guard via `peppilot.jobs.data.check_split`), `BDB` (`E4` phage enrichment never pooled as `E5` $K_d$), `CyclicPepedia`, `THPdb2`, `BIOPEP_UWM`, and `RCSB_UniProt`.

</details>

---

## Extend PepPilot in 5 Minutes & Join Open Bounties

- **Add a new skill**: Drop `SKILL.md` + `scripts/run.py` (`--describe` + JSON `stdin`) into `skills/native/` or `skills/adapters/`—auto-discovered by `PepPilotAgent` and Codex CLI with `ProcessScope` sandboxing and SHA-256 lineage receipts.
- **Add new non-natural monomers or crosslinkers**: Register SMILES templates in [`src/peppilot/chemistry/notation.py`](src/peppilot/chemistry/notation.py) (`NNAA_MONOMERS` / `CROSSLINK_COMPONENTS`) to unlock instant BILN/HELM compilation and RDKit validation.
- **Collaborate on Open Research Bounties ([`CONTRIBUTING.md`](CONTRIBUTING.md))**: We actively welcome contributors (including co-authorship on the upcoming technical report) across GPU `Boltz-2 + OpenMM` induced-fit macrocycle refinement, 3D physics-rollout MCTS, stapled-peptide RESP parameters, and budget-matched multi-target benchmarks.

## License & Citation

Released under the **MIT License** ([`LICENSE`](LICENSE), third-party attributions in [`NOTICE`](NOTICE)). Built in gratitude upon open-source foundations from `Boehringer-Ingelheim/pyPept`, `dfwlab/cyclicpeptide`, `adaptyvbio/protein-design-skills`, `MolecularAI/PepINVENT`, `ndharms/peptide-agent`, `HannesStark/boltzgen`, `martinpacesa/BindCraft`, `MSDLLCpapers/PepThink-R1`, `houxuc-rgb/AgentPeptide`, and `MacromNex`. If PepPilot helps your research, please cite [`CITATION.cff`](CITATION.cff).
