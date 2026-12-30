# Contributing & Open Research Tracks (`PepPilot`)

`PepPilot` is built as a **pure, modular, single-namespace (`src/peppilot/`), zero-vendor-lock-in autonomous scientific agent** for linear, macrocyclic, lariat, stapled, and crosslinked bicyclic peptide design.

We welcome pull requests from computational chemists, structural biologists, ML/Agent researchers, and wet-lab peptide scientists. **Substantial merged contributions across the Open Research Tracks below are eligible for co-authorship on the upcoming `PepPilot` technical report.**

---

## 🏗️ Repository Layout (One Clean Standard)

```text
PepPilot/
├── src/peppilot/
│   ├── chemistry/         # BILN <-> HELM v2 compiler (canonical, RCM staples, DCA/BTA/HFB/DFB, beta-AA, peptoids),
│   │                      #   322 pyPept monomers, 8 AMBER/RESP provisional bundles & small-molecule cheminformatics
│   ├── protein/           # Macromolecule upstream bridge: Local AlphaFold2/ColabFold, ESMFold, OmegaFold,
│   │                      #   MMseqs2 MSA, OpenMM AMBER14 relaxation, EvoEF2, ESM-2 epistasis & PDB pocket geometry
│   ├── design/            # 3D pocket thioether/lariat macrocycle docking, Tobit-EI GP & 6-mode Physics-Rollout MCTS
│   ├── engines/           # 14 atomistic engines: RDKit, Boltz-2, GFN2-xTB, P2Rank, DiffDock, AmberTools TLEaP RESP,
│   │                      #   OpenMM ff14SB relaxation & segmented NPT MD, Vina, CPMP
│   ├── validators/        # 4-stage deterministic physics gates (chirality, trans-amide, clash, MD stability)
│   ├── datasets/          # 12 public peptide DB connectors with unit/censoring/phage-E4 guards
│   ├── ecosystem.py       # Reverse cyclic SMILES decomposition, MCTS entry, SPPS RAG, Rosetta/PepINVENT builders
│   ├── jobs/              # Two-tier persistent job broker & worker
│   ├── infra/             # Pure-stdlib journal, DAG lineage, causal 4-layer memory, epistemic engine & Tobit GP
│   ├── mcp/               # Zero-dependency MCP 2025-11-25 stdio server (29 structured `peppilot_*` tools)
│   ├── agent/             # Standalone pure-Python `PepPilotAgent` (100% swappable OpenAI-compatible LLMs)
│   └── assets/skills/     # 1:1 packaged mirror of `skills/` for zero-config wheel installs
├── skills/                # ONE unified skill specification with honest 3-tier maturity labeling (32 skills):
│   ├── native/            #   Tier 1 (17 skills): Native executable chemistry/physics/protein/ML engines
│   ├── adapters/          #   Tier 2 (5 skills): Validated protocol generators, Physics MCTS & corpus RAG adapters
│   └── community/         #   Tier 3 (10 skills): Upstream AdaptyvBio reference SOPs (MIT)
├── examples/              # Official AnewDesignBench 4-model x 4-arm evaluation, recomputation & 3D quickstart
└── tests/                 # Deterministic pytest suite (250+ tests, `pytest tests/ -q`)
```

---

## 🗺️ Open Research Tracks (`Good First Issues` & Tech-Report Co-Authorship)

Rather than disguising lightweight protocol adapters as finished heavy engines, we maintain transparent maturity tiers and organize community collaboration around well-scoped **Open Research Tracks** (each tracked via a dedicated GitHub Issue with explicit acceptance criteria):

| Track | Research Topic | Stack / Hardware | Status | GitHub Link |
| :---: | :--- | :--- | :---: | :--- |
| **#1** | **GPU Induced-Fit Co-Folding (`Boltz-2`/`Chai-1`) & 10 ns OpenMM Stability Loop** | GPU · Structural Bio | 🟢 Open | [Issue #6](https://github.com/YuyangSunshine/PepPilot/issues/6) |
| **#2** | **Physics-Rollout MCTS Macrocycle Optimizer (`rdkit_3d`, docking, CPMP, GP)** | CPU/GPU · Search | ✅ Completed | [PR #5](https://github.com/YuyangSunshine/PepPilot/pull/5) (`@yisuanwang`) |
| **#3** | **Stapled Peptides, Thioacetals, Perfluoroaryls, $\beta$-AA & Peptoid Bundles** | CPU · Chemistry | ✅ Completed | [PR #4](https://github.com/YuyangSunshine/PepPilot/pull/4) (`@yisuanwang`) |
| **#4** | **New `Tier 1` Native Peptide Skills & Family-Disjoint Dataset Builders** | CPU · Good First Issue | 🟢 Open *(Propedia merged via [PR #21](https://github.com/YuyangSunshine/PepPilot/pull/21) `@AnasBedr`)* | [Issue #7](https://github.com/YuyangSunshine/PepPilot/issues/7) |
| **#5** | **`PepPilot-Reasoner` Trajectory Distillation (SFT / GRPO on Physics Traces)** | GPU · LLM / RL | 🟢 Open | [Issue #8](https://github.com/YuyangSunshine/PepPilot/issues/8) |
| **#6** | **Macrocycle Chameleonicity & Dual-Solvent 3D-PSA Permeability Engine** | CPU · Chemistry | ✅ Completed | [PR #17](https://github.com/YuyangSunshine/PepPilot/pull/17) (`@Linmj-Judy`) |
| **#7** | **`OpenFF` (Sage / Interchange) & Automated Multi-Conformer QM/RESP Sign-Off** | CPU/HPC · Force Fields | 🟢 Open | [Issue #10](https://github.com/YuyangSunshine/PepPilot/issues/10) |
| **#8** | **`CycPepBenchmark` & `CycPepNet` Matched-Budget Evaluation Adapters** | CPU · Good First Issue | 🟢 Open | [Issue #11](https://github.com/YuyangSunshine/PepPilot/issues/11) |
| **#9** | **Full-Atom Flow Matching & Latent Diffusion Adapters (`PepFlow`/`PepGLAD`)** | CPU/GPU · GenAI | 🟢 Open | [Issue #12](https://github.com/YuyangSunshine/PepPilot/issues/12) |
| **#10** | **Peptide-Drug Conjugate (PDC) & Covalent Warhead Linker Design Engine** | CPU · MedChem | 🟢 Open | [Issue #13](https://github.com/YuyangSunshine/PepPilot/issues/13) |
| **#11** | **MHC-II Immunogenicity & Quantitative Hemolysis ($\text{HC}_{50}$) Safety Gate** | CPU/GPU · Safety | 🟢 Open | [Issue #14](https://github.com/YuyangSunshine/PepPilot/issues/14) |
| **#12** | **SPPS Analytical Loop: LC-MS / MS2 Synthesis Product & Byproduct QC Skill** | CPU · Good First Issue | 🟢 Open | [Issue #15](https://github.com/YuyangSunshine/PepPilot/issues/15) |

### Detailed Track Descriptions

- **Track #1 ([Issue #6](https://github.com/YuyangSunshine/PepPilot/issues/6))**: Couple `Boltz-2` / `Chai-1` flexible co-folding + `OpenMM AMBER ff14SB` pocket-restrained induced-fit relaxation + 10 ns MD persistence scoring across all 10 `AnewDesignBench` cyclic peptide tasks under matched evaluation budgets.
- **Track #4 ([Issue #7](https://github.com/YuyangSunshine/PepPilot/issues/7))**: Add new `Tier 1` executable skills (e.g., serum half-life / tissue protease cleavage predictors) or homolog/family-disjoint Parquet dataset builders across the 12 public peptide databases in `src/peppilot/datasets/hub.py`.
- **Track #5 ([Issue #8](https://github.com/YuyangSunshine/PepPilot/issues/8))**: Distill verified multi-turn *"physics error → structural revision → 4-stage validator pass"* trajectories from `journal.jsonl` via SFT/GRPO/DPO into open-weight 8B–32B peptide reasoning models.
- **Track #6 ([Issue #9](https://github.com/YuyangSunshine/PepPilot/issues/9))**: Model dual-solvent macrocycle chameleonicity (polar water open state vs. apolar chloroform/lipid closed IMHB-shielded state, $\Delta\text{3D-PSA}$ and $R_g$) with RDKit / `GFN2-xTB ALPB` and benchmark against `CycPeptMPDB` PAMPA $\log P_\text{app}$.
- **Track #7 ([Issue #10](https://github.com/YuyangSunshine/PepPilot/issues/10))**: Add general `OpenFF Sage / Interchange -> OpenMM/GROMACS` parameterization plus a reproducible `Psi4` / `AmberTools` multi-conformer QM/RESP & torsion-scan sign-off pipeline to audit and promote the 8 provisional bundles in `parameter_bundles.py`.
- **Track #8 ([Issue #11](https://github.com/YuyangSunshine/PepPilot/issues/11))**: Connect `novonordisk-research/CycPepBenchmark` (3D conformer RMSD/ranking) and `molML/CycPepNet` (multi-task permeability/half-life/affinity) with matched-budget fairness checks and offline table recomputation.
- **Track #9 ([Issue #12](https://github.com/YuyangSunshine/PepPilot/issues/12))**: Add Tier-2 protocol & execution adapters for `PepFlow`, `PepGLAD`, or `CycDiff-DPO`, gating every generated 3D structure through PepPilot's 4-stage physics validator.
- **Track #10 ([Issue #13](https://github.com/YuyangSunshine/PepPilot/issues/13))**: Extend `notation.py` + add a native PDC designer skill for canonical cleavable/non-cleavable linkers (`Val-Cit-PAB`, disulfide, Maleimide–Cys, CuAAC triazole) conjugated to small-molecule payload SMILES (`ConjuPepDB` / `PDCdb`).
- **Track #11 ([Issue #14](https://github.com/YuyangSunshine/PepPilot/issues/14))**: Add MHC-II / HLA epitope presentation risk screening and family-disjoint quantitative hemolytic toxicity ($\text{HC}_{50}$) prediction calibrated on `DBAASP v3`.
- **Track #12 ([Issue #15](https://github.com/YuyangSunshine/PepPilot/issues/15))**: Build a pure-CPU analytical LC-MS / MS2 QC skill computing multi-charge ion series ($[M+nH]^{n+}$), isotope envelopes, automatic SPPS/cyclization byproduct $m/z$ libraries (deletions, linear `+2/+18 Da`, Met-ox `+16 Da`, TFA `+114 Da`, incomplete TBMB), and peak-list diagnostics.

---

## ✅ Pull Request Checklist

1. Install in editable mode and run the full test suite:
   ```bash
   pip install -e ".[peptide,dev]"
   pytest tests/ -q
   peppilot doctor
   ```
2. Keep `skills/` and `src/peppilot/assets/skills/` 1:1 synchronized (`diff -rq skills src/peppilot/assets/skills` must report zero differences) so standalone wheel installs expose the exact same skills.
3. Keep optional heavy dependencies (`rdkit`, `torch`, `openmm`, `openff`, `prolif`) lazily imported so minimal wheel installs (`pip install .`) and `--describe` calls never break without them.
4. Add deterministic unit tests under `tests/peptide/` covering both valid inputs and fail-closed rejection of invalid chemistry or unconfigured optional backends (never fabricate placeholder scores).
