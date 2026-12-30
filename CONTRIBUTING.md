# Contributing & Open Co-Building Bounties (`PepPilot`)

`PepPilot` is built as a **pure, lightweight, single-namespace (`src/peppilot/`), zero-vendor-lock-in open-source toolkit** for linear, macrocyclic, and crosslinked bicyclic peptide design.

We welcome pull requests from computational chemists, structural biologists, ML/Agent researchers, and wet-lab peptide scientists—**especially contributors tackling the Open Co-Building Bounties below (co-authorship eligible for the upcoming `PepPilot` technical report)**.

---

## 🏗️ Repository Layout (One Clean Standard)

```text
PepPilot/
├── src/peppilot/
│   ├── chemistry/         # BILN <-> HELM v2 compiler, 322 pyPept monomers & TBMB/TATA 3-arm bicycles (44.5 KB)
│   ├── design/            # 3D pocket thioether/lariat macrocycle docking (35.6 KB) & Tobit-EI GP lead opt (31.3 KB)
│   ├── engines/           # 14 hash-pinned atomistic engines: RDKit, Boltz-2, GFN2-xTB, P2Rank, DiffDock,
│   │                      #   AmberTools TLEaP RESP, OpenMM ff14SB relaxation & segmented NPT MD, Vina, CPMP (690+ KB)
│   ├── validators/        # 4-stage deterministic physics gates (chirality, trans-amide, clash, MD stability)
│   ├── datasets/          # 12 public peptide DB connectors with unit/censoring/phage-E4 guards
│   ├── ecosystem.py       # Reverse cyclic SMILES decomposition, MCTS explorer, SPPS RAG, Rosetta/PepINVENT builders
│   ├── jobs/              # Two-tier zero-trust persistent job broker & hash-verified worker
│   ├── infra/             # Pure-stdlib SHA-256 journal, DAG lineage, causal 4-layer memory & Tobit GP
│   ├── mcp/               # Zero-dependency MCP 2025-11-25 stdio server (25 structured `peppilot_*` tools)
│   └── agent/             # Standalone pure-Python `PepPilotAgent` (100% swappable OpenAI-compatible LLMs)
├── skills/                # ONE unified skill specification with honest 3-tier maturity labeling:
│   ├── native/            #   Tier 1 (10 skills): Native executable chemistry/physics/ML engines
│   ├── adapters/          #   Tier 2 (5 skills): Validated protocol generators & corpus RAG adapters
│   └── community/         #   Tier 3 (10 skills): Upstream AdaptyvBio reference SOPs (MIT)
├── examples/              # Official AnewDesignBench 4-model x 4-arm zero-leakage evaluation & results
└── tests/                 # Pure-PepPilot deterministic pytest suite (`pytest tests/ -q`)
```

---

## 🎯 Open Co-Building Bounties (`Good First Issues` & Tech-Report Co-Authorship Tracks)

Rather than disguising lightweight protocol adapters as finished heavy engines, we maintain transparent maturity tiers and invite contributors to claim the following high-impact tracks:

### Bounty #1 — GPU Induced-Fit Co-Folding & 10 ns OpenMM Stability Loop (`AnewDesignBench` Full 10-Task SOTA)
- **Current Baseline**: `peppilot_build_pocket_macrocycle` (`src/peppilot/design/pocket_docking.py`) runs fast CPU-only rigid-body `RDKit ETKDGv3` + cavity pose search (`18.00 / 40.0` mean static score, `45.0%` contact recall on `DeepSeek-V4-Pro`).
- **Target Contribution**: Couple `src/peppilot/engines/_crosslinked_impl/boltz_structure.py` (`Boltz-2` / `Chai-1` flexible co-folding) + `src/peppilot/engines/tbmb_bicyclic_docking.py` (`OpenMM AMBER ff14SB` pocket-restrained induced-fit relaxation) + 10 ns explicit-solvent MD persistence scoring to push static contact recall above `34+/40` and benchmark across all 10 cyclic peptide tasks.

### ~~Bounty #2 — Physics-Rollout MCTS Macrocycle Optimizer~~ ✅ Completed by `@yisuanwang` ([PR #5](https://github.com/YuyangSunshine/PepPilot/pull/5))
- **Current Baseline**: `run_mcts_macrocycle_optimization` in `src/peppilot/ecosystem.py` uses a fast bRo5/N-Me/chiral heuristic proxy for UCT rollouts.
- **Target Contribution**: Plug `build_and_dock_pocket_macrocycle`, `CPMP` permeability, or `Tobit-EI GP` posterior uncertainty directly into the MCTS rollout evaluator with batched parallel child evaluation.

### ~~Bounty #3 — Stapled Peptides, Thioacetals & Peptoid Crosslinker Parameter Bundles~~ ✅ Completed by `@yisuanwang` ([PR #4](https://github.com/YuyangSunshine/PepPilot/pull/4))
- **Current Baseline**: `src/peppilot/chemistry/notation.py` and `src/peppilot/engines/tbmb_parameter_source.py` support head-to-tail lactams, disulfides, `N`-chloroacetyl thioethers/lariats, and `TBMB/TATA/DBMB` 3-arm bicycles.
- **Target Contribution**: Add all-hydrocarbon ring-closing metathesis (**Stapled Peptides**, `S5`/`R8`), dichloroacetone/perfluoroaryl cysteine staples, and $\beta$-amino acid / peptoid backbone templates with reviewed AMBER/RESP charge bundles and unit tests.

### Bounty #4 — New `Tier 1` Native Executable Peptide Skills (`skills/native/<skill-name>/`)
- **5-Minute Plug-and-Play Contract**: Drop `SKILL.md` (`tier: native-engine`, `entrypoint: scripts/run.py`) + `scripts/run.py` supporting `--describe` and JSON `stdin`—zero static JSON registry edits required!
- **High-Priority Skills Wanted**:
  1. Fine-grained hemolytic & cytotoxicity classifier trained on harmonized `DBAASP v3` (`HC50`);
  2. Serum half-life & tissue-specific protease cleavage site predictor (`THPdb2` / `PROSPERous`);
  3. Tandem MS/MS cyclic peptide fragmentation verifier;
  4. Family-disjoint Parquet dataset builders for all 12 public peptide databases in `src/peppilot/datasets/hub.py`.

### Bounty #5 — `PepPilot-Reasoner` Trajectory Distillation (SFT / GRPO on Verified Physics Traces)
- **Target Contribution**: Harvest multi-turn *"physics error / missing salt bridge → D-AA & lariat topology revision → validator pass"* trajectories from `PepPilot`'s SHA-256 `journal.jsonl` to fine-tune open-weight 8B/32B peptide tool-calling models.

---

## ✅ Pull Request Checklist

1. Install in editable mode and run the full test suite:
   ```bash
   pip install -e ".[peptide,dev]"
   pytest tests/ -q
   peppilot doctor
   ```
2. If adding a skill, place it in `skills/native/<id>/` (if backed by real local calculation) or `skills/adapters/<id>/` (if generating configs/queries for external tools), and verify `peppilot_run_skill` with `["--describe"]`.
3. Add deterministic unit tests under `tests/peptide/` covering both valid inputs and fail-closed rejection of invalid chemistry.
