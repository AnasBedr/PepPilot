# PepPilot Unified Peptide Skills Directory

PepPilot enforces **one single, transparent skill standard** with **honest three-tier maturity labeling**—no opaque hashes, no static JSON megabyte registries, and zero confusion between heavy atomistic engines and lightweight protocol generators:

## Directory & Maturity Tiers

1. **`skills/native/` — Tier 1: Native Executable Peptide Engines (`10` skills)**
   Self-contained *"Light-Prompt, Heavy-CLI"* skills (`SKILL.md` + `scripts/*.py` supporting `--describe` and JSON `stdin`) backed by substantial local chemistry, physics, or deep-learning computation in `src/peppilot/`:
   - `tbmb-bicyclic-docking`: 3-arm `TBMB/TATA/DBMB` bicyclic scaffold RESP parameterization & `P2Rank/DiffDock/OpenMM/Vina` docking contract (`src/peppilot/engines/tbmb_*.py`, 515 KB).
   - `crosslinked-peptide-structure`: Atomistic covalent topology & 3D conformer ensemble builder (`RDKit ETKDGv3` + `Boltz-2` + `GFN2-xTB`, `src/peppilot/engines/_crosslinked_impl/`, 173 KB).
   - `pocket-macrocycle-docking`: 3D thioether/lariat macrocycle construction (`L/D`, `N-Me`, pH 7.4 ionization) + cavity clash-clearing & `ProLIF` pose refinement (`src/peppilot/design/pocket_docking.py`, 35.6 KB).
   - `biln-helm-compiler`: Bidirectional `BILN <-> HELM v2` compiler across 322 `pyPept` monomers & `TBMB/TATA` 3-arm bicycles (`src/peppilot/chemistry/notation.py`, 44.5 KB).
   - `four-stage-physics-validator`: Deterministic `RDKit` chirality, bond-length, trans-amide, clash, and MD stability gates (`src/peppilot/validators/suite.py`, 27.4 KB).
   - `pareto-lead-optimization`: Anchor-locked monomer modifications + censoring-aware Heteroscedastic Tobit-EI Gaussian Process (`src/peppilot/design/generators.py` & `gaussian_process.py`, 61 KB).
   - `esm2-local-scorer`: Standalone GPU/CPU Meta `ESM-2` evolutionary pseudo-log-likelihood (`ΔLL`) mutation scorer (`score_esm2.py`, 8.2 KB).
   - `peptide-biophysics-gate`: Fast zero-dependency CPU developability, Eisenberg hydrophobic moment, protease cleavage, and hemolysis filter (`screen_peptides.py`, 6.4 KB).
   - `cyclicpeptide-graph-analyzer`: Reverse cyclic/branched peptide SMILES -> monomer & ring-topology graph decomposition (`src/peppilot/ecosystem.py`).
   - `public-peptide-db-retriever`: Unit- and assay-guarded retrieval across `CycPeptMPDB` (8,466 macrocycles), `DBAASP v3`, and `ChEMBL` (`src/peppilot/datasets/hub.py`, 21.7 KB).

2. **`skills/adapters/` — Tier 2: Ecosystem Protocol & Heuristic Adapters (`5` skills)**
   Executable CLI adapters that generate validated input configs/XMLs for external community engines or run fast heuristic pre-exploration:
   - `boltzgen-macrocycle-adapter` (MIT `BoltzGen` YAML builder)
   - `rosetta-bindcraft-adapter` (`Rosetta GenKIC` XML & `BindCraft` JSON generator)
   - `pepinvent-chuckles-adapter` (AstraZeneca `PepINVENT` CHUCKLES config builder)
   - `spps-synthesis-rag-adapter` (Fmoc-SPPS route diagnostics + 980-record literature synthesis RAG)
   - `mcts-heuristic-explorer` (Fast heuristic UCT combinatorial modifier; see `CONTRIBUTING.md` Bounty #2 for 3D physics-coupled MCTS rollouts)

3. **`skills/community/adaptyvbio/` — Upstream Community Reference SOPs (`10` skills, MIT)**
   Curated workflow references from [`adaptyvbio/protein-design-skills`](https://github.com/adaptyvbio/protein-design-skills) (`boltzgen`, `bindcraft`, `chai`, `ligandmpnn`, `protein-qc`, `rfdiffusion`, `ipsae`, etc.).

## How to Contribute a New Skill (5 Minutes)
Create `skills/native/<your-skill>/` (or `skills/adapters/<your-skill>/`) with `SKILL.md` and `scripts/run.py` supporting `--describe` and JSON `stdin`. `SkillRegistry` auto-discovers it immediately—no static JSON registry edits required.


### Newly Restored Upstream/Downstream Peptide-Bridge Native Skills (`+4`)
- `protein-folding-and-energy`: Local AlphaFold2 (ColabFold), ESMFold, OmegaFold, MMseqs2 MSA, OpenMM AMBER14 relaxation & EvoEF2.
- `protein-developability-predictors`: ESM-2 mutation/epistasis matrix, contacts, embeddings, NetSolP, PPTStab, DeepTP, EpHod, SaProt.
- `pdb-binding-site-analyzer`: RCSB PDB / UniProt retrieval, chain sequence extraction, ligand-pocket & anchor-residue binding sites.
- `peptidomimetic-cheminformatics`: RDKit Ro5/Veber/bRo5/QED, Morgan/MACCS Tanimoto, SMARTS warhead search, 3D conformers, PAINS/ADMET & protein-ligand interactions.
