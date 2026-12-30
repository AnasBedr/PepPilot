# Track #1: Real CUDA GPU OpenMM Induced-Fit & Multi-Replica Explicit-Solvent MD on AnewDesignBench

Reproducible Linux CUDA GPU execution of PepPilot's Track #1 (Issue #6) complex
assembly, pocket-shell induced-fit relaxation, staged NVT/NPT equilibration, and
hash-bound `3 × 2 ns` multi-replica explicit-solvent MD persistence loop on the
two public `AnewLabs/AnewDesignBench` macrocyclic thioether peptide tasks
(`O60885` and `P01584`).

> **License Compliance**: `AnewLabs/AnewDesignBench` files are licensed under CC
> BY-NC-ND 4.0 and are **never** redistributed in this repository. The benchmark
> script downloads task files into a temporary directory (`/tmp/anewdesignbench`)
> at runtime using the user's `HF_TOKEN` after accepting dataset terms on
> HuggingFace. Only standalone numeric evaluation metrics are recorded in
> [gpu_verification_report.json](gpu_verification_report.json).

## Reproduce (Linux CUDA GPU or Google Colab)

```bash
micromamba create -y -p /opt/t1 -c conda-forge --override-channels \
  python=3.11 openmm cuda-version=12 openmmforcefields pdbfixer \
  openff-toolkit-base openff-interchange-base openff-forcefields \
  openff-nagl openff-nagl-models rdkit prolif mdanalysis scipy numpy \
  pydantic pyyaml huggingface_hub pytest

export HF_TOKEN="<your_hf_read_token>"
export PYTHONPATH="$PWD/src"
/opt/t1/bin/python examples/openmm_induced_fit_track1/run_anewdesignbench_gpu_md.py \
  --data-dir /tmp/anewdesignbench \
  --work-dir /tmp/peppilot_track1_gpu \
  --report examples/openmm_induced_fit_track1/gpu_verification_report.json \
  --tasks O60885 P01584 \
  --platform CUDA \
  --solvent-mode explicit \
  --n-replicas 3 \
  --replica-ns 2.0 \
  --nvt-steps 12500 \
  --npt-steps 25000 \
  --segment-count 2
```

A self-contained Colab notebook is also provided at
[colab_gpu_runner.ipynb](colab_gpu_runner.ipynb).

## Observed Real CUDA GPU Verification (Zero Mocks)

**Hardware & Software**: NVIDIA `Tesla T4` GPU (`Driver 580.82.07`, `CUDA 13.0`),
`Linux 6.6.159+ x86_64`, `Python 3.11.18`, `OpenMM 8.6.1` (`CUDA` platform),
`amber14/protein.ff14SB.xml` + `OpenFF Sage 2.2.0` (`nagl`) + `TIP3P` (`150 mM NaCl`),
`2.0 fs` timestep, `12,500`-step NVT + `25,000`-step NPT equilibration,
`3 × 2.0 ns` explicit-solvent segmented production (`2` segments/replica, `200` frames/replica,
`12.0 ns` total simulated time across both complexes; wall time `39.9 min` for `O60885`,
`60.4 min` for `P01584`).

### 1. Complex Build & Induced-Fit Relaxation vs. Official `scorer.py::measure`

| Target | Sequence (Arm 4 Seed) | Total Atoms (Box) | Charge Method / `|sum(q)-Q|` | Before-MD Official Score (`/40`) | Induced-Fit `Delta E` (kJ/mol) | After-Induced-Fit Official Score (`/40`) |
|---|---|---:|---|---:|---:|---:|
| `O60885` (`cp-core-o60885-p3--thioether`) | `clac-W-L-Y-dK-N-dQ-F-V-C@thioether(1,9)` | `23,481` (`6.33 nm`) | `nagl` / `0.0` | `20.000` (`6/12` recall, `0` clash) | `-7,702,627.6` | `0.000` (`10.0` static - `10.0` rigid-crystal clash; `3/12` recall) |
| `P01584` (`cp-core-p01584-p1--thioether`) | `clac-W-dF-E-Q-Y-D-C-T-W-D-S@thioether(1,7)` | `37,028` (`7.32 nm`) | `nagl` / `0.0` | `10.667` (`4/15` recall, `0` clash) | `-339,791.4` | **`18.667`** (`7/15` recall, `0` clash; `+8.0` pts vs. seed, exceeding published `16.0` Arm 4 baseline) |

### 2. Multi-Replica Explicit-Solvent Production MD (`3 × 2.0 ns`, `CUDA`, `300 K`, `1 bar`)

| Target | Replica (Seed) | Wall Time (s) | Mean Temp (K) | Rec BB RMSD Mean / Max (Å) | Lig Pose RMSD Mean / Late / Max (Å) | 4.5 Å Native Contact Persistence Mean / Late | Explicit-Solvent Clash Fraction | `md_stability/1.0` Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `O60885` | Rep 1 (`202601`) | `756.6` | `300.02` | `1.72 / 2.50` | `4.82 / 6.26 / 7.28` | `0.835 / 0.916` (`ref=10`) | `0.0` | **FAIL** (`0/3 < 2`) |
| `O60885` | Rep 2 (`202602`) | `765.8` | `300.09` | `1.66 / 2.17` | `6.35 / 6.71 / 8.59` | `0.746 / 0.745` (`ref=11`) | `0.0` | *(late pose RMSD > 4.5 Å)* |
| `O60885` | Rep 3 (`202603`) | `766.1` | `300.07` | `1.51 / 2.04` | `4.22 / 4.84 / 6.58` | `0.847 / 0.848` (`ref=9`) | `0.0` | |
| `P01584` | Rep 1 (`202601`) | `1162.8` | `300.32` | `1.19 / 1.47` | `6.03 / 6.46 / 8.15` | `0.705 / 0.661` (`ref=13`) | `0.0` | **FAIL** (`0/3 < 2`) |
| `P01584` | Rep 2 (`202602`) | `1160.8` | `300.30` | `0.99 / 1.31` | `4.63 / 5.70 / 6.80` | `0.874 / 0.886` (`ref=12`) | `0.0` | *(late pose RMSD > 4.5 Å)* |
| `P01584` | Rep 3 (`202603`) | `1157.9` | `300.23` | `1.27 / 1.60` | `8.73 / 11.90 / 13.95` | `0.682 / 0.702` (`ref=13`) | `0.0` | |

> Note: In Table 2, `ref` is each replica's post-equilibration production frame-1 (`t = 10 ps`) `4.5 Å` native-contact residue count; `compute_md_persistence_metrics()` also accepts an explicit `reference_positions_angstrom` array to measure against a shared `t = 0` reference pose.

Full machine-readable audit: [gpu_verification_report.json](gpu_verification_report.json).

## Key Scientific Findings & Honest Negative Results

1. **Numerical stability on real non-canonical cyclic-peptide complexes**: Both `O60885` (`23,481` atoms) and `P01584` (`37,028` atoms) completed induced-fit relaxation, NVT/NPT equilibration, and `3 × 2.0 ns` explicit-solvent CUDA production with **0 NaNs**, **0 timestep-halving retries**, tight thermostat control (`300.02–300.32 K`), stable receptor folds (`0.99–1.72 Å` backbone RMSD), and **`0.0` clash frame fraction** across all `1,200` explicit-solvent trajectory frames.
2. **Induced-fit relaxation improves `P01584` static contact recall (`+75%`), but exposes a rigid-scorer trade-off on `O60885`**: On `P01584`, pocket-shell induced-fit relaxation improved official `scorer.py::measure` from `10.667` (`4/15` contacts) to **`18.667 / 40.0`** (`7/15` contacts, `0.0` clashes), surpassing the published CPU Arm 4 score (`16.0 / 40.0`). On `O60885`, pocket relaxation (`0.52 Å` receptor shift) reduced rigid-crystal recall from `6/12` to `3/12` and incurred a `10.0`-point rigid-crystal clash penalty against the frozen crystal receptor.
3. **Honest negative `md_stability/1.0` verdicts (`0/3 < 2`) validate why GPU MD feedback is essential**: Although both peptides stayed engaged in the pocket (`68.2%–87.4%` mean `4.5 Å` native contact persistence across all 6 replicas), the CPU rigid-docked starting poses underwent substantial binding-pose rearrangement (`4.22–8.73 Å` mean ligand heavy-atom RMSD; `4.84–11.90 Å` late), causing `md_stability/1.0` to fail closed (`insufficient_stable_md_replicas:0/3<2`). Furthermore, evaluating flexible-pocket MD final frames against the *frozen* crystal `receptor.mae` triggered `70–390` clash penalty points despite `0.0` actual steric clashes in the solvated complex.
4. **Scope boundary**: This PR delivers the verified CUDA OpenMM complex builder, restraints, induced-fit relaxation, equilibration, and resumable multi-replica MD infrastructure plus real `AnewDesignBench` GPU baseline diagnostics. Coupling Boltz-2 / Chai-1 co-folding proposals with closed-loop MD re-design across all 10 `AnewDesignBench` targets remains next-stage work built directly on these modules.
