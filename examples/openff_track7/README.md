# Track #7: OpenFF (Sage / Interchange) & Multi-Conformer QM/RESP Sign-Off Verification

Reproducible Linux verification of PepPilot's OpenFF parameterization, OpenMM L-BFGS
minimization, Stage-2 `conformer_geometry/1.0` validation, and Psi4 `HF/6-31G*`
multi-conformer 2-stage RESP + 360° 1D torsion-scan sign-off pipeline (Issue #10).

## Reproduce (Linux, conda-forge)

```bash
micromamba create -y -n peppilot-track7 -c conda-forge \
  python=3.11 rdkit openmm openff-toolkit-base openff-interchange-base \
  openff-forcefields openff-nagl openff-nagl-models ambertools psi4 \
  pytest pydantic pyyaml requests httpx openai scipy numpy biopython
micromamba activate peppilot-track7
pip install --no-deps --no-build-isolation -e .

python examples/openff_track7/verify.py \
  --work-dir /tmp/track7_runs \
  --report examples/openff_track7/verification_report.json \
  --threads 4
pytest tests/peptide/test_openff_parameterizer.py -v
```

## Observed Linux Verification (Real Physics, Zero Mocks)

Environment: `Linux x86_64`, `Python 3.11.18`, `RDKit 2026.09.3`, `OpenMM 8.6.1`,
`openff-toolkit 0.18.0`, `openff-interchange 0.5.2`, `openff-nagl 0.5.5`,
`openff-2.2.0.offxml` (Sage), `openff-gnn-am1bcc-1.0.0.pt`, `Psi4 1.11`.

### 1. Non-Canonical Peptide OpenFF + OpenMM Minimization + Stage-2 Gate

| Benchmark Peptide | Bundle | Atoms | Charge Method | `Q` / `|sum(q)-Q|` | OpenMM `E0 -> E1` (kJ/mol) | `Delta E` (kJ/mol) | Heavy RMSD (Å) | Stage-2 `conformer_geometry/1.0` |
|---|---|---:|---|---:|---|---:|---:|---|
| `ac-A-S5-A-A-A-S5-A-nh2@RCM(2,6)` | `RCM_S5_S5` | 99 | `nagl` | `0 / 0.0` | `-29.49 -> -158.43` | `-128.94` | `0.442` | PASS (`0` clashes, `0` cis) |
| `cyclo(Nphe-Nleu-Sar-A-V-F)` | `PEPTOID_BACKBONE` | 95 | `nagl` | `0 / 0.0` | `+378.21 -> +288.11` | `-90.10` | `0.291` | PASS (`0` clashes, `0` cis) |
| `ac-G-C-A-R-A-C-G-nh2@BTA(2,6)` | `BTA_CYS2` | 90 | `nagl` | `+1 / 0.0` | `-244.10 -> -427.71` | `-183.62` | `1.064` | PASS (`0` clashes, `0` cis) |

Every run:
- Passes `charge_from_molecules=[off_mol]` explicitly into `Interchange.from_smirnoff(...)`,
- Independently verifies exported partial charges in both `Interchange["Electrostatics"]` and OpenMM `NonbondedForce` (`max_per_atom_diff_e = 0.0`),
- Exports both OpenMM (`system.xml`, `topology.pdb`, `state.xml`, `initial_conformer.sdf`) and GROMACS (`ligand.gro`, `ligand.top`, with padded cubic box vectors required by GROMACS >= 2020),
- Preserves `approved: false` (`provisional_eligible_for_approval: false`) on provisional NAGL/AM1-BCC outputs.

### 2. Multi-Conformer Psi4 `HF/6-31G*` 2-Stage RESP & 360° Torsion Scan (`BTA_CYS2`)

Audited on capped local model `bis(methylthio)methane` (`CSCSC`, representing `CB-SG-CM-SG-CB`):
- **Conformers (`K = 2`)**: gauche (`67.0°`, `-913.27353556 Ha`, 940 per-shell MKS Connolly ESP points) and trans (`178.0°`, `-913.27224761 Ha`, 951 per-shell MKS Connolly ESP points). `HF/6-31G*` reproduces the thioacetal anomeric gauche stabilization (`-0.81 kcal/mol` favoring gauche over trans).
- **2-Stage RESP charges** (Bayly et al. 1993 / AmberTools `resp.F` convention, `a1=0.0005`, `a2=0.001`, `b=0.1`, symmetry-constrained):
  - `S` (`S1`, `S3`): `-0.1301 e`
  - Central acetal `CM` (`C2`): `-0.4378 e`; `HM1/HM2`: `+0.2290 e`
  - Capping methyl `C`: `-0.2037 e`; methyl `H` (6x): `+0.1079 e`
  - Formal charge conservation: `|sum(q) - 0| = 0.0 <= 1e-4 e`
  - Multi-conformer ESP RRMS: `0.3443` (RMSE `2.370 kcal/mol/e`)
- **Full 360° 1D Torsion Scan** (`12` points, `0°..330°` in `30°` steps): total QM rotational barrier `5.57 kcal/mol` (`V3 = 3.82`, `V1 = 1.81`, `V2 = 0.64 kcal/mol`, diagnostic Fourier fit RMSE `0.53 kcal/mol` on total $E_{\text{QM}}(\phi)$).
- **Provenance Gate**: `run_multiconformer_qm_resp_signoff()` leaves `approved: false` by default (`eligible_for_approval: true`, 9 SHA-256-verified artifacts), and `promote_qm_resp_signoff_manifest()` promotes to `approved: true` only after re-verifying every check and artifact hash.

Full machine-readable audit: [verification_report.json](verification_report.json).

## Scientific Scope & Limitations

- Provisional OpenFF NAGL/AM1-BCC runs are intentionally never marked `approved: true`; they serve as fast general-purpose initial parameterizations for arbitrary non-canonical macrocycles.
- The `BTA_CYS2` ESP RRMS (`0.344`) reflects divalent sulfur lone-pair anisotropy under atom-centered point charges (without off-center virtual sites / extra points).
- The 1D torsion scan evaluates `HF/6-31G*` single points on RDKit constrained-dihedral MMFF94s geometries, and the reported Fourier series fits total $E_{\text{QM}}(\phi)$ as a diagnostic barrier audit rather than residual $E_{\text{QM}}(\phi) - E_{\text{MM, zero-torsion}}(\phi)$ (with 1-4 nonbonded subtraction) required for direct AMBER `.frcmod` `PK` parameter fitting. Production promotion of full `.frcmod` bonded terms should still undergo QM constrained geometry optimizations, QM-minus-MM residual fitting, and human review.
