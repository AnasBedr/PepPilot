# PepPilot Controlled Atomistic Job Broker & Engine Contracts

`peppilot.jobs` and `peppilot.engines` provide a hash-pinned, fail-closed persistent worker for heavy multi-step atomistic peptide calculations (`RDKit`, `Boltz-2`, `GFN2-xTB`, `P2Rank`, `DiffDock`, `AmberTools TLEaP RESP`, `OpenMM ff14SB`, `AutoDock Vina`, `CPMP`).

## CLI Usage

```bash
pip install -e ".[peptide,dev]"
peppilot catalog
peppilot submit --root /tmp/peppilot_jobs --registry registry.json --request request.json
peppilot status --root /tmp/peppilot_jobs --registry registry.json --job-id job-...
peppilot collect --root /tmp/peppilot_jobs --registry registry.json --job-id job-...
```

## Enforced Guarantees
- **Hash-Pinned Engine Sources**: `peppilot.jobs.domain.load_tools` verifies SHA-256 digests of every loaded module in `src/peppilot/engines/` before running any job.
- **No Shell Injection**: Subprocess calls reject shell metacharacters and require operator-approved executable SHA-256 digests.
- **Independent Result Validation**: `exit_code == 0` never certifies scientific validity; artifacts must pass independent `peppilot.validators.suite` checks (`graph/1.0`, `conformer_geometry/1.0`, `complex_interface/1.0`, `md_stability/1.0`).
