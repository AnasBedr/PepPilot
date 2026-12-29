"""Target Protein & Peptide-Bridge Structure / Folding / Energy Suite (`peppilot.protein`).

Cleanly restores and unifies the essential macromolecule-side upstream/downstream capabilities
that sit right above peptides in target-conditioned discovery:
1. Structure & Sequence Acquisition + Binding-Site Analysis:
   - `fetch_pdb_structure`, `fetch_sequence_by_uniprot_id`, `parse_pdb_chains`,
     `extract_sequence_from_fasta`, `identify_binding_sites`, `find_binding_site_residues`
2. Macromolecule & Peptide Folding + Energy / Relaxation:
   - `run_local_alphafold2` (ColabFold local GPU inference, env-configured `PEPPILOT_COLABFOLD_BIN/DATA`)
   - `predict_structure_esmfold` (public ESM Atlas API or configured `PEPPILOT_DRYLABS_API_BASE`)
   - `omegafold_predict_structure`, `mmseqs2_generate_msa`, `evoef2_calculate_energy` (configurable DryLabs endpoint)
   - `relax_structure_amber`, `compute_structure_energy` (local OpenMM `amber14-all` energy/minimization)
3. ESM-2 Evolutionary Scoring & Protein Developability Predictors:
   - `evaluate_mutations_with_esm2`, `evaluate_mutation_matrix_with_esm2` (additive + contextual + epistasis delta),
     `predict_protein_contacts_with_esm2`, `extract_protein_embeddings_with_esm2`
   - `netsolp_predict_solubility`, `pptstab_predict_tm`, `deeptp_predict_protein_properties`,
     `ephod_predict_optimal_ph`, `saprot_predict_function` (configurable service endpoints via env vars;
     never hardcode private IPs and never fabricate simulated scores when unavailable)
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Literal
from uuid import uuid4



_ESM_MODEL_CACHE: dict[str, Any] = {}

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}


def _validate_aa_seq(sequence: str) -> str:
    seq = re.sub(r"\s+", "", sequence or "").upper()
    if not seq or not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWYBXZU]+", seq):
        raise ValueError("Sequence must contain valid amino-acid letters.")
    return seq


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _require_endpoint(env_var: str, service_name: str) -> str:
    url = os.environ.get(env_var, "").strip().rstrip("/")
    if not url:
        raise ValueError(
            f"{service_name} endpoint is not configured. Set environment variable `{env_var}` "
            f"(e.g., `export {env_var}=http://<host>:<port>`) to invoke {service_name}."
        )
    return url


def _submit_drylabs_job(
    model_name: str,
    form_data: dict[str, Any],
    *,
    timeout: int = 300,
    poll_interval: int = 10,
) -> dict[str, Any]:
    base = _require_endpoint("PEPPILOT_DRYLABS_API_BASE", model_name)
    calc_url = os.environ.get("PEPPILOT_DRYLABS_CALC_URL", f"{base}/drylabs/calc")
    result_url = os.environ.get("PEPPILOT_DRYLABS_RESULT_URL", f"{base}/drylabs/result")
    import requests
    calc_resp = requests.post(
        calc_url,
        json={"name": model_name, "form": json.dumps(form_data, ensure_ascii=False)},
        headers={"Content-Type": "application/json"},
        timeout=60,
    )
    calc_resp.raise_for_status()
    job_id = calc_resp.json().get("job_id")
    if not job_id:
        raise RuntimeError(f"{model_name} did not return a job_id.")
    res_resp = requests.post(
        result_url,
        json={"model": model_name, "job_id": job_id, "timeout": timeout, "poll_interval": poll_interval},
        headers={"Content-Type": "application/json"},
        timeout=timeout + 30,
    )
    res_resp.raise_for_status()
    result_data = res_resp.json()
    if result_data.get("status") not in (0, "ok", "success"):
        raise RuntimeError(f"{model_name} remote job failed: {result_data}")
    return {"status": "ok", "model": model_name, "job_id": job_id, "result": result_data}


# =============================================================================
# 1. PDB, UniProt, Chain Parsing & Binding-Site Geometry (Category 3)
# =============================================================================


def fetch_pdb_structure(pdb_id: str, *, include_content: bool = False) -> dict[str, Any]:
    """Download a PDB file from RCSB PDB by 4-character accession code."""
    clean_id = (pdb_id or "").strip().upper()
    if not re.fullmatch(r"[0-9A-Z]{4}", clean_id):
        raise ValueError(f"PDB ID must be 4 alphanumeric characters, got: {pdb_id!r}")
    import requests
    resp = requests.get(f"https://files.rcsb.org/download/{clean_id}.pdb", timeout=60)
    resp.raise_for_status()
    content = resp.text
    atom_count = sum(1 for ln in content.splitlines() if ln.startswith("ATOM  "))
    out: dict[str, Any] = {
        "status": "ok",
        "pdb_id": clean_id,
        "line_count": content.count("\n"),
        "atom_count": atom_count,
        "preview": content[:500],
    }
    if include_content:
        out["pdb_content"] = content
    return out


def fetch_sequence_by_uniprot_id(uniprot_id: str) -> dict[str, Any]:
    """Retrieve a canonical protein FASTA sequence and metadata from UniProt REST API."""
    uid = (uniprot_id or "").strip().upper()
    if not re.fullmatch(r"[A-Z0-9_-]{4,20}", uid):
        raise ValueError(f"Invalid UniProt accession: {uniprot_id!r}")
    import requests
    resp = requests.get(f"https://rest.uniprot.org/uniprotkb/{uid}.fasta", timeout=30)
    resp.raise_for_status()
    parsed = extract_sequence_from_fasta(resp.text)
    header = next((ln[1:].strip() for ln in resp.text.splitlines() if ln.startswith(">")), uid)
    return {
        "status": "ok",
        "uniprot_id": uid,
        "header": header,
        "length": parsed["length"],
        "sequence": parsed["sequence"],
    }


def extract_sequence_from_fasta(fasta_content: str) -> dict[str, Any]:
    """Extract clean amino-acid sequence(s) from FASTA text."""
    records: list[dict[str, Any]] = []
    cur_header = "sequence_1"
    cur_lines: list[str] = []
    for raw in (fasta_content or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur_lines:
                seq = re.sub(r"[^A-Za-z]", "", "".join(cur_lines)).upper()
                records.append({"header": cur_header, "sequence": seq, "length": len(seq)})
            cur_header = line[1:].strip() or f"sequence_{len(records) + 1}"
            cur_lines = []
        else:
            cur_lines.append(line)
    if cur_lines:
        seq = re.sub(r"[^A-Za-z]", "", "".join(cur_lines)).upper()
        records.append({"header": cur_header, "sequence": seq, "length": len(seq)})
    if not records or not records[0]["sequence"]:
        raise ValueError("No valid sequence found in FASTA content.")
    return {
        "status": "ok",
        "sequence": records[0]["sequence"],
        "length": records[0]["length"],
        "record_count": len(records),
        "records": records,
    }


def parse_pdb_chains(pdb_content: str, *, chain_id: str | None = None) -> dict[str, Any]:
    """Parse PDB content (or file path) into chain IDs, residue counts, and exact sequences."""
    text = Path(pdb_content).read_text(encoding="utf-8", errors="ignore") if len(pdb_content) < 512 and Path(pdb_content).is_file() else pdb_content
    chains: dict[str, dict[str, Any]] = {}
    seen: dict[str, set[str]] = {}
    for line in text.splitlines():
        if not line.startswith("ATOM  "):
            continue
        ch = line[21].strip() or "_"
        if chain_id and ch != chain_id:
            continue
        res_name = line[17:20].strip().upper()
        res_seq = line[22:27].strip()
        key = f"{res_name}:{res_seq}"
        chains.setdefault(ch, {"residue_count": 0, "sequence": []})
        seen.setdefault(ch, set())
        if key not in seen[ch]:
            seen[ch].add(key)
            chains[ch]["residue_count"] += 1
            chains[ch]["sequence"].append(THREE_TO_ONE.get(res_name, "X"))

    formatted = {
        ch: {
            "residue_count": info["residue_count"],
            "sequence": "".join(info["sequence"]),
        }
        for ch, info in chains.items()
    }
    return {"status": "ok", "chain_count": len(formatted), "chains": formatted}


def identify_binding_sites(
    pdb_content: str,
    *,
    radius_angstrom: float = 5.0,
    ligand_resname: str | None = None,
) -> dict[str, Any]:
    """Identify target binding-pocket residues within `radius_angstrom` of bound hetero-ligands."""
    text = Path(pdb_content).read_text(encoding="utf-8", errors="ignore") if len(pdb_content) < 512 and Path(pdb_content).is_file() else pdb_content
    ligand_atoms: list[tuple[float, float, float, str]] = []
    protein_atoms: list[tuple[float, float, float, str, str, int]] = []

    for line in text.splitlines():
        if line.startswith("HETATM"):
            rname = line[17:20].strip().upper()
            if rname in {"HOH", "WAT", "DOD"}:
                continue
            if ligand_resname and rname != ligand_resname.upper():
                continue
            try:
                ligand_atoms.append((float(line[30:38]), float(line[38:46]), float(line[46:54]), rname))
            except ValueError:
                continue
        elif line.startswith("ATOM  "):
            try:
                protein_atoms.append(
                    (
                        float(line[30:38]),
                        float(line[38:46]),
                        float(line[46:54]),
                        line[17:20].strip().upper(),
                        line[21].strip() or "_",
                        int(line[22:26]),
                    )
                )
            except ValueError:
                continue

    if not ligand_atoms:
        return {
            "status": "no_ligands_found",
            "ligands_detected": [],
            "binding_site_residues": [],
            "note": "No non-water HETATM ligands found; supply center_chain/center_residue_id to find_binding_site_residues instead.",
        }

    r2 = float(radius_angstrom) ** 2
    hits: set[tuple[str, int, str]] = set()
    for lx, ly, lz, _ in ligand_atoms:
        for px, py, pz, rname, ch, rnum in protein_atoms:
            if (px - lx) ** 2 + (py - ly) ** 2 + (pz - lz) ** 2 <= r2:
                hits.add((ch, rnum, rname))

    return {
        "status": "ok",
        "radius_angstrom": float(radius_angstrom),
        "ligands_detected": sorted({a[3] for a in ligand_atoms}),
        "binding_site_count": len(hits),
        "binding_site_residues": [f"{rname}{rnum}:{ch}" for ch, rnum, rname in sorted(hits)],
    }


def find_binding_site_residues(
    pdb_content: str,
    *,
    chain_id: str,
    center_residue_id: int,
    radius_angstrom: float = 5.0,
) -> dict[str, Any]:
    """Find all neighboring residues within `radius_angstrom` of an anchor residue (`chain_id`, `center_residue_id`)."""
    text = Path(pdb_content).read_text(encoding="utf-8", errors="ignore") if len(pdb_content) < 512 and Path(pdb_content).is_file() else pdb_content
    center_atoms: list[tuple[float, float, float]] = []
    other_atoms: list[tuple[float, float, float, str, int, str]] = []
    for line in text.splitlines():
        if not line.startswith("ATOM  "):
            continue
        try:
            ch = line[21].strip() or "_"
            rnum = int(line[22:26])
            rname = line[17:20].strip().upper()
            pt = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            continue
        if ch == chain_id and rnum == int(center_residue_id):
            center_atoms.append(pt)
        else:
            other_atoms.append((*pt, ch, rnum, rname))

    if not center_atoms:
        raise ValueError(f"Center residue {chain_id}:{center_residue_id} not found in PDB content.")

    r2 = float(radius_angstrom) ** 2
    nearby: set[tuple[str, int, str]] = set()
    for cx, cy, cz in center_atoms:
        for ox, oy, oz, ch, rnum, rname in other_atoms:
            if (ox - cx) ** 2 + (oy - cy) ** 2 + (oz - cz) ** 2 <= r2:
                nearby.add((ch, rnum, rname))

    return {
        "status": "ok",
        "center": f"{chain_id}:{center_residue_id}",
        "radius_angstrom": float(radius_angstrom),
        "nearby_count": len(nearby),
        "nearby_residues": [f"{rname}{rnum}:{ch}" for ch, rnum, rname in sorted(nearby)],
    }


# =============================================================================
# 2. Folding, MSA, AMBER Relaxation & Energy Scoring (Category 1)
# =============================================================================


def run_local_alphafold2(
    sequence: str,
    *,
    msa_mode: Literal["mmseqs2_uniref_env", "single_sequence"] = "mmseqs2_uniref_env",
    output_dir: str | Path | None = None,
    timeout_s: int = 900,
) -> dict[str, Any]:
    """Run real local AlphaFold2 inference through configured ColabFold (`PEPPILOT_COLABFOLD_BIN` & `PEPPILOT_COLABFOLD_DATA`)."""
    seq = _validate_aa_seq(sequence)
    if not (16 <= len(seq) <= 1000):
        raise ValueError(f"Local AlphaFold2 supports sequences of length 16..1000, got {len(seq)}.")
    binary = os.environ.get("PEPPILOT_COLABFOLD_BIN") or shutil.which("colabfold_batch")
    data_dir = os.environ.get("PEPPILOT_COLABFOLD_DATA", "")
    if not binary or not Path(binary).is_file() or not data_dir:
        return {
            "status": "unavailable",
            "method": "AlphaFold2 via ColabFold",
            "error": "Configure PEPPILOT_COLABFOLD_BIN and PEPPILOT_COLABFOLD_DATA with installed ColabFold and AlphaFold2 weights.",
        }

    folder = Path(output_dir) if output_dir else (Path.cwd() / ".peppilot_runs" / "alphafold2" / uuid4().hex[:12])
    folder.mkdir(parents=True, exist_ok=True)
    fasta = folder / "input.fasta"
    fasta.write_text(f">query\n{seq}\n", encoding="utf-8")
    pred_dir = folder / "prediction"
    cmd = [
        str(binary), str(fasta), str(pred_dir),
        "--data", str(data_dir),
        "--model-type", "alphafold2_ptm",
        "--num-models", "1",
        "--model-order", "1",
        "--num-recycle", "3",
        "--random-seed", "0",
        "--msa-mode", msa_mode,
    ]
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = os.environ.get("PEPPILOT_COLABFOLD_GPU", "0")
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

    log_path = folder / "process.log"
    with log_path.open("w", encoding="utf-8") as log_f:
        proc = subprocess.run(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, timeout=timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(f"ColabFold failed with exit code {proc.returncode}; see {log_path}")

    structures = sorted(pred_dir.glob("*unrelaxed_rank_001*.pdb"))
    scores = sorted(pred_dir.glob("*scores_rank_001*.json"))
    if len(structures) != 1 or len(scores) != 1:
        raise RuntimeError(f"Expected 1 ranked PDB & 1 score JSON in {pred_dir}")

    score_data = json.loads(scores[0].read_text(encoding="utf-8"))
    plddt = [float(v) for v in score_data.get("plddt", [])]
    mean_plddt = round(sum(plddt) / len(plddt), 2) if plddt else None
    return {
        "status": "ok",
        "method": "AlphaFold2 via ColabFold",
        "msa_mode": msa_mode,
        "sequence_length": len(seq),
        "mean_plddt": mean_plddt,
        "structure_path": str(structures[0]),
        "scores_path": str(scores[0]),
        "structure_sha256": _sha256_file(structures[0]),
    }


def predict_structure_esmfold(sequence: str, *, output_pdb_path: str | Path | None = None) -> dict[str, Any]:
    """Predict 3D protein/peptide structure via public ESMFold Atlas API (or configured DryLabs ESMFold)."""
    seq = _validate_aa_seq(sequence)
    if len(seq) > 1022:
        raise ValueError("ESMFold supports sequences up to 1022 residues.")
    import requests
    resp = requests.post(
        os.environ.get("PEPPILOT_ESMFOLD_API_URL", "https://api.esmatlas.com/foldSequence/v1/pdb/"),
        data=seq,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        timeout=120,
    )
    resp.raise_for_status()
    pdb_text = resp.text
    b_factors = []
    atom_count = 0
    for line in pdb_text.splitlines():
        if line.startswith("ATOM  "):
            atom_count += 1
            if line[12:16].strip() == "CA":
                try:
                    b_factors.append(float(line[60:66]))
                except ValueError:
                    pass
    mean_plddt = round(sum(b_factors) / len(b_factors), 2) if b_factors else None
    saved_path = None
    if output_pdb_path:
        p = Path(output_pdb_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(pdb_text, encoding="utf-8")
        saved_path = str(p)
    return {
        "status": "ok",
        "method": "ESMFold",
        "sequence_length": len(seq),
        "atom_count": atom_count,
        "mean_plddt": mean_plddt,
        "output_pdb_path": saved_path,
        "pdb_preview": pdb_text[:400],
    }


def omegafold_predict_structure(
    sequence: str,
    *,
    number_cycles: int = 10,
    model_version: Literal["Version 2", "Version 1"] = "Version 2",
    timeout: int = 300,
) -> dict[str, Any]:
    """Predict 3D structure via configured OmegaFold service (`PEPPILOT_DRYLABS_API_BASE`)."""
    seq = _validate_aa_seq(sequence)
    return _submit_drylabs_job(
        "OmegaFold",
        {
            "Input Sequence": {"type": "str", "value": seq, "sequence": "aa"},
            "Number Cycles": {"type": "int", "value": int(number_cycles)},
            "Model Version": {"type": "option", "value": model_version},
        },
        timeout=timeout,
    )


def mmseqs2_generate_msa(
    sequence: str,
    *,
    mode: Literal["unpaired", "paired", "unpaired_paired"] = "unpaired",
    coverage: int = 50,
    identity_threshold: int = 90,
    max_msa: int = 2048,
    timeout: int = 300,
) -> dict[str, Any]:
    """Generate a multiple sequence alignment via configured MMseqs2 service (`PEPPILOT_DRYLABS_API_BASE`)."""
    seq = _validate_aa_seq(sequence)
    return _submit_drylabs_job(
        "mmseqs2 MSA Generation",
        {
            "Input Sequences": {"type": "str", "value": seq, "sequence": "aa"},
            "Mode": {"type": "option", "value": mode},
            "Coverage": {"type": "int", "value": int(coverage)},
            "Identity threshold": {"type": "int", "value": int(identity_threshold)},
            "Max MSA": {"type": "int", "value": int(max_msa)},
        },
        timeout=timeout,
    )


def evoef2_calculate_energy(
    structure_pdb_url: str,
    *,
    mode: Literal["Stability", "Binding"] = "Stability",
    binding_chain_groups: str = "",
    timeout: int = 300,
) -> dict[str, Any]:
    """Compute EvoEF2 folding stability or binding energy via configured service (`PEPPILOT_DRYLABS_API_BASE`)."""
    if mode == "Binding" and not binding_chain_groups.strip():
        raise ValueError("binding_chain_groups (e.g., 'A,B') is required for Binding mode.")
    return _submit_drylabs_job(
        "EvoEF2",
        {
            "Input Structure": {"type": "file", "value": structure_pdb_url, "suffix": "pdb"},
            "Mode": {"type": "option", "value": mode},
            "Chain Groups for Binding Analysis (Optional)": {"type": "str", "value": binding_chain_groups},
        },
        timeout=timeout,
    )


def relax_structure_amber(
    pdb_content: str,
    *,
    max_iterations: int = 200,
    output_pdb_path: str | Path | None = None,
) -> dict[str, Any]:
    """Energy-minimize a protein/peptide PDB structure locally using OpenMM AMBER14."""
    text = Path(pdb_content).read_text(encoding="utf-8", errors="ignore") if len(pdb_content) < 512 and Path(pdb_content).is_file() else pdb_content
    try:
        import openmm
        from openmm import app, unit
    except ImportError:
        return {"status": "unavailable", "error": "OpenMM is not installed (install via conda-forge openmm)."}

    pdb = app.PDBFile(io.StringIO(text))
    ff = app.ForceField("amber14-all.xml")
    system = ff.createSystem(pdb.topology, nonbondedMethod=app.NoCutoff)
    integrator = openmm.VerletIntegrator(0.001 * unit.picoseconds)
    sim = app.Simulation(pdb.topology, system, integrator)
    sim.context.setPositions(pdb.positions)
    e_before = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
    sim.minimizeEnergy(maxIterations=int(max_iterations))
    state_after = sim.context.getState(getEnergy=True, getPositions=True)
    e_after = state_after.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
    saved = None
    if output_pdb_path:
        p = Path(output_pdb_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as fh:
            app.PDBFile.writeFile(pdb.topology, state_after.getPositions(), fh)
        saved = str(p)
    return {
        "status": "ok",
        "forcefield": "amber14-all",
        "max_iterations": int(max_iterations),
        "energy_before_kj_mol": round(float(e_before), 3),
        "energy_after_kj_mol": round(float(e_after), 3),
        "delta_energy_kj_mol": round(float(e_after - e_before), 3),
        "output_pdb_path": saved,
    }


def compute_structure_energy(pdb_content: str) -> dict[str, Any]:
    """Compute single-point OpenMM AMBER14 potential energy (kJ/mol) of a PDB structure."""
    text = Path(pdb_content).read_text(encoding="utf-8", errors="ignore") if len(pdb_content) < 512 and Path(pdb_content).is_file() else pdb_content
    try:
        import openmm
        from openmm import app, unit
    except ImportError:
        return {"status": "unavailable", "error": "OpenMM is not installed (install via conda-forge openmm)."}

    pdb = app.PDBFile(io.StringIO(text))
    ff = app.ForceField("amber14-all.xml")
    system = ff.createSystem(pdb.topology, nonbondedMethod=app.NoCutoff)
    sim = app.Simulation(pdb.topology, system, openmm.VerletIntegrator(0.001 * unit.picoseconds))
    sim.context.setPositions(pdb.positions)
    energy = sim.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
    return {"status": "ok", "forcefield": "amber14-all", "potential_energy_kj_mol": round(float(energy), 3)}


# =============================================================================
# 3. ESM-2 Evolutionary Scoring, Contacts, Embeddings & Developability Predictors (Category 2)
# =============================================================================


def _load_esm2(model_name: str = "esm2_t6_8M_UR50D"):
    if model_name not in _ESM_MODEL_CACHE:
        import esm
        import torch

        dev_name = os.environ.get("PEPPILOT_ESM_DEVICE") or ("cuda:0" if torch.cuda.is_available() else "cpu")
        if dev_name.startswith("cuda") and not torch.cuda.is_available():
            dev_name = "cpu"
        loader = getattr(esm.pretrained, model_name, None)
        if loader is not None:
            model, alphabet = loader()
        else:
            model, alphabet = esm.pretrained.load_model_and_alphabet(model_name)
        model = model.to(torch.device(dev_name))
        model.eval()
        _ESM_MODEL_CACHE[model_name] = (model, alphabet, torch.device(dev_name))
    return _ESM_MODEL_CACHE[model_name]


def evaluate_mutations_with_esm2(
    sequence: str,
    mutations: list[str] | str,
    *,
    model_name: str = "esm2_t6_8M_UR50D",
) -> dict[str, Any]:
    """Score point mutations (e.g. ['A12V', 'K15E']) via ESM-2 log-likelihood ratio (LLR)."""
    seq = _validate_aa_seq(sequence)
    mut_list = [m.strip() for m in mutations.split(",") if m.strip()] if isinstance(mutations, str) else [str(m).strip() for m in mutations]
    try:
        import torch

        model, alphabet, device = _load_esm2(model_name)
        _, _, tokens = alphabet.get_batch_converter()([("query", seq)])
        tokens = tokens.to(device)
        with torch.no_grad():
            out = model(tokens, repr_layers=[model.num_layers], return_contacts=False)
        log_probs = torch.log_softmax(out["logits"], dim=-1)
    except ImportError as exc:
        return {"status": "unavailable", "error": f"fair-esm / torch unavailable: {exc}", "note": "No simulated scores produced."}

    scores: dict[str, Any] = {}
    for mut in mut_list:
        m = re.fullmatch(r"([A-Z])(\d+)([A-Z])", mut.upper())
        if not m:
            scores[mut] = {"error": "invalid_mutation_format"}
            continue
        wt, pos, alt = m.group(1), int(m.group(2)), m.group(3)
        if not (1 <= pos <= len(seq)):
            scores[mut] = {"error": "position_out_of_range"}
            continue
        llr = float(log_probs[0, pos, alphabet.get_idx(alt)] - log_probs[0, pos, alphabet.get_idx(wt)])
        scores[mut] = round(llr, 4)
    return {"status": "ok", "model": model_name, "sequence_length": len(seq), "mutation_llrs": scores}


def evaluate_mutation_matrix_with_esm2(
    candidates: list[dict[str, Any]],
    *,
    model_name: str = "esm2_t6_8M_UR50D",
) -> dict[str, Any]:
    """Batch-score a mutation matrix (single & multi-mutants) separating additive LLR, contextual LLR, and epistasis delta."""
    try:
        import torch

        model, alphabet, device = _load_esm2(model_name)
        batch_converter = alphabet.get_batch_converter()
    except ImportError as exc:
        return {"status": "unavailable", "error": f"fair-esm / torch unavailable: {exc}"}

    scored: list[dict[str, Any]] = []
    for row in candidates:
        cid = str(row.get("candidate_id", "cand"))
        wt_seq = _validate_aa_seq(str(row["wildtype_sequence"]))
        muts = row.get("mutations") or []
        if isinstance(muts, str):
            muts = [m.strip() for m in re.split(r"[,;\s]+", muts) if m.strip()]

        mut_seq_chars = list(wt_seq)
        parsed_muts: list[tuple[str, int, str]] = []
        for mut in muts:
            m = re.fullmatch(r"([A-Z])(\d+)([A-Z])", mut.upper())
            if not m:
                raise ValueError(f"Invalid mutation token {mut!r} for {cid}")
            wt_aa, pos, alt_aa = m.group(1), int(m.group(2)), m.group(3)
            mut_seq_chars[pos - 1] = alt_aa
            parsed_muts.append((wt_aa, pos, alt_aa))
        mut_seq = "".join(mut_seq_chars)

        _, _, wt_tok = batch_converter([("wt", wt_seq)])
        _, _, mut_tok = batch_converter([("mut", mut_seq)])
        with torch.no_grad():
            wt_lp = torch.log_softmax(model(wt_tok.to(device))["logits"], dim=-1)
            mut_lp = torch.log_softmax(model(mut_tok.to(device))["logits"], dim=-1)

        add_llr = sum(float(wt_lp[0, pos, alphabet.get_idx(alt)] - wt_lp[0, pos, alphabet.get_idx(wt)]) for wt, pos, alt in parsed_muts)
        ctx_llr = sum(float(mut_lp[0, pos, alphabet.get_idx(alt)] - mut_lp[0, pos, alphabet.get_idx(wt)]) for wt, pos, alt in parsed_muts)
        scored.append(
            {
                "candidate_id": cid,
                "mutations": [f"{w}{p}{a}" for w, p, a in parsed_muts],
                "additive_llr": round(add_llr, 4),
                "contextual_llr": round(ctx_llr, 4),
                "epistasis_delta": round(ctx_llr - add_llr, 4) if len(parsed_muts) > 1 else None,
            }
        )
    scored.sort(key=lambda r: r["contextual_llr"], reverse=True)
    return {"status": "ok", "model": model_name, "scored_count": len(scored), "results": scored}


def predict_protein_contacts_with_esm2(
    sequence: str,
    *,
    top_k: int = 20,
    min_seq_separation: int = 6,
    model_name: str = "esm2_t6_8M_UR50D",
) -> dict[str, Any]:
    """Predict top-K long-range residue-residue contacts via ESM-2 attention heads."""
    seq = _validate_aa_seq(sequence)
    try:
        import torch

        model, alphabet, device = _load_esm2(model_name)
        _, _, tokens = alphabet.get_batch_converter()([("query", seq)])
        with torch.no_grad():
            out = model(tokens.to(device), repr_layers=[model.num_layers], return_contacts=True)
        contacts = out["contacts"][0]
    except ImportError as exc:
        return {"status": "unavailable", "error": f"fair-esm / torch unavailable: {exc}", "note": "No simulated contacts produced."}

    L = len(seq)
    pairs = [
        {"i": i + 1, "j": j + 1, "res_i": seq[i], "res_j": seq[j], "probability": round(float(contacts[i, j].item()), 4)}
        for i in range(L)
        for j in range(i + int(min_seq_separation), L)
    ]
    pairs.sort(key=lambda x: x["probability"], reverse=True)
    return {"status": "ok", "model": model_name, "sequence_length": L, "top_contacts": pairs[: int(top_k)]}


def extract_protein_embeddings_with_esm2(
    sequence: str,
    *,
    model_name: str = "esm2_t6_8M_UR50D",
) -> dict[str, Any]:
    """Extract mean-pooled ESM-2 sequence representation vector statistics & L2 norm."""
    seq = _validate_aa_seq(sequence)
    try:
        import torch

        model, alphabet, device = _load_esm2(model_name)
        _, _, tokens = alphabet.get_batch_converter()([("query", seq)])
        with torch.no_grad():
            out = model(tokens.to(device), repr_layers=[model.num_layers], return_contacts=False)
        emb = out["representations"][model.num_layers][0, 1 : len(seq) + 1].mean(0)
        vec = [round(float(x), 5) for x in emb.detach().cpu().tolist()]
        norm = round(math.sqrt(sum(v * v for v in vec)), 4)
    except ImportError as exc:
        return {"status": "unavailable", "error": f"fair-esm / torch unavailable: {exc}"}

    return {
        "status": "ok",
        "model": model_name,
        "sequence_length": len(seq),
        "embedding_dim": len(vec),
        "l2_norm": norm,
        "embedding_preview_16": vec[:16],
    }


def netsolp_predict_solubility(sequence_id: str, sequence: str) -> dict[str, Any]:
    """Predict solubility & usability via configured NetSolP service (`PEPPILOT_NETSOLP_API_BASE`)."""
    seq = _validate_aa_seq(sequence)
    base = _require_endpoint("PEPPILOT_NETSOLP_API_BASE", "NetSolP")
    import requests
    resp = requests.post(
        f"{base}/predict",
        json=[{"id": sequence_id, "sequence": seq}, {"id": "placeholder", "sequence": seq}],
        timeout=180,
    )
    resp.raise_for_status()
    data = resp.json()
    target = next((item for item in data if item.get("id") == sequence_id), None) if isinstance(data, list) else data
    return {"status": "ok", "tool": "NetSolP", "target": target}


def pptstab_predict_tm(sequence_id: str, sequence: str) -> dict[str, Any]:
    """Predict thermal melting temperature Tm (°C) via configured PPTStab service (`PEPPILOT_PPTSTAB_API_BASE`)."""
    seq = _validate_aa_seq(sequence)
    base = _require_endpoint("PEPPILOT_PPTSTAB_API_BASE", "PPTStab")
    import requests
    resp = requests.post(f"{base}/predict", json={"sequences": [seq]}, timeout=180)
    resp.raise_for_status()
    data = resp.json()
    tm = data["results"][0].get("tm") if isinstance(data, dict) and data.get("results") else None
    return {"status": "ok", "tool": "PPTStab", "sequence_id": sequence_id, "predicted_tm_c": tm, "raw": data}


def deeptp_predict_protein_properties(sequence_id: str, sequence: str) -> dict[str, Any]:
    """Predict thermophilic stability profile via configured DeepTP service (`PEPPILOT_DEEPTP_API_BASE`)."""
    seq = _validate_aa_seq(sequence)
    base = _require_endpoint("PEPPILOT_DEEPTP_API_BASE", "DeepTP")
    import requests
    resp = requests.post(f"{base}/predict_json", json={"data": [{"UniProt_id": sequence_id, "Sequence": seq}]}, timeout=180)
    resp.raise_for_status()
    return {"status": "ok", "tool": "DeepTP", "result": resp.json()}


def ephod_predict_optimal_ph(sequence_id: str, sequence: str) -> dict[str, Any]:
    """Predict optimal operating pH via configured EpHod service (`PEPPILOT_EPHOD_API_BASE`)."""
    seq = _validate_aa_seq(sequence)
    base = _require_endpoint("PEPPILOT_EPHOD_API_BASE", "EpHod")
    import requests
    resp = requests.post(f"{base}/predict_sequences", json=[{"id": sequence_id, "sequence": seq}], timeout=180)
    resp.raise_for_status()
    return {"status": "ok", "tool": "EpHod", "result": resp.json()}


def saprot_predict_function(
    structure_url: str,
    *,
    mode: Literal["Thermostability", "Metal Ion Binding", "Stability", "Binding Site"] = "Thermostability",
    sequence: str = "",
    timeout: int = 300,
) -> dict[str, Any]:
    """Predict structure-aware stability or binding sites via configured SaProt service (`PEPPILOT_DRYLABS_API_BASE`)."""
    return _submit_drylabs_job(
        "SaProt",
        {
            "Input Structure": {"type": "file", "value": structure_url, "suffix": "pdb"},
            "Mode": {"type": "option", "value": mode},
            "Stability Input Sequences": {"type": "str", "value": sequence, "sequence": "aa"},
        },
        timeout=timeout,
    )
