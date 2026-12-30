#!/usr/bin/env python3
"""Reproducible Track #1 (Issue #6) OpenMM Induced-Fit & Multi-Replica Explicit-Solvent MD Benchmark.

Evaluates PepPilot's public AnewDesignBench macrocyclic thioether peptide tasks
(``cp-core-o60885-p3--thioether`` and ``cp-core-p01584-p1--thioether``):
1. Downloads public AnewDesignBench task files from HuggingFace into a temporary
   directory (never committed to Git; CC BY-NC-ND 4.0 compliant).
2. Builds docked starting poses using PepPilot's ``build_and_dock_pocket_macrocycle``
   on the published Arm 4 sequences (``18.00 / 40.0`` CPU static baseline).
3. Parameterizes the full protein + non-canonical cyclic thioether peptide complex
   with ``amber14/protein.ff14SB.xml`` + ``OpenFF Sage 2.2.0`` (NAGL/AM1-BCC) +
   ``TIP3P`` (150 mM NaCl).
4. Executes real OpenMM (CUDA GPU or CPU):
   - Stage 1: Restrained pocket induced-fit relaxation (``run_induced_fit_relaxation``)
   - Stage 2: Staged NVT heating + NPT equilibration (``run_staged_equilibration``)
   - Stage 3: Hash-bound segmented multi-replica production MD (``run_segmented_production``)
5. Scores before-MD, after-induced-fit, and MD-final Kabsch-aligned poses via the
   unmodified official ``tests/runtime/scorer.py::measure()`` verifier AND computes
   explicit-solvent MD trajectory persistence (receptor backbone RMSD, ligand pose
   RMSD, 4.5 A contact persistence fraction, and ``md_stability/1.0`` verdicts).
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import importlib.util
import json
import math
import os
from pathlib import Path

# Avoid inheriting Jupyter/Colab's `matplotlib_inline` backend in isolated conda envs.
if "matplotlib_inline" in os.environ.get("MPLBACKEND", ""):
    os.environ["MPLBACKEND"] = "Agg"
import platform
import struct
import sys
import time
import urllib.request
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from peppilot.design.pocket_docking import build_and_dock_pocket_macrocycle
from peppilot.engines.openmm_complex_builder import (
    build_peptide_receptor_openmm_system,
    extract_ligand_pose_from_openmm_state,
)
from peppilot.engines.openmm_complex_md import (
    allocate_replica_seeds,
    compute_md_persistence_metrics,
    run_induced_fit_relaxation,
    run_segmented_production,
    run_staged_equilibration,
)
from peppilot.engines.openmm_restraints import (
    parse_pdb_atoms,
    plan_integrator_and_protocol,
    select_restraint_atom_indices,
)

ANEWDESIGNBENCH_TASKS: list[dict[str, Any]] = [
    {
        "task_id": "cp-core-o60885-p3--thioether",
        "target_label": "O60885",
        "sequence": "clac-W-L-Y-dK-N-dQ-F-V-C@thioether(1,9)",
        "baseline_static_score_max40": 20.0,
        "baseline_static_recall": 0.50,
    },
    {
        "task_id": "cp-core-p01584-p1--thioether",
        "target_label": "P01584",
        "sequence": "clac-W-dF-E-Q-Y-D-C-T-W-D-S@thioether(1,7)",
        "baseline_static_score_max40": 16.0,
        "baseline_static_recall": 0.40,
    },
]

_HF_REQUIRED_SUBPATHS = (
    "environment/data/receptor.mae",
    "environment/data/target_interactions.json",
    "environment/data/key_interactions.json",
    "environment/data/constraints.json",
    "tests/runtime/scorer.py",
    "tests/reference/ligand.sdf",
    "tests/reference/novelty.json",
)


def ensure_task_files(data_dir: Path, task_id: str) -> Path:
    """Download public/gated AnewDesignBench task environment/data and tests/ into ``data_dir``."""
    task_dir = data_dir / "Peptide" / task_id
    marker = task_dir / "tests" / "runtime" / "scorer.py"
    rec_marker = task_dir / "environment" / "data" / "receptor.mae"
    if marker.is_file() and rec_marker.is_file():
        return task_dir

    data_dir.mkdir(parents=True, exist_ok=True)
    hf_token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        or None
    )
    if hf_token is not None:
        hf_token = hf_token.strip() or None

    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id="AnewLabs/AnewDesignBench",
            repo_type="dataset",
            token=hf_token,
            allow_patterns=[
                f"Peptide/{task_id}/environment/data/*.mae",
                f"Peptide/{task_id}/environment/data/*.json",
                f"Peptide/{task_id}/tests/**",
            ],
            local_dir=str(data_dir),
        )
        if marker.is_file() and rec_marker.is_file():
            return task_dir
    except Exception:  # noqa: BLE001 - fall back to stdlib tree API downloader
        pass

    configured_endpoint = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
    allowed_auth_hosts = {"https://huggingface.co"}
    if configured_endpoint:
        allowed_auth_hosts.add(configured_endpoint)
    candidate_hosts = [configured_endpoint] if configured_endpoint else ["https://huggingface.co", "https://hf-mirror.com"]

    def _headers_for_host(host: str) -> dict[str, str]:
        hdrs = {"User-Agent": "PepPilot-Track1"}
        # Never forward HF_TOKEN to untrusted third-party mirrors.
        if hf_token and host in allowed_auth_hosts:
            hdrs["Authorization"] = f"Bearer {hf_token}"
        return hdrs

    def _dl_tree(api_path: str) -> None:
        items = None
        last_err: Exception | None = None
        for host in candidate_hosts:
            url = f"{host}/api/datasets/AnewLabs/AnewDesignBench/tree/main/{api_path}"
            try:
                req = urllib.request.Request(url, headers=_headers_for_host(host))
                with urllib.request.urlopen(req, timeout=30) as resp:
                    items = json.loads(resp.read().decode("utf-8"))
                last_err = None
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
        if items is None:
            raise RuntimeError(f"Failed to list HF tree {api_path}: {last_err}") from last_err

        for item in items:
            rel = str(item.get("path", ""))
            if not rel or "/anewmd/" in rel or rel.endswith("/anewmd"):
                continue
            if item.get("type") == "directory":
                _dl_tree(rel)
            elif item.get("type") == "file":
                dest = data_dir / rel
                if dest.is_file() and dest.stat().st_size > 0:
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dl_err: Exception | None = None
                for host in candidate_hosts:
                    dl_url = f"{host}/datasets/AnewLabs/AnewDesignBench/resolve/main/{rel}"
                    try:
                        req = urllib.request.Request(dl_url, headers=_headers_for_host(host))
                        with urllib.request.urlopen(req, timeout=60) as resp:
                            dest.write_bytes(resp.read())
                        dl_err = None
                        break
                    except Exception as exc:  # noqa: BLE001
                        dl_err = exc
                if dl_err is not None and not dest.is_file():
                    hint = (
                        " (AnewLabs/AnewDesignBench is an auto-gated HuggingFace dataset; "
                        "accept terms at https://huggingface.co/datasets/AnewLabs/AnewDesignBench "
                        "and set HF_TOKEN in the environment.)"
                    )
                    raise RuntimeError(f"Failed to download {rel}: {dl_err}{hint}") from dl_err

    _dl_tree(f"Peptide/{task_id}/environment/data")
    _dl_tree(f"Peptide/{task_id}/tests")
    return task_dir


def grade_official_mae(task_dir: Path, cand_mae: Path) -> dict[str, Any]:
    """Run unmodified official AnewDesignBench tests/runtime/scorer.py::measure."""
    scorer_path = task_dir / "tests" / "runtime" / "scorer.py"
    parent = str(scorer_path.parent)
    added = parent not in sys.path
    if added:
        sys.path.insert(0, parent)
    try:
        spec = importlib.util.spec_from_file_location(
            f"adb_track1_{task_dir.name.replace('-', '_')}", scorer_path
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        if added and parent in sys.path:
            sys.path.remove(parent)

    ref_dir = task_dir / "tests" / "reference"
    try:
        res = mod.measure(cand_mae, ref_dir)
        return {
            "official_valid": True,
            "official_static_recall": round(float(res.get("recall", 0.0)), 4),
            "official_recovered_count": int(res.get("recovered_count", 0)),
            "official_reference_count": int(res.get("reference_count", 0)),
            "official_static_score_max40": round(float(res.get("static_score", 0.0)), 3),
            "official_clash_penalty_points": round(float(res.get("clash_penalty_points", 0.0)), 3),
            "official_cis_amide_penalty_points": round(float(res.get("cis_amide_penalty_points", 0.0)), 3),
            "official_outcome_score_static_only": round(float(res.get("outcome_score", 0.0)), 3),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "official_valid": False,
            "official_static_recall": 0.0,
            "official_static_score_max40": 0.0,
            "official_outcome_score_static_only": 0.0,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _read_dcd_solute_frames(dcd_paths: list[Path], solute_count: int) -> list[Any]:
    """Fail-closed pure-Python little/big-endian CHARMM DCD reader for first ``solute_count`` atoms."""
    import numpy as np

    if solute_count <= 0:
        raise ValueError(f"solute_count must be positive, got {solute_count!r}")

    def _read_exact(fh: Any, n_bytes: int, label: str, path: Path) -> bytes:
        buf = fh.read(n_bytes)
        if len(buf) != n_bytes:
            raise ValueError(f"Truncated DCD {label} in {path}: expected {n_bytes} B, got {len(buf)} B")
        return buf

    frames: list[Any] = []
    for path in dcd_paths:
        with path.open("rb") as fh:
            hdr_len_bytes = _read_exact(fh, 4, "header_length", path)
            le_len = struct.unpack("<i", hdr_len_bytes)[0]
            be_len = struct.unpack(">i", hdr_len_bytes)[0]
            if le_len == 84:
                endian = "<"
            elif be_len == 84:
                endian = ">"
            else:
                raise ValueError(f"Invalid DCD header marker in {path}: le={le_len}, be={be_len}")

            magic = _read_exact(fh, 4, "magic", path)
            if magic != b"CORD":
                raise ValueError(f"Invalid DCD magic in {path}: {magic!r}")
            icntrl = struct.unpack(f"{endian}20i", _read_exact(fh, 80, "icntrl", path))
            has_unitcell = bool(icntrl[10])
            hdr_end = struct.unpack(f"{endian}i", _read_exact(fh, 4, "header_end", path))[0]
            if hdr_end != 84:
                raise ValueError(f"Mismatched DCD header end marker in {path}: {hdr_end}")

            # Title block
            t_len = struct.unpack(f"{endian}i", _read_exact(fh, 4, "title_len", path))[0]
            if t_len < 0:
                raise ValueError(f"Invalid DCD title block length in {path}: {t_len}")
            _read_exact(fh, t_len, "title_body", path)
            t_end = struct.unpack(f"{endian}i", _read_exact(fh, 4, "title_end", path))[0]
            if t_end != t_len:
                raise ValueError(f"Mismatched DCD title end marker in {path}: {t_end} != {t_len}")

            # Natoms block
            n_len = struct.unpack(f"{endian}i", _read_exact(fh, 4, "natoms_len", path))[0]
            if n_len != 4:
                raise ValueError(f"Invalid DCD natoms block length in {path}: {n_len}")
            n_atoms = struct.unpack(f"{endian}i", _read_exact(fh, 4, "natoms", path))[0]
            n_end = struct.unpack(f"{endian}i", _read_exact(fh, 4, "natoms_end", path))[0]
            if n_end != 4 or n_atoms <= 0:
                raise ValueError(f"Invalid DCD natoms={n_atoms} / end={n_end} in {path}")
            if solute_count > n_atoms:
                raise ValueError(f"solute_count={solute_count} exceeds DCD n_atoms={n_atoms} in {path}")

            expected_coord_bytes = 4 * n_atoms
            tail_skip_bytes = 4 * (n_atoms - solute_count)

            while True:
                if has_unitcell:
                    uc_hdr = fh.read(4)
                    if not uc_hdr:
                        break
                    if len(uc_hdr) != 4:
                        raise ValueError(f"Truncated DCD unitcell header in {path}")
                    uc_len = struct.unpack(f"{endian}i", uc_hdr)[0]
                    if uc_len < 0:
                        raise ValueError(f"Invalid DCD unitcell length {uc_len} in {path}")
                    _read_exact(fh, uc_len, "unitcell_body", path)
                    uc_end = struct.unpack(f"{endian}i", _read_exact(fh, 4, "unitcell_end", path))[0]
                    if uc_end != uc_len:
                        raise ValueError(f"Mismatched DCD unitcell end marker in {path}")

                x_hdr = fh.read(4)
                if not x_hdr:
                    if has_unitcell:
                        raise ValueError(f"Unexpected EOF after unitcell block in {path}")
                    break
                if len(x_hdr) != 4:
                    raise ValueError(f"Truncated DCD X record header in {path}")

                axes: list[Any] = []
                for axis_name, first_hdr in (("X", x_hdr), ("Y", None), ("Z", None)):
                    rec_hdr = first_hdr if first_hdr is not None else _read_exact(fh, 4, f"{axis_name}_len", path)
                    rec_len = struct.unpack(f"{endian}i", rec_hdr)[0]
                    if rec_len != expected_coord_bytes:
                        raise ValueError(
                            f"Corrupt DCD {axis_name} block length in {path}: {rec_len} != {expected_coord_bytes}"
                        )
                    raw_solute = _read_exact(fh, 4 * solute_count, f"{axis_name}_solute", path)
                    arr = np.frombuffer(raw_solute, dtype=f"{endian}f4").astype(np.float64)
                    if tail_skip_bytes:
                        fh.seek(tail_skip_bytes, 1)
                    rec_end = struct.unpack(f"{endian}i", _read_exact(fh, 4, f"{axis_name}_end", path))[0]
                    if rec_end != expected_coord_bytes:
                        raise ValueError(
                            f"Mismatched DCD {axis_name} end marker in {path}: {rec_end} != {expected_coord_bytes}"
                        )
                    axes.append(arr)

                frames.append(np.column_stack(axes))
    return frames


def _parse_state_csv_observables(csv_paths: list[Path]) -> tuple[list[float], list[float], list[float]]:
    times_ns: list[float] = []
    temps_k: list[float] = []
    energies_kj: list[float] = []
    for path in csv_paths:
        with path.open("r", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            header = next(reader, None)
            if not header:
                raise ValueError(f"Empty OpenMM state CSV: {path}")
            cols = [c.strip().strip('"').lower() for c in header]
            t_idx = next((i for i, c in enumerate(cols) if "time" in c), 1)
            e_idx = next((i for i, c in enumerate(cols) if "potential energy" in c), 2)
            temp_idx = next((i for i, c in enumerate(cols) if "temperature" in c), 5)
            for row_num, row in enumerate(reader, start=2):
                if not row or all(not c.strip() for c in row):
                    continue
                if len(row) <= max(t_idx, e_idx, temp_idx):
                    raise ValueError(f"Malformed state CSV row {row_num} in {path}: {row!r}")
                try:
                    t_ps = float(row[t_idx])
                    pe = float(row[e_idx])
                    tk = float(row[temp_idx])
                except ValueError as exc:
                    raise ValueError(f"non_finite_state_csv_observable at {path}:{row_num}: {row!r}") from exc
                if not (math.isfinite(t_ps) and math.isfinite(pe) and math.isfinite(tk)):
                    raise ValueError(
                        f"non_finite_state_csv_observable at {path}:{row_num}: time={t_ps}, pe={pe}, temp={tk}"
                    )
                times_ns.append(t_ps / 1000.0)
                energies_kj.append(pe)
                temps_k.append(tk)
    return times_ns, temps_k, energies_kj


def run_task_pipeline(
    task_cfg: dict[str, Any],
    *,
    data_dir: Path,
    work_dir: Path,
    platform_name: str,
    solvent_mode: str,
    n_replicas: int,
    replica_ns: float,
    nvt_steps: int,
    npt_steps: int,
    segment_count: int,
    allow_reference: bool,
    hydrogen_mass_amu: float | None,
) -> dict[str, Any]:
    task_id = task_cfg["task_id"]
    task_dir = ensure_task_files(data_dir, task_id)
    rec_mae = task_dir / "environment" / "data" / "receptor.mae"
    target_json = task_dir / "environment" / "data" / "target_interactions.json"
    out_root = work_dir / task_id
    out_root.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"[{task_cfg['target_label']}] Step 1/5: Docking starting pose ({task_cfg['sequence']})...", flush=True)
    dock_dir = out_root / "01_docked"
    dock_res = build_and_dock_pocket_macrocycle(
        notation_or_sequence=task_cfg["sequence"],
        receptor_path=rec_mae,
        output_dir=dock_dir,
        target_interactions_json=target_json,
        candidate_name="docked",
        optimize_pose=True,
        seed=42,
    )
    docked_mae = Path(dock_res["mae_path"])
    docked_sdf = Path(dock_res["sdf_path"])
    score_before = grade_official_mae(task_dir, docked_mae)
    print(f"[{task_cfg['target_label']}]   before-MD official score = {score_before['official_outcome_score_static_only']}/40 (recall={score_before['official_static_recall']})", flush=True)

    # Build OpenMM complex XML triple (ff14SB + OpenFF Sage 2.2.0 NAGL + TIP3P 150mM NaCl)
    print(f"[{task_cfg['target_label']}] Step 2/5: Building OpenMM {solvent_mode} complex (ff14SB + OpenFF Sage 2.2.0 NAGL)...", flush=True)
    build_dir = out_root / "02_complex_build"
    build_res = build_peptide_receptor_openmm_system(
        rec_mae,
        docked_sdf,
        output_dir=build_dir,
        ph=7.4,
        solvent_mode=solvent_mode,  # type: ignore[arg-type]
        padding_nm=1.0,
        ionic_strength_molar=0.15,
        charge_method="nagl",
        hydrogen_mass_amu=hydrogen_mass_amu,
    )
    sys_xml = Path(build_res["outputs"]["system_xml"])
    top_pdb = Path(build_res["outputs"]["topology_pdb"])
    init_state_xml = Path(build_res["outputs"]["state_xml"])
    lig_chain = build_res["ligand_chain_id"]
    rec_chains = build_res["receptor_chains"]
    lig_indices = build_res["ligand_atom_indices"]
    solute_count = int(build_res["solute_atom_count"])

    # Write solute-only PDB for fast persistence analysis matching solute-only DCD frames
    solute_pdb = build_dir / "solute_topology.pdb"
    solute_lines: list[str] = []
    atom_seen = 0
    for line in top_pdb.read_text(encoding="utf-8").splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            if atom_seen < solute_count:
                solute_lines.append(line)
            atom_seen += 1
        elif line.startswith("TER") and atom_seen <= solute_count:
            solute_lines.append(line)
    solute_lines.append("END")
    solute_pdb.write_text("\n".join(solute_lines) + "\n", encoding="utf-8")

    # Resolve receptor backbone indices for frame superposition
    rec_bb_sel = select_restraint_atom_indices(
        solute_pdb,
        mode="receptor_backbone",
        peptide_chains=[lig_chain],
        receptor_chains=rec_chains,
    )
    rec_bb_indices = list(rec_bb_sel["restrained_indices"])

    # Stage 1: Induced-fit pocket relaxation (receptor backbone restrained, sidechains + cyclic peptide free)
    print(f"[{task_cfg['target_label']}] Step 3/5: Induced-fit pocket relaxation ({build_res['total_atom_count']} atoms on {platform_name})...", flush=True)
    relax_dir = out_root / "03_induced_fit"
    relax_res = run_induced_fit_relaxation(
        sys_xml,
        top_pdb,
        state_xml=init_state_xml,
        output_dir=relax_dir,
        peptide_chains=[lig_chain],
        restraint_mode="pocket_shell",
        pocket_cutoff_angstrom=6.0,
        k_schedule_kj_mol_nm2=(1000.0, 200.0, 0.0),
        max_iterations_per_stage=500,
        platform_name=platform_name,
        allow_reference=allow_reference,
    )
    relaxed_state = Path(relax_res["outputs"]["relaxed_state_xml"])
    relaxed_pose = extract_ligand_pose_from_openmm_state(
        relaxed_state,
        docked_sdf,
        lig_indices,
        output_sdf=relax_dir / "relaxed_ligand.sdf",
        output_mae=relax_dir / "relaxed_ligand.mae",
        sequence_label=task_cfg["sequence"],
        title=f"{task_cfg['target_label']}_induced_fit",
        reference_state_xml=init_state_xml,
        align_atom_indices=rec_bb_indices,
    )
    score_after_relax = grade_official_mae(task_dir, Path(relaxed_pose["output_mae"]))
    print(f"[{task_cfg['target_label']}]   after-induced-fit official score = {score_after_relax['official_outcome_score_static_only']}/40 (recall={score_after_relax['official_static_recall']})", flush=True)

    # Stage 2: Staged NVT heating + NPT equilibration
    print(f"[{task_cfg['target_label']}] Step 4/5: Staged NVT ({nvt_steps} steps) + NPT ({npt_steps} steps) equilibration...", flush=True)
    eq_dir = out_root / "04_equilibration"
    use_hmr = bool(hydrogen_mass_amu is not None and hydrogen_mass_amu >= 1.5)
    dt_fs = 4.0 if use_hmr else 2.0
    nvt_ns = (nvt_steps * dt_fs) / 1_000_000.0
    npt_ns = (npt_steps * dt_fs) / 1_000_000.0 if solvent_mode == "explicit" else 0.0
    seg_ns = replica_ns / max(1, segment_count)
    prod_proto = plan_integrator_and_protocol(
        hmr=use_hmr,
        timestep_fs=dt_fs,
        temperature_kelvin=300.0,
        pressure_bar=1.0 if solvent_mode == "explicit" else None,
        implicit_solvent=(solvent_mode != "explicit"),
        nvt_time_ns=nvt_ns,
        npt_time_ns=npt_ns,
        production_time_ns=replica_ns,
        segment_ns=seg_ns,
    )
    # Override exact integer steps so short tests stay deterministic
    prod_proto["nvt_steps"] = int(nvt_steps)
    prod_proto["npt_steps"] = int(npt_steps) if solvent_mode == "explicit" else 0
    total_steps = max(segment_count * 10, int(round((replica_ns * 1_000_000.0) / dt_fs)))
    seg_steps = max(10, total_steps // segment_count)
    prod_proto["segment_count"] = int(segment_count)
    prod_proto["segment_steps"] = int(seg_steps)

    eq_res = run_staged_equilibration(
        sys_xml,
        top_pdb,
        state_xml=relaxed_state,
        output_dir=eq_dir,
        protocol=prod_proto,
        peptide_chains=[lig_chain],
        restraint_mode="receptor_backbone",
        restraint_k_kj_mol_nm2=500.0,
        random_seed=202600,
        platform_name=platform_name,
        allow_reference=allow_reference,
    )
    eq_state = Path(eq_res["outputs"]["equilibrated_state_xml"])

    # Stage 3: Multi-replica segmented explicit-solvent production MD
    seeds = allocate_replica_seeds(n_replicas, seed_base=202601)

    replica_reports: list[dict[str, Any]] = []
    replica_summary_rels: list[str] = []
    replica_summary_refs: list[dict[str, Any]] = []
    validator_identity = {"workflow": "track1_gpu_md", "task_id": task_id}
    from peppilot.jobs.contracts import artifact_reference
    from peppilot.validators.suite import md_stability_validator

    seen_seeds: list[int] = []
    for rep_idx, rep_seed in enumerate(seeds, start=1):
        print(f"[{task_cfg['target_label']}] Step 5/5: Production replica {rep_idx}/{n_replicas} ({replica_ns} ns, seed={rep_seed})...", flush=True)
        rep_dir = out_root / f"05_production_rep{rep_idx}"
        t_rep = time.perf_counter()
        sibling_seeds = [s for s in seeds if s != rep_seed]
        prod_res = run_segmented_production(
            sys_xml,
            top_pdb,
            eq_state,
            output_dir=rep_dir,
            protocol=prod_proto,
            replica_id=rep_idx,
            random_seed=rep_seed,
            existing_sibling_seeds=sibling_seeds,
            resume=True,
            platform_name=platform_name,
            allow_reference=allow_reference,
        )

        dcd_paths = [Path(seg["dcd"]) for seg in prod_res["segments"]]
        csv_paths = [Path(seg["csv"]) for seg in prod_res["segments"]]
        frames = _read_dcd_solute_frames(dcd_paths, solute_count)
        times_ns, temps_k, energies_kj = _parse_state_csv_observables(csv_paths)

        n_frames = len(frames)
        if n_frames == 0 or not (len(times_ns) == len(temps_k) == len(energies_kj) == n_frames):
            raise RuntimeError(
                f"Fail-closed observable mismatch on replica {rep_idx}: "
                f"frames={n_frames}, times={len(times_ns)}, temps={len(temps_k)}, energies={len(energies_kj)}"
            )

        persistence = compute_md_persistence_metrics(
            solute_pdb,
            frames,
            peptide_chains=[lig_chain],
            receptor_chains=rec_chains,
            contact_cutoff_angstrom=4.5,
            times_ns=times_ns,
            temperatures_k=temps_k,
            potential_energies_kj_mol=energies_kj,
        )

        final_md_pose = extract_ligand_pose_from_openmm_state(
            Path(prod_res["outputs"]["final_state_xml"]),
            docked_sdf,
            lig_indices,
            output_sdf=rep_dir / "md_final_ligand.sdf",
            output_mae=rep_dir / "md_final_ligand.mae",
            sequence_label=task_cfg["sequence"],
            title=f"{task_cfg['target_label']}_md_rep{rep_idx}",
            reference_state_xml=init_state_xml,
            align_atom_indices=rec_bb_indices,
        )
        score_after_md = grade_official_mae(task_dir, Path(final_md_pose["output_mae"]))
        print(
            f"[{task_cfg['target_label']}]   rep {rep_idx} done in {time.perf_counter() - t_rep:.1f}s | "
            f"lig_RMSD={persistence['mean_ligand_pose_rmsd_angstrom']:.2f}A | "
            f"contact_persist={persistence['mean_native_contact_persistence']:.3f} | "
            f"final_score={score_after_md['official_outcome_score_static_only']}/40",
            flush=True,
        )

        summary_rel = f"05_production_rep{rep_idx}/md_stability_summary.json"
        summary_path = out_root / summary_rel
        summary_path.write_text(
            json.dumps({"segments": persistence["segments"]}, indent=2) + "\n",
            encoding="utf-8",
        )
        replica_summary_rels.append(summary_rel)
        replica_summary_refs.append(
            artifact_reference(
                out_root,
                summary_rel,
                job_id=f"track1_gpu_rep{rep_idx}",
                identity=validator_identity,
            )
        )

        replica_reports.append({
            "replica_id": rep_idx,
            "random_seed": rep_seed,
            "platform": prod_res["platform"],
            "simulated_ns": round((seg_steps * segment_count * dt_fs) / 1_000_000.0, 4),
            "frame_count": n_frames,
            "wall_seconds": round(time.perf_counter() - t_rep, 2),
            "receptor_backbone_rmsd_mean_a": round(float(persistence["mean_receptor_rmsd_angstrom"]), 4),
            "receptor_backbone_rmsd_max_a": round(float(persistence["max_receptor_rmsd_angstrom"]), 4),
            "ligand_pose_rmsd_mean_a": round(float(persistence["mean_ligand_pose_rmsd_angstrom"]), 4),
            "ligand_pose_rmsd_late_a": round(float(persistence["late_ligand_pose_rmsd_angstrom"]), 4),
            "ligand_pose_rmsd_max_a": round(float(persistence["max_ligand_pose_rmsd_angstrom"]), 4),
            "native_contact_count_ref": int(persistence["native_contact_residue_count"]),
            "contact_persistence_mean_fraction": round(float(persistence["mean_native_contact_persistence"]), 4),
            "contact_persistence_late_fraction": round(float(persistence["late_native_contact_persistence"]), 4),
            "clash_frame_fraction": round(float(persistence["clash_frame_fraction"]), 4),
            "temperature_mean_k": round(sum(temps_k) / max(len(temps_k), 1), 2),
            "potential_energy_final_kj_mol": round(energies_kj[-1], 2) if energies_kj else None,
            "final_frame_official_score": score_after_md,
            "validator_eligible": bool(persistence["validator_eligible"]),
        })

    md_validator = md_stability_validator(
        {
            "min_passing_replicas": min(2, n_replicas),
            "min_duration_ns": min(1.0, max(0.001, replica_ns * 0.8)),
            "candidates": {task_id: {"replica_summaries": replica_summary_rels}},
        }
    )
    md_stability_verdict = md_validator(out_root, replica_summary_refs, validator_identity)
    print(
        f"[{task_cfg['target_label']}] md_stability/1.0 passed={md_stability_verdict['passed_candidates'] == [task_id]} | "
        f"metrics={md_stability_verdict.get('metrics', {}).get(task_id)}",
        flush=True,
    )

    e0_relax = relax_res.get("initial_unrestrained_potential_energy_kj_mol")
    e1_relax = relax_res.get("final_unrestrained_potential_energy_kj_mol")
    delta_relax = round(float(e1_relax) - float(e0_relax), 3) if (e0_relax is not None and e1_relax is not None) else None
    return {
        "task_id": task_id,
        "target_label": task_cfg["target_label"],
        "sequence": task_cfg["sequence"],
        "published_arm4_static_baseline": task_cfg["baseline_static_score_max40"],
        "complex_build": {
            "solvent_mode": build_res["solvent_mode"],
            "receptor_atom_count": build_res["receptor_atom_count"],
            "ligand_atom_count": build_res["ligand_atom_count"],
            "total_atom_count": build_res["total_atom_count"],
            "box_nm": build_res["box_nm"],
            "ligand_charge_method": build_res["ligand_charge_provenance"]["method_used"],
            "ligand_formal_charge_e": build_res["ligand_charge_provenance"]["expected_formal_charge_e"],
            "ligand_partial_charge_sum_e": round(build_res["ligand_charge_provenance"]["partial_charge_sum_e"], 8),
        },
        "before_md_docked_official_score": score_before,
        "induced_fit_relaxation": {
            "platform": relax_res["platform"],
            "initial_energy_kj_mol": round(float(e0_relax), 3) if e0_relax is not None else None,
            "final_energy_kj_mol": round(float(e1_relax), 3) if e1_relax is not None else None,
            "delta_energy_kj_mol": delta_relax,
            "receptor_align_rmsd_a": relaxed_pose["receptor_alignment_rmsd_angstrom"],
            "official_score_after_induced_fit": score_after_relax,
        },
        "equilibration": {
            "platform": eq_res["platform"],
            "nvt_steps": eq_res["nvt_steps_executed"],
            "npt_steps": eq_res["npt_steps_executed"],
            "effective_timestep_fs": eq_res["effective_timestep_fs"],
            "warnings": eq_res.get("warnings", []),
        },
        "production_replicas": replica_reports,
        "md_stability_verdict": md_stability_verdict,
        "total_wall_seconds": round(time.perf_counter() - t0, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Track #1 OpenMM Induced-Fit + GPU MD on AnewDesignBench.")
    parser.add_argument("--data-dir", type=Path, default=Path("/tmp/anewdesignbench"))
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/peppilot_track1_md"))
    parser.add_argument(
        "--report",
        type=Path,
        default=Path(__file__).resolve().parent / "gpu_verification_report.json",
    )
    parser.add_argument("--tasks", nargs="+", default=["O60885", "P01584"])
    parser.add_argument("--platform", default="CUDA")
    parser.add_argument("--solvent-mode", default="explicit", choices=["explicit", "vacuum"])
    parser.add_argument("--n-replicas", type=int, default=3)
    parser.add_argument("--replica-ns", type=float, default=2.0)
    parser.add_argument("--nvt-steps", type=int, default=12500)
    parser.add_argument("--npt-steps", type=int, default=25000)
    parser.add_argument("--segment-count", type=int, default=2)
    parser.add_argument("--hmr-amu", type=float, default=None)
    parser.add_argument("--allow-reference", action="store_true")
    args = parser.parse_args()

    selected = [t for t in ANEWDESIGNBENCH_TASKS if t["target_label"] in args.tasks or t["task_id"] in args.tasks]
    if not selected:
        raise SystemExit(f"No matching tasks in {args.tasks}")

    import openmm

    task_reports = [
        run_task_pipeline(
            t,
            data_dir=args.data_dir,
            work_dir=args.work_dir,
            platform_name=args.platform,
            solvent_mode=args.solvent_mode,
            n_replicas=args.n_replicas,
            replica_ns=args.replica_ns,
            nvt_steps=args.nvt_steps,
            npt_steps=args.npt_steps,
            segment_count=args.segment_count,
            allow_reference=args.allow_reference,
            hydrogen_mass_amu=args.hmr_amu,
        )
        for t in selected
    ]

    report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "openmm_version": getattr(openmm, "__version__", "unknown"),
            "requested_openmm_platform": args.platform,
            "available_openmm_platforms": [
                openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())
            ],
        },
        "protocol": {
            "solvent_mode": args.solvent_mode,
            "n_replicas": args.n_replicas,
            "replica_ns": args.replica_ns,
            "segment_count": args.segment_count,
            "nvt_steps": args.nvt_steps,
            "npt_steps": args.npt_steps,
            "hmr_amu": args.hmr_amu,
        },
        "tasks": task_reports,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "report": str(args.report),
        "tasks": [
            {
                "target": r["target_label"],
                "before_score": r["before_md_docked_official_score"]["official_outcome_score_static_only"],
                "after_relax_score": r["induced_fit_relaxation"]["official_score_after_induced_fit"]["official_outcome_score_static_only"],
                "replicas_md_rmsd_a": [rep["ligand_pose_rmsd_mean_a"] for rep in r["production_replicas"]],
                "replicas_contact_persist": [rep["contact_persistence_mean_fraction"] for rep in r["production_replicas"]],
            }
            for r in task_reports
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
