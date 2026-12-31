"""Adapted from matsunagalab/mdclaw (MIT License, Copyright (c) 2026 Yasuhiro Matsunaga, Matsunaga Lab, Saitama University) for PepPilot Track #1 generic cyclic/crosslinked peptide complex MD.

Provides:
1. A pure-NumPy/stdlib Kabsch RMSD and MD binding-pose / native-contact
   persistence scoring kernel compatible with ``peppilot.validators.suite.md_stability_validator``.
2. Deterministic replica seed allocation with sibling seed-collision refusal.
3. Builder-agnostic OpenMM XML-triple (``system.xml`` + ``topology.pdb`` +
   ``state.xml``) execution helpers for pocket-shell induced-fit relaxation,
   NaN-resilient staged NVT/NPT equilibration, and hash-bound segmented
   multi-replica production MD.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import tempfile
from typing import Any

from .errors import ToolError
from .openmm_restraints import (
    RESTRAINT_MODES,
    build_openmm_centroid_distance_force,
    build_openmm_positional_restraint_force,
    distance_restraint_signature,
    normalize_distance_restraints,
    parse_pdb_atoms,
    plan_integrator_and_protocol,
    select_restraint_atom_indices,
)

logger = logging.getLogger(__name__)

_BACKBONE_ATOM_NAMES: frozenset[str] = frozenset({"N", "CA", "C", "O"})
_NAN_MARKERS: tuple[str, ...] = ("nan", "non-finite", "not finite")
_OPENMM_MAX_SEED = 2_147_483_647
_PLATFORM_FALLBACK_ORDER: tuple[str, ...] = ("CUDA", "OpenCL", "CPU", "Reference")
_MINIMIZED_MAX_FORCE_WARN_KJ_MOL_NM = 1.0e5


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_bytes_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_json_atomic(path: Path, payload: Any) -> None:
    _write_text_atomic(
        path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    )


def _local_is_nan_failure(exc: BaseException) -> bool:
    text = str(exc).lower()
    return any(marker in text for marker in _NAN_MARKERS)


def _local_run_with_halved_timestep(
    stage: str,
    timestep_fs: float,
    run: Callable[[float], Any],
    *,
    floor_fs: float = 1.0,
    log: logging.Logger | None = None,
) -> dict[str, Any]:
    if isinstance(timestep_fs, bool) or isinstance(floor_fs, bool):
        raise ValueError("timestep_fs and floor_fs must be finite positive numbers")
    ts_requested = float(timestep_fs)
    floor = float(floor_fs)
    if not math.isfinite(ts_requested) or ts_requested <= 0.0:
        raise ValueError(f"timestep_fs must be finite and > 0, got {timestep_fs!r}")
    if not math.isfinite(floor) or floor <= 0.0:
        raise ValueError(f"floor_fs must be finite and > 0, got {floor_fs!r}")

    active_log = log or logger
    attempts: list[dict[str, Any]] = []
    timestep = ts_requested
    while True:
        try:
            run(timestep)
        except Exception as exc:  # noqa: BLE001 - only NaN failures are retried
            nan = _local_is_nan_failure(exc)
            attempts.append({
                "timestep_fs": timestep,
                "outcome": "nan" if nan else "error",
                "error": str(exc)[:300],
            })
            next_timestep = timestep / 2.0
            if not nan or next_timestep < floor - 1e-9:
                raise
            active_log.warning(
                "%s hit a NaN at %.2f fs; retrying from the stage's starting state at %.2f fs",
                stage,
                timestep,
                next_timestep,
            )
            timestep = next_timestep
            continue
        attempts.append({"timestep_fs": timestep, "outcome": "ok"})
        return {
            "stage": stage,
            "timestep_fs": timestep,
            "requested_timestep_fs": ts_requested,
            "retried": len(attempts) > 1,
            "attempts": attempts,
        }


def _get_nan_retry_runner() -> Callable[..., dict[str, Any]]:
    try:
        from .openmm_runtime_guards import run_with_halved_timestep

        return run_with_halved_timestep
    except ImportError:
        return _local_run_with_halved_timestep


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _validate_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return value


def _validate_finite_float(
    value: Any, name: str, *, allow_zero: bool = False
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if allow_zero:
        if numeric < 0.0:
            raise ValueError(f"{name} must be >= 0, got {value!r}")
    elif numeric <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return numeric


def _offset_openmm_seed(seed: int, offset: int) -> int:
    return ((int(seed) + int(offset) - 1) % _OPENMM_MAX_SEED) + 1


def _derive_segment_seed(
    seed: int,
    *,
    replica_id: int,
    completed_segments: int,
    stream: str,
    forbidden_seeds: Iterable[int] = (),
) -> int:
    """Derive a deterministic, collision-checked OpenMM seed for fresh or resumed runs.

    Fresh integrator runs (``stream == "integrator"`` and ``completed_segments == 0``)
    preserve ``seed`` verbatim. Resumed segments or auxiliary streams (barostat,
    velocity init) use SHA-256 mixing over ``(stream, seed, replica_id, completed_segments)``
    so resumed replicas never collide with adjacent ``allocate_replica_seeds()`` siblings.
    """
    forbidden = {int(s) for s in forbidden_seeds if not isinstance(s, bool)}
    if stream == "integrator" and completed_segments == 0:
        return int(seed)
    nonce = 0
    while True:
        payload = f"peppilot:md:{stream}:{seed}:{replica_id}:{completed_segments}:{nonce}".encode("utf-8")
        digest_int = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
        candidate = (digest_int % _OPENMM_MAX_SEED) + 1
        if candidate not in forbidden and candidate != int(seed):
            return candidate
        nonce += 1


# ---------------------------------------------------------------------------
# 1. Pure-NumPy / stdlib MD Persistence & Pose Analysis Kernel
# ---------------------------------------------------------------------------
def kabsch_align_and_rmsd(
    mobile_coords: Any,
    reference_coords: Any,
    *,
    eval_mobile: Any = None,
    eval_reference: Any = None,
) -> float:
    """Compute exact Kabsch SVD-aligned RMSD in Angstroms.

    Fits the optimal proper rotation (``det(R) = +1``, no improper reflections)
    and translation mapping ``mobile_coords -> reference_coords``. When
    ``eval_mobile`` and ``eval_reference`` are provided, applies the fitted
    rigid-body transform to ``eval_mobile`` and returns the RMSD against
    ``eval_reference`` (for example: align receptor backbone, evaluate peptide
    heavy-atom binding-pose RMSD).
    """
    import numpy as np

    mobile = np.asarray(mobile_coords, dtype=np.float64)
    reference = np.asarray(reference_coords, dtype=np.float64)
    if mobile.ndim != 2 or mobile.shape[1] != 3 or mobile.shape[0] == 0:
        raise ValueError(
            f"invalid_mobile_coords_shape: expected (N, 3) with N >= 1, got {mobile.shape}"
        )
    if reference.shape != mobile.shape:
        raise ValueError(
            f"coordinate_shape_mismatch: mobile {mobile.shape} != reference {reference.shape}"
        )
    if not (np.all(np.isfinite(mobile)) and np.all(np.isfinite(reference))):
        raise ValueError("non_finite_coordinates: mobile and reference must be finite")

    if (eval_mobile is None) != (eval_reference is None):
        raise ValueError(
            "eval_mobile and eval_reference must both be provided or both be None"
        )

    eval_mob_arr = None
    eval_ref_arr = None
    if eval_mobile is not None:
        eval_mob_arr = np.asarray(eval_mobile, dtype=np.float64)
        eval_ref_arr = np.asarray(eval_reference, dtype=np.float64)
        if eval_mob_arr.ndim != 2 or eval_mob_arr.shape[1] != 3 or eval_mob_arr.shape[0] == 0:
            raise ValueError(
                f"invalid_eval_mobile_shape: expected (M, 3) with M >= 1, got {eval_mob_arr.shape}"
            )
        if eval_ref_arr.shape != eval_mob_arr.shape:
            raise ValueError(
                f"eval_coordinate_shape_mismatch: {eval_mob_arr.shape} != {eval_ref_arr.shape}"
            )
        if not (np.all(np.isfinite(eval_mob_arr)) and np.all(np.isfinite(eval_ref_arr))):
            raise ValueError("non_finite_eval_coordinates: eval coordinates must be finite")

    mobile_center = mobile.mean(axis=0)
    ref_center = reference.mean(axis=0)
    mobile_centered = mobile - mobile_center
    ref_centered = reference - ref_center

    covariance = mobile_centered.T @ ref_centered
    left, _singular, right_t = np.linalg.svd(covariance)
    rotation = left @ right_t
    if np.linalg.det(rotation) < 0.0:
        left[:, -1] *= -1.0
        rotation = left @ right_t

    if eval_mob_arr is None:
        aligned = mobile_centered @ rotation + ref_center
        delta = aligned - reference
    else:
        aligned_eval = (eval_mob_arr - mobile_center) @ rotation + ref_center
        delta = aligned_eval - eval_ref_arr

    return float(np.sqrt(np.mean(np.sum(delta * delta, axis=1))))


def _validate_series(
    values: Sequence[float] | None,
    *,
    expected_len: int,
    name: str,
    default_factory: Callable[[], list[float]],
) -> list[float]:
    if values is None:
        return default_factory()
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"{name} must be a sequence of finite floats")
    if len(values) != expected_len:
        raise ValueError(
            f"{name}_length_mismatch: expected {expected_len}, got {len(values)}"
        )
    out: list[float] = []
    for idx, raw in enumerate(values):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"{name}[{idx}] must be a finite number, got {raw!r}")
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError(f"{name}[{idx}] must be finite, got {raw!r}")
        out.append(val)
    return out


def compute_md_persistence_metrics(
    topology_pdb: str | Path,
    trajectory_frames_angstrom: Sequence[Sequence[tuple[float, float, float]]],
    *,
    peptide_chains: Iterable[str],
    receptor_chains: Iterable[str] | None = None,
    reference_positions_angstrom: Sequence[tuple[float, float, float]] | None = None,
    times_ns: Sequence[float] | None = None,
    temperatures_k: Sequence[float] | None = None,
    potential_energies_kj_mol: Sequence[float] | None = None,
    contact_cutoff_angstrom: float = 4.5,
    clash_cutoff_angstrom: float = 2.0,
) -> dict[str, Any]:
    """Compute CPU-only receptor-aligned peptide pose & native-contact persistence.

    Frame 0 defines the initial docked/co-folded reference structure and native
    receptor-peptide residue contact set. Emits ``replica_summary_segments``
    (and ``segments`` alias) in the exact schema expected by
    ``peppilot.validators.suite.md_stability_validator``.
    """
    import numpy as np

    contact_cutoff = _validate_finite_float(
        contact_cutoff_angstrom, "contact_cutoff_angstrom", allow_zero=False
    )
    clash_cutoff = _validate_finite_float(
        clash_cutoff_angstrom, "clash_cutoff_angstrom", allow_zero=False
    )

    atoms = parse_pdb_atoms(topology_pdb)
    if not atoms:
        raise ValueError("empty_topology_pdb: topology_pdb contains no ATOM/HETATM records")

    try:
        frames = np.asarray(trajectory_frames_angstrom, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            "invalid_trajectory_shape: trajectory_frames_angstrom must be a uniform "
            f"(n_frames, n_atoms, 3) numeric array: {exc}"
        ) from exc

    if frames.ndim != 3 or frames.shape[0] == 0 or frames.shape[2] != 3:
        raise ValueError(
            "invalid_trajectory_shape: expected (n_frames, n_atoms, 3) with "
            f"n_frames >= 1, got {frames.shape}"
        )
    n_frames, n_atoms, _ = frames.shape
    if n_atoms != len(atoms):
        raise ValueError(
            f"trajectory_atom_count_mismatch: trajectory has {n_atoms} atoms "
            f"but topology_pdb has {len(atoms)} atoms"
        )
    if not np.all(np.isfinite(frames)):
        raise ValueError(
            "non_finite_trajectory_coordinates: trajectory contains NaN or Inf"
        )

    peptide_chain_set = {str(chain).strip() for chain in peptide_chains}
    if not peptide_chain_set:
        raise ValueError(
            "peptide_chains_required: peptide_chains must specify at least one chain ID"
        )
    receptor_chain_set = (
        {str(chain).strip() for chain in receptor_chains}
        if receptor_chains is not None
        else None
    )
    if receptor_chain_set is not None:
        overlap = sorted(receptor_chain_set & peptide_chain_set)
        if overlap:
            raise ValueError(
                f"chain_overlap: receptor_chains and peptide_chains overlap on {overlap}"
            )

    solute_atoms = [
        atom for atom in atoms if not atom["is_water"] and not atom["is_ion"]
    ]
    peptide_heavy = [
        atom
        for atom in solute_atoms
        if atom["chain"] in peptide_chain_set and not atom["is_hydrogen"]
    ]
    if receptor_chain_set is not None:
        receptor_atoms = [
            atom for atom in solute_atoms if atom["chain"] in receptor_chain_set
        ]
    else:
        receptor_atoms = [
            atom for atom in solute_atoms if atom["chain"] not in peptide_chain_set
        ]
    receptor_backbone = [
        atom
        for atom in receptor_atoms
        if not atom["is_hydrogen"] and atom["atom_name"] in _BACKBONE_ATOM_NAMES
    ]
    receptor_heavy = [
        atom for atom in receptor_atoms if not atom["is_hydrogen"]
    ]

    if len(receptor_backbone) < 3:
        raise ValueError(
            f"insufficient_receptor_backbone_atoms: need >= 3 receptor backbone atoms, "
            f"found {len(receptor_backbone)}"
        )
    if not peptide_heavy:
        raise ValueError(
            f"empty_peptide_heavy_atoms: no peptide heavy atoms matched chains {sorted(peptide_chain_set)}"
        )
    if not receptor_heavy:
        raise ValueError("empty_receptor_heavy_atoms: no receptor heavy atoms found")

    has_measured_observables = (
        times_ns is not None
        and temperatures_k is not None
        and potential_energies_kj_mol is not None
    )
    resolved_times = (
        _validate_series(times_ns, expected_len=n_frames, name="times_ns", default_factory=list)
        if times_ns is not None
        else None
    )
    resolved_temps = (
        _validate_series(temperatures_k, expected_len=n_frames, name="temperatures_k", default_factory=list)
        if temperatures_k is not None
        else None
    )
    resolved_energies = (
        _validate_series(
            potential_energies_kj_mol,
            expected_len=n_frames,
            name="potential_energies_kj_mol",
            default_factory=list,
        )
        if potential_energies_kj_mol is not None
        else None
    )

    rec_bb_idx = np.asarray([atom["index"] for atom in receptor_backbone], dtype=np.int64)
    rec_heavy_idx = np.asarray([atom["index"] for atom in receptor_heavy], dtype=np.int64)
    pep_heavy_idx = np.asarray([atom["index"] for atom in peptide_heavy], dtype=np.int64)
    rec_heavy_reskeys = [
        (atom["chain"], int(atom["resseq"]), atom["icode"], atom["resname"])
        for atom in receptor_heavy
    ]

    if reference_positions_angstrom is not None:
        ref_frame = np.asarray(reference_positions_angstrom, dtype=np.float64)
        if ref_frame.shape != (n_atoms, 3) or not np.all(np.isfinite(ref_frame)):
            raise ValueError(
                f"invalid_reference_positions: expected finite ({n_atoms}, 3) array, got shape {ref_frame.shape}"
            )
    else:
        ref_frame = frames[0]

    ref_rec_bb = ref_frame[rec_bb_idx]
    ref_pep_heavy = ref_frame[pep_heavy_idx]
    contact_cutoff_sq = contact_cutoff * contact_cutoff

    diff0 = ref_frame[rec_heavy_idx][:, None, :] - ref_pep_heavy[None, :, :]
    dist_sq0 = np.sum(diff0 * diff0, axis=2)
    native_contact_mask = np.any(dist_sq0 <= contact_cutoff_sq, axis=1)
    native_contact_residues = {
        rec_heavy_reskeys[i] for i in np.flatnonzero(native_contact_mask)
    }

    per_frame: list[dict[str, Any]] = []
    replica_summary_segments: list[dict[str, float]] = []
    rec_rmsds: list[float] = []
    lig_rmsds: list[float] = []
    recalls: list[float] = []
    min_dists: list[float] = []
    clash_frames = 0

    for frame_idx in range(n_frames):
        mob_rec_bb = frames[frame_idx, rec_bb_idx]
        mob_rec_heavy = frames[frame_idx, rec_heavy_idx]
        mob_pep_heavy = frames[frame_idx, pep_heavy_idx]

        rec_rmsd = kabsch_align_and_rmsd(mob_rec_bb, ref_rec_bb)
        lig_rmsd = kabsch_align_and_rmsd(
            mob_rec_bb,
            ref_rec_bb,
            eval_mobile=mob_pep_heavy,
            eval_reference=ref_pep_heavy,
        )

        diff_t = mob_rec_heavy[:, None, :] - mob_pep_heavy[None, :, :]
        dist_sq_t = np.sum(diff_t * diff_t, axis=2)
        min_dist_t = float(np.sqrt(np.min(dist_sq_t)))
        heavy_contacts_t = int(np.count_nonzero(dist_sq_t <= contact_cutoff_sq))
        has_clash_t = bool(min_dist_t < clash_cutoff)
        if has_clash_t:
            clash_frames += 1

        frame_contact_mask = np.any(dist_sq_t <= contact_cutoff_sq, axis=1)
        frame_contact_residues = {
            rec_heavy_reskeys[i] for i in np.flatnonzero(frame_contact_mask)
        }
        if native_contact_residues:
            recall_t = len(frame_contact_residues & native_contact_residues) / len(
                native_contact_residues
            )
        else:
            recall_t = 0.0

        rec_rmsds.append(rec_rmsd)
        lig_rmsds.append(lig_rmsd)
        recalls.append(recall_t)
        min_dists.append(min_dist_t)

        per_frame.append({
            "frame_index": frame_idx,
            "time_ns": resolved_times[frame_idx] if resolved_times is not None else None,
            "temperature_k": resolved_temps[frame_idx] if resolved_temps is not None else None,
            "potential_energy_kj_mol": resolved_energies[frame_idx] if resolved_energies is not None else None,
            "receptor_rmsd_angstrom": rec_rmsd,
            "ligand_pose_rmsd_angstrom": lig_rmsd,
            "native_contact_recall": recall_t,
            "heavy_atom_contacts": heavy_contacts_t,
            "min_interchain_dist_angstrom": min_dist_t,
            "has_severe_clash": has_clash_t,
        })
        if has_measured_observables:
            assert resolved_times is not None and resolved_temps is not None and resolved_energies is not None
            replica_summary_segments.append({
                "time_ns": resolved_times[frame_idx],
                "temperature_k": resolved_temps[frame_idx],
                "potential_energy_kj_mol": resolved_energies[frame_idx],
                "receptor_rmsd_angstrom": rec_rmsd,
                "ligand_pose_rmsd_angstrom": lig_rmsd,
                "native_contact_persistence": recall_t,
            })

    half_start = n_frames // 2
    result: dict[str, Any] = {
        "ok": True,
        "scope": "md_pose_and_contact_persistence_only_not_experimental_affinity",
        "validator_eligible": has_measured_observables,
        "frame_count": n_frames,
        "atom_count": len(atoms),
        "receptor_backbone_atom_count": len(receptor_backbone),
        "receptor_heavy_atom_count": len(receptor_heavy),
        "peptide_heavy_atom_count": len(peptide_heavy),
        "native_contact_residue_count": len(native_contact_residues),
        "native_contact_residues": [
            {
                "chain": chain,
                "resseq": resseq,
                "icode": icode,
                "resname": resname,
            }
            for chain, resseq, icode, resname in sorted(native_contact_residues)
        ],
        "contact_cutoff_angstrom": contact_cutoff,
        "clash_cutoff_angstrom": clash_cutoff,
        "mean_native_contact_persistence": float(np.mean(recalls)),
        "late_native_contact_persistence": float(np.mean(recalls[half_start:])),
        "mean_receptor_rmsd_angstrom": float(np.mean(rec_rmsds)),
        "max_receptor_rmsd_angstrom": float(np.max(rec_rmsds)),
        "mean_ligand_pose_rmsd_angstrom": float(np.mean(lig_rmsds)),
        "max_ligand_pose_rmsd_angstrom": float(np.max(lig_rmsds)),
        "late_ligand_pose_rmsd_angstrom": float(np.mean(lig_rmsds[half_start:])),
        "min_interchain_dist_overall_angstrom": float(np.min(min_dists)),
        "clash_frame_fraction": float(clash_frames / n_frames),
        "frames": per_frame,
    }
    if has_measured_observables:
        result["segments"] = replica_summary_segments
        result["replica_summary_segments"] = replica_summary_segments
    return result


# ---------------------------------------------------------------------------
# 2. Replica Seed Collision Guard
# ---------------------------------------------------------------------------
def allocate_replica_seeds(
    n_replicas: int,
    *,
    seed_base: int = 202601,
    existing_seeds: Iterable[int] = (),
    allow_seed_reuse: bool = False,
) -> list[int]:
    """Allocate deterministic, unique replica seeds and refuse sibling collisions.

    Raises ``ValueError("production_sibling_seed_collision: ...")`` if any
    allocated seed matches ``existing_seeds`` unless ``allow_seed_reuse=True``.
    """
    count = _validate_positive_int(n_replicas, "n_replicas")
    base = _validate_positive_int(seed_base, "seed_base")
    if not isinstance(allow_seed_reuse, bool):
        raise ValueError(
            f"allow_seed_reuse must be a bool, got {allow_seed_reuse!r}"
        )

    existing: set[int] = set()
    for raw in existing_seeds:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ValueError(
                f"existing_seeds must contain integers (not bool), got {raw!r}"
            )
        existing.add(raw)

    if base + count - 1 > _OPENMM_MAX_SEED:
        raise ValueError(
            f"seed_range_overflow: seed_base={base} with n_replicas={count} "
            f"exceeds OpenMM 32-bit seed ceiling {_OPENMM_MAX_SEED}"
        )

    seeds = [base + offset for offset in range(count)]
    colliding = [seed for seed in seeds if seed in existing]
    if colliding and not allow_seed_reuse:
        raise ValueError(
            f"production_sibling_seed_collision: replica seed(s) {colliding} "
            f"already exist in completed sibling seeds {sorted(existing)}; "
            "choose a disjoint seed_base or set allow_seed_reuse=True for an "
            "explicit bit-exact replay."
        )
    return seeds


# ---------------------------------------------------------------------------
# 3. Builder-Agnostic OpenMM XML-Triple Execution Functions
# ---------------------------------------------------------------------------
def _require_openmm(
    platform_name: str,
    *,
    allow_reference: bool = False,
) -> tuple[dict[str, Any], Any, str]:
    """Lazily import OpenMM and resolve a permitted execution platform."""
    try:
        import openmm
        from openmm import (
            LangevinMiddleIntegrator,
            LocalEnergyMinimizer,
            MonteCarloBarostat,
            MonteCarloMembraneBarostat,
            Platform,
            VerletIntegrator,
            XmlSerializer,
            unit,
        )
        from openmm.app import (
            DCDReporter,
            PDBFile,
            Simulation,
            StateDataReporter,
        )
    except ImportError as exc:
        raise ToolError(
            "openmm_unavailable: OpenMM is not installed in this environment; "
            "install OpenMM (e.g. conda-forge openmm) before running complex MD.",
            error_type="unavailable",
            retriable=False,
            backend="OpenMM",
        ) from exc

    selected_name: str | None = None
    try:
        from .openmm_runtime_guards import inspect_openmm_platforms

        probe = inspect_openmm_platforms(
            preferred=platform_name,
            allow_reference=allow_reference,
        )
        if not probe.get("ok"):
            code = str(probe.get("code") or "openmm_platform_unavailable")
            err_type = (
                "invalid_input"
                if code == "openmm_reference_platform_disallowed"
                else "unavailable"
            )
            raise ToolError(
                f"{code}: {probe.get('next_action') or 'No eligible OpenMM platform available.'}",
                error_type=err_type,
                retriable=False,
                backend="OpenMM",
            )
        selected_name = str(probe["selected_platform"])
    except ImportError:
        available = [
            Platform.getPlatform(i).getName()
            for i in range(Platform.getNumPlatforms())
        ]
        if not available:
            raise ToolError(
                "openmm_platform_unavailable: OpenMM reported zero available platforms.",
                error_type="unavailable",
                retriable=False,
                backend="OpenMM",
            )
        by_lower = {name.lower(): name for name in available}
        pref_key = (platform_name or "").strip().lower()
        selected_name = by_lower.get(pref_key)
        if selected_name is None:
            for candidate in _PLATFORM_FALLBACK_ORDER:
                if candidate.lower() in by_lower:
                    selected_name = by_lower[candidate.lower()]
                    break
        if selected_name is None:
            selected_name = available[0]
        if selected_name.lower() == "reference" and not allow_reference:
            raise ToolError(
                "openmm_reference_platform_disallowed: OpenMM Reference platform "
                "is disallowed unless allow_reference=True.",
                error_type="invalid_input",
                retriable=False,
                backend="OpenMM",
            )

    try:
        platform_obj = Platform.getPlatformByName(selected_name)
    except Exception as exc:
        raise ToolError(
            f"openmm_platform_unavailable: requested platform {selected_name!r} could not be acquired: {exc}",
            error_type="unavailable",
            retriable=False,
            backend="OpenMM",
        ) from exc

    modules = {
        "openmm": openmm,
        "LangevinMiddleIntegrator": LangevinMiddleIntegrator,
        "LocalEnergyMinimizer": LocalEnergyMinimizer,
        "MonteCarloBarostat": MonteCarloBarostat,
        "MonteCarloMembraneBarostat": MonteCarloMembraneBarostat,
        "Platform": Platform,
        "VerletIntegrator": VerletIntegrator,
        "XmlSerializer": XmlSerializer,
        "unit": unit,
        "DCDReporter": DCDReporter,
        "PDBFile": PDBFile,
        "Simulation": Simulation,
        "StateDataReporter": StateDataReporter,
    }
    return modules, platform_obj, platform_obj.getName()


def _require_input_file(path: str | Path, label: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise ToolError(
            f"xml_triple_file_missing: {label} not found at {resolved}",
            error_type="not_found",
            retriable=False,
            backend="OpenMM",
        )
    return resolved


def _load_xml_triple(
    modules: dict[str, Any],
    *,
    system_xml_path: Path,
    topology_pdb_path: Path,
    state_xml_path: Path | None,
) -> dict[str, Any]:
    pdb = modules["PDBFile"](str(topology_pdb_path))
    system_text = system_xml_path.read_text(encoding="utf-8")
    system = modules["XmlSerializer"].deserialize(system_text)

    n_particles = system.getNumParticles()
    n_atoms = pdb.topology.getNumAtoms()
    if n_particles != n_atoms:
        raise ToolError(
            f"xml_triple_atom_count_mismatch: system.xml has {n_particles} particles "
            f"but topology.pdb has {n_atoms} atoms.",
            error_type="invalid_input",
            retriable=False,
            backend="OpenMM",
        )

    positions = pdb.positions
    velocities = None
    box_vectors = pdb.topology.getPeriodicBoxVectors()

    if state_xml_path is not None:
        state = modules["XmlSerializer"].deserialize(
            state_xml_path.read_text(encoding="utf-8")
        )
        state_positions = state.getPositions()
        if len(state_positions) != n_particles:
            raise ToolError(
                f"xml_triple_atom_count_mismatch: state.xml has {len(state_positions)} "
                f"positions but system.xml has {n_particles} particles.",
                error_type="invalid_input",
                retriable=False,
                backend="OpenMM",
            )
        positions = state_positions
        try:
            state_velocities = state.getVelocities()
        except Exception:  # noqa: BLE001 - minimized states often omit velocities
            state_velocities = None
        if state_velocities is not None and len(state_velocities) == n_particles:
            velocities = state_velocities
        state_box = state.getPeriodicBoxVectors()
        if state_box is not None:
            box_vectors = state_box

    return {
        "topology": pdb.topology,
        "system_text": system_text,
        "system": system,
        "positions": positions,
        "velocities": velocities,
        "box_vectors": box_vectors,
        "is_periodic": bool(system.usesPeriodicBoundaryConditions()),
    }


def _positions_to_angstrom(
    positions: Any, modules: dict[str, Any]
) -> list[tuple[float, float, float]]:
    unit = modules["unit"]
    if hasattr(positions, "value_in_unit"):
        if hasattr(unit, "angstrom"):
            raw = positions.value_in_unit(unit.angstrom)
            return [(float(p[0]), float(p[1]), float(p[2])) for p in raw]
        raw_nm = positions.value_in_unit(unit.nanometer)
        return [
            (float(p[0]) * 10.0, float(p[1]) * 10.0, float(p[2]) * 10.0)
            for p in raw_nm
        ]
    return [
        (float(p[0]) * 10.0, float(p[1]) * 10.0, float(p[2]) * 10.0)
        for p in positions
    ]


def _energy_and_max_force(
    simulation: Any,
    modules: dict[str, Any],
) -> tuple[float, float]:
    unit = modules["unit"]
    state = simulation.context.getState(getEnergy=True, getForces=True)
    potential = float(
        state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
    )
    forces = state.getForces().value_in_unit(
        unit.kilojoules_per_mole / unit.nanometer
    )
    max_force = 0.0
    for fx, fy, fz in forces:
        fx_f, fy_f, fz_f = float(fx), float(fy), float(fz)
        if not (math.isfinite(fx_f) and math.isfinite(fy_f) and math.isfinite(fz_f)):
            return potential, float("nan")
        mag = math.sqrt(fx_f * fx_f + fy_f * fy_f + fz_f * fz_f)
        if mag > max_force:
            max_force = mag
    return potential, max_force


def _close_reporters(simulation: Any) -> None:
    for reporter in list(simulation.reporters):
        stream = getattr(reporter, "_out", None)
        if stream is not None:
            if hasattr(stream, "flush"):
                stream.flush()
            if hasattr(stream, "close"):
                stream.close()
    simulation.reporters.clear()


def _sync_topology_box(
    topology: Any,
    state: Any,
    *,
    is_periodic: bool,
) -> None:
    if not is_periodic or not hasattr(topology, "setPeriodicBoxVectors"):
        return
    try:
        box_vectors = state.getPeriodicBoxVectors()
    except Exception:  # noqa: BLE001
        box_vectors = None
    if box_vectors is not None:
        topology.setPeriodicBoxVectors(box_vectors)


def _write_pdb_atomic(
    modules: dict[str, Any],
    topology: Any,
    positions: Any,
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            modules["PDBFile"].writeFile(topology, positions, handle, keepIds=True)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _configure_barostat(
    system: Any,
    modules: dict[str, Any],
    *,
    enable: bool,
    is_periodic: bool,
    pressure_bar: float | None = None,
    temperature_kelvin: float | None = None,
    barostat_seed: int | None = None,
) -> bool:
    """Ensure ``system`` matches the requested NVT/NPT barostat policy.

    - When ``not enable`` or ``not is_periodic`` (minimization, NVT stages,
      non-periodic systems): strips any pre-existing barostat forces so NVT
      never silently integrates NPT.
    - When ``enable and is_periodic`` (NPT stages): preserves a lone existing
      ``MonteCarloMembraneBarostat`` by synchronizing pressure, temperature,
      and RNG seed when supported, or replaces stale barostat forces with a
      freshly seeded ``MonteCarloBarostat`` matching the active protocol.
    """
    barostat_types = (
        modules["MonteCarloBarostat"],
        modules["MonteCarloMembraneBarostat"],
    )
    existing_indices = [
        idx
        for idx in range(system.getNumForces())
        if isinstance(system.getForce(idx), barostat_types)
    ]

    if not enable or not is_periodic:
        for idx in reversed(existing_indices):
            system.removeForce(idx)
        return False

    unit = modules["unit"]
    assert pressure_bar is not None and temperature_kelvin is not None

    if len(existing_indices) == 1:
        existing_force = system.getForce(existing_indices[0])
        is_membrane_barostat = isinstance(
            existing_force, modules["MonteCarloMembraneBarostat"]
        ) and (
            type(existing_force) is not modules["MonteCarloBarostat"]
        )
        if (
            is_membrane_barostat
            and hasattr(existing_force, "setDefaultPressure")
            and hasattr(existing_force, "setDefaultTemperature")
            and hasattr(existing_force, "setRandomNumberSeed")
        ):
            existing_force.setDefaultPressure(pressure_bar * unit.bar)
            existing_force.setDefaultTemperature(temperature_kelvin * unit.kelvin)
            if barostat_seed is not None:
                existing_force.setRandomNumberSeed(int(barostat_seed))
            return True

    for idx in reversed(existing_indices):
        system.removeForce(idx)

    barostat = modules["MonteCarloBarostat"](
        pressure_bar * unit.bar, temperature_kelvin * unit.kelvin
    )
    if barostat_seed is not None:
        barostat.setRandomNumberSeed(int(barostat_seed))
    system.addForce(barostat)
    return True


def run_induced_fit_relaxation(
    system_xml: str | Path,
    topology_pdb: str | Path,
    *,
    state_xml: str | Path | None = None,
    output_dir: str | Path,
    peptide_chains: Iterable[str] = (),
    restraint_mode: str = "pocket_shell",
    pocket_cutoff_angstrom: float = 6.0,
    k_schedule_kj_mol_nm2: Sequence[float] = (1000.0, 250.0, 50.0, 0.0),
    max_iterations_per_stage: int = 300,
    platform_name: str = "CUDA",
    allow_reference: bool = False,
) -> dict[str, Any]:
    """Run staged OpenMM induced-fit minimization over an XML topology triple.

    Fails closed with ``ToolError(error_type="unavailable")`` before creating
    output directories when OpenMM is unavailable.
    """
    if restraint_mode not in RESTRAINT_MODES:
        raise ValueError(
            f"invalid_restraint_mode: {restraint_mode!r}; expected one of {RESTRAINT_MODES}"
        )
    cutoff = _validate_finite_float(
        pocket_cutoff_angstrom, "pocket_cutoff_angstrom", allow_zero=False
    )
    max_iters = _validate_non_negative_int(
        max_iterations_per_stage, "max_iterations_per_stage"
    )
    if (
        isinstance(k_schedule_kj_mol_nm2, (str, bytes))
        or not isinstance(k_schedule_kj_mol_nm2, Sequence)
        or len(k_schedule_kj_mol_nm2) == 0
    ):
        raise ValueError(
            "invalid_restraint_schedule: k_schedule_kj_mol_nm2 must be a non-empty sequence"
        )
    k_schedule: list[float] = []
    for idx, k_val in enumerate(k_schedule_kj_mol_nm2):
        k_num = _validate_finite_float(
            k_val, f"k_schedule_kj_mol_nm2[{idx}]", allow_zero=True
        )
        if k_schedule and k_num > k_schedule[-1]:
            raise ValueError(
                f"invalid_restraint_schedule: k_schedule_kj_mol_nm2 must be non-increasing "
                f"({k_num} > {k_schedule[-1]})"
            )
        k_schedule.append(k_num)

    modules, platform_obj, resolved_platform = _require_openmm(
        platform_name, allow_reference=allow_reference
    )

    system_xml_path = _require_input_file(system_xml, "system_xml")
    topology_pdb_path = _require_input_file(topology_pdb, "topology_pdb")
    state_xml_path = (
        _require_input_file(state_xml, "state_xml")
        if state_xml is not None
        else None
    )

    loaded = _load_xml_triple(
        modules,
        system_xml_path=system_xml_path,
        topology_pdb_path=topology_pdb_path,
        state_xml_path=state_xml_path,
    )
    coords_override = (
        _positions_to_angstrom(loaded["positions"], modules)
        if (state_xml_path is not None and restraint_mode == "pocket_shell")
        else None
    )
    restraint_selection = select_restraint_atom_indices(
        topology_pdb_path,
        mode=restraint_mode,
        peptide_chains=peptide_chains,
        pocket_cutoff_angstrom=cutoff,
        coordinates_angstrom=coords_override,
    )

    system = loaded["system"]
    is_periodic = loaded["is_periodic"]
    _configure_barostat(system, modules, enable=False, is_periodic=is_periodic)

    has_restraint = bool(restraint_selection["restrained_indices"])
    if has_restraint:
        restraint_force = build_openmm_positional_restraint_force(
            loaded["positions"],
            restraint_selection["restrained_indices"],
            k_schedule[0],
            periodic=is_periodic,
        )
        system.addForce(restraint_force)

    unit = modules["unit"]
    integrator = modules["VerletIntegrator"](0.001 * unit.picoseconds)
    simulation = modules["Simulation"](
        loaded["topology"], system, integrator, platform_obj
    )
    simulation.context.setPositions(loaded["positions"])
    if is_periodic and loaded["box_vectors"] is not None:
        simulation.context.setPeriodicBoxVectors(*loaded["box_vectors"])

    if has_restraint:
        simulation.context.setParameter("k_pos", 0.0)
    init_energy, init_max_force = _energy_and_max_force(simulation, modules)
    if not (math.isfinite(init_energy) and math.isfinite(init_max_force)):
        raise ToolError(
            "minimization_non_finite: initial complex energy or force is non-finite.",
            error_type="internal",
            retriable=False,
            backend="OpenMM",
        )

    stages: list[dict[str, Any]] = []
    for stage_idx, k_val in enumerate(k_schedule, start=1):
        if has_restraint:
            simulation.context.setParameter("k_pos", k_val)
        modules["LocalEnergyMinimizer"].minimize(
            simulation.context, maxIterations=max_iters
        )
        stage_energy, stage_max_force = _energy_and_max_force(simulation, modules)
        if not (math.isfinite(stage_energy) and math.isfinite(stage_max_force)):
            raise ToolError(
                f"minimization_non_finite: non-finite energy or force after relaxation stage {stage_idx}.",
                error_type="internal",
                retriable=False,
                backend="OpenMM",
            )
        stages.append({
            "stage": stage_idx,
            "k_pos_kj_mol_nm2": k_val,
            "max_iterations": max_iters,
            "potential_energy_kj_mol": stage_energy,
            "max_force_kj_mol_nm": stage_max_force,
        })

    if has_restraint:
        simulation.context.setParameter("k_pos", 0.0)
    final_energy, final_max_force = _energy_and_max_force(simulation, modules)
    if not (math.isfinite(final_energy) and math.isfinite(final_max_force)):
        raise ToolError(
            "minimization_non_finite: final unrestrained energy or force is non-finite.",
            error_type="internal",
            retriable=False,
            backend="OpenMM",
        )

    warnings: list[str] = []
    if final_max_force > _MINIMIZED_MAX_FORCE_WARN_KJ_MOL_NM:
        warnings.append(
            f"Final maximum force {final_max_force:.3g} kJ/mol/nm exceeds "
            f"{_MINIMIZED_MAX_FORCE_WARN_KJ_MOL_NM:.1e} kJ/mol/nm; inspect for residual steric overlap."
        )

    final_state = simulation.context.getState(
        getPositions=True, getEnergy=True, enforcePeriodicBox=False
    )
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    relaxed_pdb = out_dir / "relaxed.pdb"
    relaxed_state = out_dir / "relaxed.state.xml"
    manifest_path = out_dir / "relaxation_manifest.json"

    _sync_topology_box(loaded["topology"], final_state, is_periodic=is_periodic)
    _write_pdb_atomic(
        modules, loaded["topology"], final_state.getPositions(), relaxed_pdb
    )
    _write_text_atomic(
        relaxed_state, modules["XmlSerializer"].serialize(final_state) + "\n"
    )

    manifest: dict[str, Any] = {
        "ok": True,
        "created_at_utc": _utc_now(),
        "scope": "induced_fit_energy_relaxation_only_not_experimental_affinity",
        "openmm_version": getattr(modules["openmm"], "__version__", "unknown"),
        "platform": resolved_platform,
        "is_periodic": is_periodic,
        "inputs": {
            "system_xml": str(system_xml_path),
            "system_xml_sha256": _sha256_file(system_xml_path),
            "topology_pdb": str(topology_pdb_path),
            "topology_pdb_sha256": _sha256_file(topology_pdb_path),
            "state_xml": str(state_xml_path) if state_xml_path is not None else None,
            "state_xml_sha256": (
                _sha256_file(state_xml_path) if state_xml_path is not None else None
            ),
        },
        "restraint_selection": {
            "mode": restraint_selection["mode"],
            "pocket_cutoff_angstrom": cutoff,
            "restrained_count": restraint_selection["restrained_count"],
            "flexible_pocket_count": len(restraint_selection["flexible_pocket_indices"]),
            "peptide_atom_count": restraint_selection["peptide_atom_count"],
            "receptor_atom_count": restraint_selection["receptor_atom_count"],
        },
        "initial_unrestrained_potential_energy_kj_mol": init_energy,
        "initial_max_force_kj_mol_nm": init_max_force,
        "final_unrestrained_potential_energy_kj_mol": final_energy,
        "final_max_force_kj_mol_nm": final_max_force,
        "stages": stages,
        "warnings": warnings,
        "outputs": {
            "relaxed_pdb": str(relaxed_pdb),
            "relaxed_pdb_sha256": _sha256_file(relaxed_pdb),
            "relaxed_state_xml": str(relaxed_state),
            "relaxed_state_xml_sha256": _sha256_file(relaxed_state),
            "manifest_json": str(manifest_path),
        },
    }
    _write_json_atomic(manifest_path, manifest)
    return manifest


def run_staged_equilibration(
    system_xml: str | Path,
    topology_pdb: str | Path,
    *,
    state_xml: str | Path | None = None,
    output_dir: str | Path,
    protocol: dict[str, Any] | None = None,
    peptide_chains: Iterable[str] = (),
    restraint_mode: str = "receptor_backbone",
    restraint_k_kj_mol_nm2: float = 500.0,
    distance_restraints: list[dict[str, Any]] | None = None,
    random_seed: int = 202601,
    platform_name: str = "CUDA",
    allow_reference: bool = False,
) -> dict[str, Any]:
    """Run NaN-resilient restrained NVT and optional NPT equilibration.

    Wraps NVT and NPT integration in ``run_with_halved_timestep`` (lazily
    imported from ``openmm_runtime_guards`` with a local identical fallback)
    and writes SHA-256-indexed ``equilibration_manifest.json``,
    ``equilibrated.pdb``, and ``equilibrated.state.xml``.
    """
    if restraint_mode not in RESTRAINT_MODES:
        raise ValueError(
            f"invalid_restraint_mode: {restraint_mode!r}; expected one of {RESTRAINT_MODES}"
        )
    restraint_k = _validate_finite_float(
        restraint_k_kj_mol_nm2, "restraint_k_kj_mol_nm2", allow_zero=True
    )
    seed = _validate_positive_int(random_seed, "random_seed")
    normalized_dist = normalize_distance_restraints(distance_restraints)
    proto = dict(protocol) if protocol is not None else plan_integrator_and_protocol()

    temp_k = _validate_finite_float(
        proto["temperature_kelvin"], "protocol.temperature_kelvin", allow_zero=False
    )
    dt_fs = _validate_finite_float(
        proto["timestep_fs"], "protocol.timestep_fs", allow_zero=False
    )
    friction = _validate_finite_float(
        proto.get("friction_per_ps", 1.0), "protocol.friction_per_ps", allow_zero=False
    )
    nvt_steps = _validate_non_negative_int(
        proto.get("nvt_steps", 0), "protocol.nvt_steps"
    )
    npt_steps = _validate_non_negative_int(
        proto.get("npt_steps", 0), "protocol.npt_steps"
    )
    barostat_enabled = bool(proto.get("barostat_enabled", False))
    pressure_bar = proto.get("pressure_bar")
    if barostat_enabled:
        pressure_bar = _validate_finite_float(
            pressure_bar, "protocol.pressure_bar", allow_zero=False
        )

    modules, platform_obj, resolved_platform = _require_openmm(
        platform_name, allow_reference=allow_reference
    )
    nan_retry = _get_nan_retry_runner()

    system_xml_path = _require_input_file(system_xml, "system_xml")
    topology_pdb_path = _require_input_file(topology_pdb, "topology_pdb")
    state_xml_path = (
        _require_input_file(state_xml, "state_xml")
        if state_xml is not None
        else None
    )

    loaded = _load_xml_triple(
        modules,
        system_xml_path=system_xml_path,
        topology_pdb_path=topology_pdb_path,
        state_xml_path=state_xml_path,
    )
    restraint_selection = select_restraint_atom_indices(
        topology_pdb_path,
        mode=restraint_mode,
        peptide_chains=peptide_chains,
        coordinates_angstrom=(
            _positions_to_angstrom(loaded["positions"], modules)
            if (state_xml_path is not None and restraint_mode == "pocket_shell")
            else None
        ),
    )
    is_periodic = loaded["is_periodic"]
    n_particles = loaded["system"].getNumParticles()
    unit = modules["unit"]

    # Validate distance restraint bounds before creating output directories.
    for dist_spec in normalized_dist:
        for field in ("atom_indices_group1", "atom_indices_group2"):
            for idx in dist_spec[field]:
                if idx >= n_particles:
                    raise ValueError(
                        f"restraint_atom_index_out_of_range: restraint {dist_spec['name']!r} "
                        f"{field} index {idx} >= {n_particles}"
                    )

    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    def _build_stage_system(*, with_barostat: bool, barostat_seed: int) -> Any:
        sys_obj = modules["XmlSerializer"].deserialize(loaded["system_text"])
        _configure_barostat(
            sys_obj,
            modules,
            enable=with_barostat,
            is_periodic=is_periodic,
            pressure_bar=pressure_bar,
            temperature_kelvin=temp_k,
            barostat_seed=barostat_seed,
        )
        if restraint_k > 0.0 and restraint_selection["restrained_indices"]:
            pos_force = build_openmm_positional_restraint_force(
                loaded["positions"],
                restraint_selection["restrained_indices"],
                restraint_k,
                periodic=is_periodic,
            )
            sys_obj.addForce(pos_force)
        for dist_spec in normalized_dist:
            sys_obj.addForce(
                build_openmm_centroid_distance_force(
                    dist_spec,
                    n_particles=sys_obj.getNumParticles(),
                    periodic_override=(
                        is_periodic and bool(dist_spec["use_periodic"])
                    ),
                )
            )
        return sys_obj

    current_positions = loaded["positions"]
    current_velocities = loaded["velocities"]
    current_box = loaded["box_vectors"]
    active_dt_fs = dt_fs
    warnings: list[str] = []

    nvt_retry: dict[str, Any] | None = None
    nvt_energy_csv: Path | None = None
    nvt_steps_executed = 0

    if nvt_steps > 0:
        nvt_system = _build_stage_system(
            with_barostat=False, barostat_seed=_offset_openmm_seed(seed, 1000)
        )
        nvt_integrator = modules["LangevinMiddleIntegrator"](
            temp_k * unit.kelvin,
            friction / unit.picosecond,
            active_dt_fs * unit.femtoseconds,
        )
        nvt_integrator.setRandomNumberSeed(seed)
        sim_nvt = modules["Simulation"](
            loaded["topology"], nvt_system, nvt_integrator, platform_obj
        )
        sim_nvt.context.setPositions(current_positions)
        if is_periodic and current_box is not None:
            sim_nvt.context.setPeriodicBoxVectors(*current_box)
        if current_velocities is not None:
            sim_nvt.context.setVelocities(current_velocities)
        else:
            sim_nvt.context.setVelocitiesToTemperature(temp_k * unit.kelvin, seed)

        nvt_start = sim_nvt.context.getState(
            getPositions=True, getVelocities=True, enforcePeriodicBox=False
        )
        nvt_start_pos = nvt_start.getPositions()
        nvt_start_vel = nvt_start.getVelocities()
        nvt_start_box = nvt_start.getPeriodicBoxVectors() if is_periodic else None
        nvt_energy_csv = out_dir / "nvt_energy.csv"
        requested_nvt_dt = active_dt_fs

        def _nvt_attempt(attempt_dt_fs: float) -> None:
            nonlocal nvt_steps_executed
            _close_reporters(sim_nvt)
            sim_nvt.context.setPositions(nvt_start_pos)
            sim_nvt.context.setVelocities(nvt_start_vel)
            if nvt_start_box is not None:
                sim_nvt.context.setPeriodicBoxVectors(*nvt_start_box)
            nvt_integrator.setStepSize(attempt_dt_fs * unit.femtoseconds)
            scaled_steps = max(1, int(round(nvt_steps * requested_nvt_dt / attempt_dt_fs)))
            report_interval = max(1, scaled_steps // 50)
            sim_nvt.reporters.append(
                modules["StateDataReporter"](
                    str(nvt_energy_csv),
                    report_interval,
                    step=True,
                    time=True,
                    potentialEnergy=True,
                    kineticEnergy=True,
                    totalEnergy=True,
                    temperature=True,
                    volume=is_periodic,
                    density=is_periodic,
                    separator=",",
                    append=False,
                )
            )
            try:
                sim_nvt.step(scaled_steps)
                energy_val, max_force_val = _energy_and_max_force(sim_nvt, modules)
                if not (math.isfinite(energy_val) and math.isfinite(max_force_val)):
                    raise RuntimeError(
                        "Non-finite energy or force detected during NVT equilibration"
                    )
                nvt_steps_executed = scaled_steps
            finally:
                _close_reporters(sim_nvt)

        nvt_retry = nan_retry(
            "nvt_equilibration",
            requested_nvt_dt,
            _nvt_attempt,
            floor_fs=0.5,
            log=logger,
        )
        if nvt_retry.get("retried"):
            active_dt_fs = float(nvt_retry["timestep_fs"])
            warnings.append(
                f"NVT equilibration retried after NaN and completed at {active_dt_fs} fs."
            )
        nvt_end = sim_nvt.context.getState(
            getPositions=True, getVelocities=True, enforcePeriodicBox=False
        )
        current_positions = nvt_end.getPositions()
        current_velocities = nvt_end.getVelocities()
        if is_periodic:
            current_box = nvt_end.getPeriodicBoxVectors()

    npt_retry: dict[str, Any] | None = None
    npt_energy_csv: Path | None = None
    npt_steps_executed = 0
    run_npt = barostat_enabled and npt_steps > 0 and is_periodic

    if run_npt:
        npt_system = _build_stage_system(
            with_barostat=True, barostat_seed=_offset_openmm_seed(seed, 2000)
        )
        npt_integrator = modules["LangevinMiddleIntegrator"](
            temp_k * unit.kelvin,
            friction / unit.picosecond,
            active_dt_fs * unit.femtoseconds,
        )
        npt_integrator.setRandomNumberSeed(_offset_openmm_seed(seed, 1000))
        sim_npt = modules["Simulation"](
            loaded["topology"], npt_system, npt_integrator, platform_obj
        )
        sim_npt.context.setPositions(current_positions)
        if current_box is not None:
            sim_npt.context.setPeriodicBoxVectors(*current_box)
        if current_velocities is not None:
            sim_npt.context.setVelocities(current_velocities)
        else:
            sim_npt.context.setVelocitiesToTemperature(
                temp_k * unit.kelvin, _offset_openmm_seed(seed, 1000)
            )

        npt_start = sim_npt.context.getState(
            getPositions=True, getVelocities=True, enforcePeriodicBox=False
        )
        npt_start_pos = npt_start.getPositions()
        npt_start_vel = npt_start.getVelocities()
        npt_start_box = npt_start.getPeriodicBoxVectors()
        npt_energy_csv = out_dir / "npt_energy.csv"
        requested_npt_dt = active_dt_fs
        scaled_base_npt_steps = max(1, int(round(npt_steps * dt_fs / active_dt_fs)))

        def _npt_attempt(attempt_dt_fs: float) -> None:
            nonlocal npt_steps_executed
            _close_reporters(sim_npt)
            sim_npt.context.setPositions(npt_start_pos)
            sim_npt.context.setVelocities(npt_start_vel)
            if npt_start_box is not None:
                sim_npt.context.setPeriodicBoxVectors(*npt_start_box)
            npt_integrator.setStepSize(attempt_dt_fs * unit.femtoseconds)
            scaled_steps = max(
                1,
                int(round(scaled_base_npt_steps * requested_npt_dt / attempt_dt_fs)),
            )
            report_interval = max(1, scaled_steps // 50)
            sim_npt.reporters.append(
                modules["StateDataReporter"](
                    str(npt_energy_csv),
                    report_interval,
                    step=True,
                    time=True,
                    potentialEnergy=True,
                    kineticEnergy=True,
                    totalEnergy=True,
                    temperature=True,
                    volume=True,
                    density=True,
                    separator=",",
                    append=False,
                )
            )
            try:
                sim_npt.step(scaled_steps)
                energy_val, max_force_val = _energy_and_max_force(sim_npt, modules)
                if not (math.isfinite(energy_val) and math.isfinite(max_force_val)):
                    raise RuntimeError(
                        "Non-finite energy or force detected during NPT equilibration"
                    )
                npt_steps_executed = scaled_steps
            finally:
                _close_reporters(sim_npt)

        npt_retry = nan_retry(
            "npt_equilibration",
            requested_npt_dt,
            _npt_attempt,
            floor_fs=0.5,
            log=logger,
        )
        if npt_retry.get("retried"):
            active_dt_fs = float(npt_retry["timestep_fs"])
            warnings.append(
                f"NPT equilibration retried after NaN and completed at {active_dt_fs} fs."
            )
        npt_end = sim_npt.context.getState(
            getPositions=True, getVelocities=True, enforcePeriodicBox=False
        )
        current_positions = npt_end.getPositions()
        current_velocities = npt_end.getVelocities()
        current_box = npt_end.getPeriodicBoxVectors()

    # Build a clean restraint-free state for portable production handoff
    clean_system = modules["XmlSerializer"].deserialize(loaded["system_text"])
    _configure_barostat(
        clean_system,
        modules,
        enable=run_npt,
        is_periodic=is_periodic,
        pressure_bar=pressure_bar,
        temperature_kelvin=temp_k,
        barostat_seed=_offset_openmm_seed(seed, 3000),
    )
    clean_integrator = modules["LangevinMiddleIntegrator"](
        temp_k * unit.kelvin,
        friction / unit.picosecond,
        active_dt_fs * unit.femtoseconds,
    )
    clean_integrator.setRandomNumberSeed(_offset_openmm_seed(seed, 3000))
    clean_sim = modules["Simulation"](
        loaded["topology"], clean_system, clean_integrator, platform_obj
    )
    clean_sim.context.setPositions(current_positions)
    if current_velocities is not None:
        clean_sim.context.setVelocities(current_velocities)
    if is_periodic and current_box is not None:
        clean_sim.context.setPeriodicBoxVectors(*current_box)
    final_state = clean_sim.context.getState(
        getPositions=True,
        getVelocities=True,
        getEnergy=True,
        enforcePeriodicBox=False,
    )

    equilibrated_pdb = out_dir / "equilibrated.pdb"
    equilibrated_state_xml = out_dir / "equilibrated.state.xml"
    manifest_path = out_dir / "equilibration_manifest.json"
    _sync_topology_box(loaded["topology"], final_state, is_periodic=is_periodic)
    _write_pdb_atomic(
        modules, loaded["topology"], final_state.getPositions(), equilibrated_pdb
    )
    _write_text_atomic(
        equilibrated_state_xml,
        modules["XmlSerializer"].serialize(final_state) + "\n",
    )

    outputs: dict[str, Any] = {
        "equilibrated_pdb": str(equilibrated_pdb),
        "equilibrated_pdb_sha256": _sha256_file(equilibrated_pdb),
        "equilibrated_state_xml": str(equilibrated_state_xml),
        "equilibrated_state_xml_sha256": _sha256_file(equilibrated_state_xml),
        "manifest_json": str(manifest_path),
    }
    if nvt_energy_csv is not None and nvt_energy_csv.is_file():
        outputs["nvt_energy_csv"] = str(nvt_energy_csv)
        outputs["nvt_energy_csv_sha256"] = _sha256_file(nvt_energy_csv)
    if npt_energy_csv is not None and npt_energy_csv.is_file():
        outputs["npt_energy_csv"] = str(npt_energy_csv)
        outputs["npt_energy_csv_sha256"] = _sha256_file(npt_energy_csv)

    manifest: dict[str, Any] = {
        "ok": True,
        "created_at_utc": _utc_now(),
        "scope": "equilibration_only_not_experimental_affinity",
        "openmm_version": getattr(modules["openmm"], "__version__", "unknown"),
        "platform": resolved_platform,
        "random_seed": seed,
        "effective_timestep_fs": active_dt_fs,
        "ensemble": "NPT" if run_npt else "NVT",
        "nvt_steps_executed": nvt_steps_executed,
        "npt_steps_executed": npt_steps_executed,
        "nvt_retry": nvt_retry,
        "npt_retry": npt_retry,
        "protocol": proto,
        "inputs": {
            "system_xml": str(system_xml_path),
            "system_xml_sha256": _sha256_file(system_xml_path),
            "topology_pdb": str(topology_pdb_path),
            "topology_pdb_sha256": _sha256_file(topology_pdb_path),
            "state_xml": str(state_xml_path) if state_xml_path is not None else None,
            "state_xml_sha256": (
                _sha256_file(state_xml_path) if state_xml_path is not None else None
            ),
        },
        "restraint_selection": {
            "mode": restraint_selection["mode"],
            "restraint_k_kj_mol_nm2": restraint_k,
            "restrained_count": restraint_selection["restrained_count"],
        },
        "distance_restraints": normalized_dist,
        "distance_restraint_signature": (
            distance_restraint_signature(normalized_dist)
            if normalized_dist
            else None
        ),
        "warnings": warnings,
        "outputs": outputs,
    }
    _write_json_atomic(manifest_path, manifest)
    return manifest


def _segment_files(out_dir: Path, segment_index: int) -> dict[str, Path]:
    prefix = f"segment_{segment_index:03d}"
    return {
        "dcd": out_dir / f"{prefix}.dcd",
        "csv": out_dir / f"{prefix}_state_data.csv",
        "state_xml": out_dir / f"{prefix}.state.xml",
        "checkpoint": out_dir / f"{prefix}.chk",
        "manifest": out_dir / f"{prefix}.json",
    }


def _segment_physics_matches(recorded: Any, expected: dict[str, Any]) -> bool:
    if not isinstance(recorded, dict):
        return False
    if bool(recorded.get("barostat_enabled")) != bool(expected["barostat_enabled"]):
        return False
    for key in ("timestep_fs", "temperature_kelvin", "friction_per_ps"):
        rec_val = recorded.get(key)
        exp_val = expected[key]
        if isinstance(rec_val, bool) or not isinstance(rec_val, (int, float)):
            return False
        if not math.isclose(float(rec_val), float(exp_val), rel_tol=1e-9, abs_tol=1e-9):
            return False
    exp_p = expected["pressure_bar"]
    rec_p = recorded.get("pressure_bar")
    if exp_p is None:
        return rec_p is None
    if isinstance(rec_p, bool) or not isinstance(rec_p, (int, float)):
        return False
    return math.isclose(float(rec_p), float(exp_p), rel_tol=1e-9, abs_tol=1e-9)


def _load_validated_segments(
    out_dir: Path,
    *,
    segment_count: int,
    segment_steps: int,
    replica_id: int,
    random_seed: int,
    system_xml_sha256: str,
    topology_pdb_sha256: str,
    state_xml_sha256: str,
    segment_physics: dict[str, Any],
) -> list[dict[str, Any]]:
    completed: list[dict[str, Any]] = []
    gap_seen = False
    for seg_idx in range(1, segment_count + 1):
        paths = _segment_files(out_dir, seg_idx)
        if not paths["manifest"].is_file():
            gap_seen = True
            continue
        if gap_seen:
            raise ToolError(
                f"production_resume_integrity_error: non-contiguous segment {seg_idx} "
                f"follows a missing segment manifest in {out_dir}.",
                error_type="invalid_input",
                retriable=False,
                backend="OpenMM",
            )
        try:
            manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ToolError(
                f"production_resume_integrity_error: cannot parse {paths['manifest']}: {exc}",
                error_type="invalid_input",
                retriable=False,
                backend="OpenMM",
            ) from exc

        if not isinstance(manifest, dict):
            raise ToolError(
                f"production_resume_integrity_error: segment {seg_idx} manifest must be a JSON object.",
                error_type="invalid_input",
                retriable=False,
                backend="OpenMM",
            )

        raw_end_step = manifest.get("end_step")
        raw_replica_id = manifest.get("replica_id")
        raw_seed = manifest.get("random_seed")
        expected_end_step = seg_idx * segment_steps
        if (
            manifest.get("status") != "completed"
            or isinstance(raw_end_step, bool)
            or not isinstance(raw_end_step, int)
            or raw_end_step != expected_end_step
            or isinstance(raw_replica_id, bool)
            or raw_replica_id != replica_id
            or isinstance(raw_seed, bool)
            or raw_seed != random_seed
            or manifest.get("input_system_xml_sha256") != system_xml_sha256
            or manifest.get("input_topology_pdb_sha256") != topology_pdb_sha256
            or manifest.get("input_state_xml_sha256") != state_xml_sha256
            or not _segment_physics_matches(manifest.get("physics"), segment_physics)
        ):
            raise ToolError(
                f"production_resume_integrity_error: segment {seg_idx} manifest provenance or physics mismatch.",
                error_type="invalid_input",
                retriable=False,
                backend="OpenMM",
            )
        for key in ("dcd", "csv", "state_xml", "checkpoint"):
            artifact = paths[key]
            if not artifact.is_file() or _sha256_file(artifact) != manifest.get(f"{key}_sha256"):
                raise ToolError(
                    f"production_resume_integrity_error: segment {seg_idx} {key} SHA-256 mismatch at {artifact}.",
                    error_type="invalid_input",
                    retriable=False,
                    backend="OpenMM",
                )
        completed.append(manifest)
    return completed


def run_segmented_production(
    system_xml: str | Path,
    topology_pdb: str | Path,
    state_xml: str | Path,
    *,
    output_dir: str | Path,
    protocol: dict[str, Any] | None = None,
    replica_id: int = 1,
    random_seed: int = 202601,
    existing_sibling_seeds: Iterable[int] = (),
    allow_seed_reuse: bool = False,
    resume: bool = True,
    platform_name: str = "CUDA",
    allow_reference: bool = False,
) -> dict[str, Any]:
    """Run hash-bound, restartable segmented production MD over an XML triple.

    Enforces sibling seed-collision detection before starting, checks OpenMM
    availability before creating output files, and writes per-segment SHA-256
    manifests plus ``production_manifest.json``.
    """
    rep_id = _validate_positive_int(replica_id, "replica_id")
    seed = allocate_replica_seeds(
        1,
        seed_base=random_seed,
        existing_seeds=existing_sibling_seeds,
        allow_seed_reuse=allow_seed_reuse,
    )[0]
    if not isinstance(resume, bool):
        raise ValueError(f"resume must be a bool, got {resume!r}")

    proto = dict(protocol) if protocol is not None else plan_integrator_and_protocol()
    temp_k = _validate_finite_float(
        proto["temperature_kelvin"], "protocol.temperature_kelvin", allow_zero=False
    )
    dt_fs = _validate_finite_float(
        proto["timestep_fs"], "protocol.timestep_fs", allow_zero=False
    )
    friction = _validate_finite_float(
        proto.get("friction_per_ps", 1.0), "protocol.friction_per_ps", allow_zero=False
    )
    segment_count = _validate_positive_int(
        proto["segment_count"], "protocol.segment_count"
    )
    segment_steps = _validate_positive_int(
        proto["segment_steps"], "protocol.segment_steps"
    )
    barostat_enabled = bool(proto.get("barostat_enabled", False))
    pressure_bar = proto.get("pressure_bar")
    if barostat_enabled:
        pressure_bar = _validate_finite_float(
            pressure_bar, "protocol.pressure_bar", allow_zero=False
        )

    modules, platform_obj, resolved_platform = _require_openmm(
        platform_name, allow_reference=allow_reference
    )

    system_xml_path = _require_input_file(system_xml, "system_xml")
    topology_pdb_path = _require_input_file(topology_pdb, "topology_pdb")
    state_xml_path = _require_input_file(state_xml, "state_xml")

    system_xml_sha256 = _sha256_file(system_xml_path)
    topology_pdb_sha256 = _sha256_file(topology_pdb_path)
    state_xml_sha256 = _sha256_file(state_xml_path)

    loaded = _load_xml_triple(
        modules,
        system_xml_path=system_xml_path,
        topology_pdb_path=topology_pdb_path,
        state_xml_path=state_xml_path,
    )
    is_periodic = loaded["is_periodic"]
    effective_barostat = bool(barostat_enabled and is_periodic)
    segment_physics: dict[str, Any] = {
        "timestep_fs": dt_fs,
        "temperature_kelvin": temp_k,
        "friction_per_ps": friction,
        "barostat_enabled": effective_barostat,
        "pressure_bar": pressure_bar if effective_barostat else None,
    }

    out_dir = Path(output_dir).expanduser().resolve()
    completed = (
        _load_validated_segments(
            out_dir,
            segment_count=segment_count,
            segment_steps=segment_steps,
            replica_id=rep_id,
            random_seed=seed,
            system_xml_sha256=system_xml_sha256,
            topology_pdb_sha256=topology_pdb_sha256,
            state_xml_sha256=state_xml_sha256,
            segment_physics=segment_physics,
        )
        if (resume and out_dir.is_dir())
        else []
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    unit = modules["unit"]
    sibling_seed_list = [int(s) for s in existing_sibling_seeds if not isinstance(s, bool)]
    effective_integrator_seed = _derive_segment_seed(
        seed,
        replica_id=rep_id,
        completed_segments=len(completed),
        stream="integrator",
        forbidden_seeds=sibling_seed_list,
    )
    effective_barostat_seed = _derive_segment_seed(
        seed,
        replica_id=rep_id,
        completed_segments=len(completed),
        stream="barostat",
        forbidden_seeds=[*sibling_seed_list, effective_integrator_seed],
    )

    system = loaded["system"]
    _configure_barostat(
        system,
        modules,
        enable=barostat_enabled,
        is_periodic=is_periodic,
        pressure_bar=pressure_bar,
        temperature_kelvin=temp_k,
        barostat_seed=effective_barostat_seed,
    )

    integrator = modules["LangevinMiddleIntegrator"](
        temp_k * unit.kelvin,
        friction / unit.picosecond,
        dt_fs * unit.femtoseconds,
    )
    integrator.setRandomNumberSeed(effective_integrator_seed)
    simulation = modules["Simulation"](
        loaded["topology"], system, integrator, platform_obj
    )

    resume_restored_via = "fresh"
    active_integrator_seed = effective_integrator_seed
    if completed:
        last_paths = _segment_files(out_dir, len(completed))
        restored_checkpoint = False
        if (
            last_paths["checkpoint"].is_file()
            and hasattr(simulation.context, "loadCheckpoint")
        ):
            try:
                chk_bytes = last_paths["checkpoint"].read_bytes()
                if chk_bytes:
                    simulation.context.loadCheckpoint(chk_bytes)
                    restored_checkpoint = True
                    resume_restored_via = "checkpoint"
                    prev_seed = completed[-1].get("effective_integrator_seed")
                    if isinstance(prev_seed, int) and not isinstance(prev_seed, bool):
                        active_integrator_seed = prev_seed
            except Exception:  # noqa: BLE001 - cross-platform checkpoint fallback to XML state
                restored_checkpoint = False
        if not restored_checkpoint:
            last_state = modules["XmlSerializer"].deserialize(
                last_paths["state_xml"].read_text(encoding="utf-8")
            )
            simulation.context.setPositions(last_state.getPositions())
            try:
                simulation.context.setVelocities(last_state.getVelocities())
            except Exception:  # noqa: BLE001
                simulation.context.setVelocitiesToTemperature(
                    temp_k * unit.kelvin, effective_integrator_seed
                )
            if is_periodic:
                last_box = last_state.getPeriodicBoxVectors()
                if last_box is not None:
                    simulation.context.setPeriodicBoxVectors(*last_box)
            if hasattr(last_state, "getTime") and hasattr(simulation.context, "setTime"):
                try:
                    last_time = last_state.getTime()
                    if last_time is not None:
                        simulation.context.setTime(last_time)
                except Exception:  # noqa: BLE001
                    pass
            resume_restored_via = "state_xml"
            active_integrator_seed = effective_integrator_seed
        simulation.currentStep = int(completed[-1]["end_step"])
        if len(completed) >= segment_count:
            prev_seed = completed[-1].get("effective_integrator_seed")
            if isinstance(prev_seed, int) and not isinstance(prev_seed, bool):
                active_integrator_seed = prev_seed
    else:
        simulation.context.setPositions(loaded["positions"])
        if is_periodic and loaded["box_vectors"] is not None:
            simulation.context.setPeriodicBoxVectors(*loaded["box_vectors"])
        if loaded["velocities"] is not None:
            simulation.context.setVelocities(loaded["velocities"])
        else:
            vel_seed = _derive_segment_seed(
                seed,
                replica_id=rep_id,
                completed_segments=0,
                stream="velocities",
                forbidden_seeds=[*sibling_seed_list, effective_integrator_seed, effective_barostat_seed],
            )
            simulation.context.setVelocitiesToTemperature(
                temp_k * unit.kelvin, vel_seed
            )
        simulation.currentStep = 0

    segment_manifests = list(completed)
    executed_count = 0
    report_interval = max(1, segment_steps // 100)

    for seg_idx in range(len(completed) + 1, segment_count + 1):
        paths = _segment_files(out_dir, seg_idx)
        start_step = int(simulation.currentStep)
        try:
            dcd_rep = modules["DCDReporter"](
                str(paths["dcd"]),
                report_interval,
                append=False,
                enforcePeriodicBox=False,
            )
        except TypeError:
            dcd_rep = modules["DCDReporter"](
                str(paths["dcd"]),
                report_interval,
                append=False,
            )
        simulation.reporters.append(dcd_rep)
        simulation.reporters.append(
            modules["StateDataReporter"](
                str(paths["csv"]),
                report_interval,
                step=True,
                time=True,
                potentialEnergy=True,
                kineticEnergy=True,
                totalEnergy=True,
                temperature=True,
                volume=is_periodic,
                density=is_periodic,
                separator=",",
                append=False,
            )
        )
        try:
            simulation.step(segment_steps)
        finally:
            _close_reporters(simulation)

        seg_state = simulation.context.getState(
            getPositions=True,
            getVelocities=True,
            getEnergy=True,
            enforcePeriodicBox=False,
        )
        final_energy = float(
            seg_state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
        )
        if not math.isfinite(final_energy):
            raise ToolError(
                f"production_non_finite_energy: non-finite potential energy after segment {seg_idx}.",
                error_type="internal",
                retriable=False,
                backend="OpenMM",
            )

        _write_text_atomic(
            paths["state_xml"],
            modules["XmlSerializer"].serialize(seg_state) + "\n",
        )
        _write_bytes_atomic(
            paths["checkpoint"], simulation.context.createCheckpoint()
        )

        seg_manifest = {
            "status": "completed",
            "created_at_utc": _utc_now(),
            "replica_id": rep_id,
            "random_seed": seed,
            "effective_integrator_seed": active_integrator_seed,
            "segment": seg_idx,
            "start_step": start_step,
            "end_step": int(simulation.currentStep),
            "steps": segment_steps,
            "final_potential_energy_kj_mol": final_energy,
            "input_system_xml_sha256": system_xml_sha256,
            "input_topology_pdb_sha256": topology_pdb_sha256,
            "input_state_xml_sha256": state_xml_sha256,
            "physics": segment_physics,
            "dcd": str(paths["dcd"]),
            "dcd_sha256": _sha256_file(paths["dcd"]),
            "csv": str(paths["csv"]),
            "csv_sha256": _sha256_file(paths["csv"]),
            "state_xml": str(paths["state_xml"]),
            "state_xml_sha256": _sha256_file(paths["state_xml"]),
            "checkpoint": str(paths["checkpoint"]),
            "checkpoint_sha256": _sha256_file(paths["checkpoint"]),
        }
        _write_json_atomic(paths["manifest"], seg_manifest)
        segment_manifests.append(seg_manifest)
        executed_count += 1

    final_state = simulation.context.getState(
        getPositions=True,
        getVelocities=True,
        getEnergy=True,
        enforcePeriodicBox=False,
    )
    final_pdb = out_dir / "production_final.pdb"
    final_state_xml = out_dir / "production_final.state.xml"
    manifest_path = out_dir / "production_manifest.json"
    _sync_topology_box(loaded["topology"], final_state, is_periodic=is_periodic)
    _write_pdb_atomic(
        modules, loaded["topology"], final_state.getPositions(), final_pdb
    )
    _write_text_atomic(
        final_state_xml, modules["XmlSerializer"].serialize(final_state) + "\n"
    )

    manifest: dict[str, Any] = {
        "ok": True,
        "created_at_utc": _utc_now(),
        "scope": "md_trajectory_generation_only_not_experimental_affinity",
        "openmm_version": getattr(modules["openmm"], "__version__", "unknown"),
        "platform": resolved_platform,
        "replica_id": rep_id,
        "random_seed": seed,
        "effective_integrator_seed": active_integrator_seed,
        "ensemble": "NPT" if effective_barostat else "NVT",
        "protocol": proto,
        "resumed_segments_count": len(completed),
        "resume_restored_via": resume_restored_via,
        "executed_segments_count": executed_count,
        "total_segments_count": len(segment_manifests),
        "inputs": {
            "system_xml": str(system_xml_path),
            "system_xml_sha256": system_xml_sha256,
            "topology_pdb": str(topology_pdb_path),
            "topology_pdb_sha256": topology_pdb_sha256,
            "state_xml": str(state_xml_path),
            "state_xml_sha256": state_xml_sha256,
        },
        "segments": segment_manifests,
        "outputs": {
            "final_pdb": str(final_pdb),
            "final_pdb_sha256": _sha256_file(final_pdb),
            "final_state_xml": str(final_state_xml),
            "final_state_xml_sha256": _sha256_file(final_state_xml),
            "manifest_json": str(manifest_path),
        },
    }
    _write_json_atomic(manifest_path, manifest)
    return manifest


__all__ = [
    "allocate_replica_seeds",
    "compute_md_persistence_metrics",
    "kabsch_align_and_rmsd",
    "run_induced_fit_relaxation",
    "run_segmented_production",
    "run_staged_equilibration",
]
