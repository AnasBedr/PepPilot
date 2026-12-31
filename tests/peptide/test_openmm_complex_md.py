"""Unit & real-OpenMM integration tests for Track #1 complex builder, restraints, and MD."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from peppilot.engines.errors import ToolError
from peppilot.engines.openmm_complex_builder import (
    build_peptide_receptor_openmm_system,
    probe_complex_builder_stack,
)
from peppilot.engines.openmm_complex_md import (
    _derive_segment_seed,
    allocate_replica_seeds,
    compute_md_persistence_metrics,
    kabsch_align_and_rmsd,
    run_induced_fit_relaxation,
    run_segmented_production,
    run_staged_equilibration,
)
from peppilot.engines.openmm_restraints import (
    normalize_distance_restraints,
    parse_pdb_atoms,
    plan_integrator_and_protocol,
    select_restraint_atom_indices,
)


def _write_mini_complex_pdb(path: Path) -> Path:
    """Write a minimal 2-chain PDB (receptor chain A + ligand chain Z) for pure-CPU tests."""
    lines = [
        "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N",
        "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C",
        "ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00  0.00           C",
        "ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00  0.00           O",
        "ATOM      5  CB  ALA A   1       1.986  -0.760  -1.217  1.00  0.00           C",
        "TER",
        "HETATM    6  C1  LIG Z   1       5.000   0.000   0.000  1.00  0.00           C",
        "HETATM    7  O1  LIG Z   1       6.200   0.000   0.000  1.00  0.00           O",
        "END",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_probe_complex_builder_stack_and_fail_closed_without_openmm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    stack = probe_complex_builder_stack()
    for key in ("rdkit", "numpy", "openmm", "openmmforcefields", "openff_toolkit", "pdbfixer"):
        assert isinstance(stack[key], bool)

    monkeypatch.setattr(
        "peppilot.engines.openmm_complex_builder.probe_complex_builder_stack",
        lambda: {k: False for k in stack},
    )
    out = tmp_path / "should_not_create"
    with pytest.raises(ToolError) as exc_info:
        build_peptide_receptor_openmm_system(tmp_path / "r.pdb", tmp_path / "l.sdf", output_dir=out)
    assert exc_info.value.error_type == "unavailable"
    assert not out.exists()


def test_restraint_selection_and_protocol_planner(tmp_path: Path):
    pdb = _write_mini_complex_pdb(tmp_path / "mini.pdb")
    atoms = parse_pdb_atoms(pdb)
    assert len(atoms) == 7

    bb = select_restraint_atom_indices(pdb, mode="receptor_backbone", peptide_chains=["Z"], receptor_chains=["A"])
    assert bb["restrained_indices"] == [0, 1, 2, 3]
    assert bb["restrained_count"] == 4

    dist = normalize_distance_restraints([
        {
            "name": "pocket_anchor",
            "atom_indices_group1": [1],
            "atom_indices_group2": [5],
            "target_distance_nm": 0.35,
            "force_constant_kj_mol_nm2": 500.0,
        }
    ])
    assert len(dist) == 1
    assert dist[0]["name"] == "pocket_anchor"

    proto = plan_integrator_and_protocol(timestep_fs=2.0, production_time_ns=0.002, segment_ns=0.001)
    assert proto["timestep_fs"] == 2.0
    assert proto["segment_count"] == 2
    assert proto["segment_steps"] == 500


def test_allocate_replica_seeds_and_non_colliding_resumed_seed():
    seeds = allocate_replica_seeds(3, seed_base=202601)
    assert seeds == [202601, 202602, 202603]

    with pytest.raises(ValueError, match="production_sibling_seed_collision"):
        allocate_replica_seeds(1, seed_base=202602, existing_seeds=seeds)

    # P2 regression: resumed replica 1 (seed=202601, completed_segments=1) MUST NOT collide with sibling 202602!
    fresh_seed = _derive_segment_seed(202601, replica_id=1, completed_segments=0, stream="integrator")
    assert fresh_seed == 202601
    resumed_seed = _derive_segment_seed(
        202601,
        replica_id=1,
        completed_segments=1,
        stream="integrator",
        forbidden_seeds=seeds,
    )
    assert resumed_seed not in set(seeds)
    assert resumed_seed == _derive_segment_seed(
        202601,
        replica_id=1,
        completed_segments=1,
        stream="integrator",
        forbidden_seeds=seeds,
    )


def test_kabsch_align_and_persistence_metrics_cpu(tmp_path: Path):
    np = pytest.importorskip("numpy")
    pdb = _write_mini_complex_pdb(tmp_path / "mini.pdb")
    atoms = parse_pdb_atoms(pdb)
    ref = np.array([[a["x"], a["y"], a["z"]] for a in atoms], dtype=np.float64)
    # Apply pure translation + tiny perturbation
    f1 = ref + np.array([2.5, -1.0, 0.5])
    f2 = f1.copy()
    f2[5:, 0] += 0.25
    rmsd_self = kabsch_align_and_rmsd(f1[:4], ref[:4])
    assert rmsd_self < 1e-6

    # Verify fail-closed synthetic-observable guard when measured observables are omitted
    unmeasured = compute_md_persistence_metrics(
        pdb,
        [ref, f1, f2],
        peptide_chains=["Z"],
        receptor_chains=["A"],
        contact_cutoff_angstrom=5.5,
    )
    assert unmeasured["validator_eligible"] is False
    assert "segments" not in unmeasured

    metrics = compute_md_persistence_metrics(
        pdb,
        [ref, f1, f2],
        peptide_chains=["Z"],
        receptor_chains=["A"],
        contact_cutoff_angstrom=5.5,
        times_ns=[0.0, 1.0, 2.0],
        temperatures_k=[300.0, 300.5, 299.8],
        potential_energies_kj_mol=[-100.0, -101.0, -100.5],
    )
    assert metrics["validator_eligible"] is True
    assert "segments" in metrics
    assert metrics["max_receptor_rmsd_angstrom"] < 1e-4
    assert metrics["max_ligand_pose_rmsd_angstrom"] < 0.35


def test_real_openmm_induced_fit_equilibration_and_resumable_production(tmp_path: Path):
    """Real OpenMM end-to-end test verifying P2 fixes (enforcePeriodicBox=False, setTime, resume)."""
    openmm = pytest.importorskip("openmm")
    from openmm import app, unit

    # Build a small real OpenMM harmonic-bonded 2-chain complex (receptor chain A + ligand chain Z)
    top = app.Topology()
    ch_a = top.addChain("A")
    res_a = top.addResidue("ALA", ch_a, "1")
    a_n = top.addAtom("N", app.Element.getBySymbol("N"), res_a)
    a_ca = top.addAtom("CA", app.Element.getBySymbol("C"), res_a)
    a_c = top.addAtom("C", app.Element.getBySymbol("C"), res_a)
    a_o = top.addAtom("O", app.Element.getBySymbol("O"), res_a)
    top.addBond(a_n, a_ca)
    top.addBond(a_ca, a_c)
    top.addBond(a_c, a_o)

    ch_z = top.addChain("Z")
    res_z = top.addResidue("LIG", ch_z, "1")
    z_c1 = top.addAtom("C1", app.Element.getBySymbol("C"), res_z)
    z_c2 = top.addAtom("C2", app.Element.getBySymbol("C"), res_z)
    top.addBond(z_c1, z_c2)

    system = openmm.System()
    for mass in (14.0, 12.0, 12.0, 16.0, 12.0, 12.0):
        system.addParticle(mass)
    bonds = openmm.HarmonicBondForce()
    for i, j, r0 in ((0, 1, 0.146), (1, 2, 0.152), (2, 3, 0.123), (4, 5, 0.154)):
        bonds.addBond(i, j, r0, 200000.0)
    system.addForce(bonds)
    nb = openmm.NonbondedForce()
    for _ in range(6):
        nb.addParticle(0.0, 0.34, 0.35)
    system.addForce(nb)

    positions = [
        openmm.Vec3(0.0, 0.0, 0.0),
        openmm.Vec3(0.18, 0.0, 0.0),  # slightly stretched to ensure E_final < E_init
        openmm.Vec3(0.25, 0.15, 0.0),
        openmm.Vec3(0.20, 0.27, 0.0),
        openmm.Vec3(0.55, 0.0, 0.0),
        openmm.Vec3(0.74, 0.0, 0.0),
    ] * unit.nanometer

    sys_xml = tmp_path / "system.xml"
    top_pdb = tmp_path / "topology.pdb"
    state_xml = tmp_path / "state.xml"
    sys_xml.write_text(openmm.XmlSerializer.serialize(system), encoding="utf-8")
    with top_pdb.open("w", encoding="utf-8") as fh:
        app.PDBFile.writeFile(top, positions, fh, keepIds=True)
    ctx = openmm.Context(system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(positions)
    state_xml.write_text(openmm.XmlSerializer.serialize(ctx.getState(getPositions=True)), encoding="utf-8")
    del ctx

    # 1. Induced-fit relaxation
    relax = run_induced_fit_relaxation(
        sys_xml,
        top_pdb,
        state_xml=state_xml,
        output_dir=tmp_path / "relax",
        peptide_chains=["Z"],
        restraint_mode="receptor_backbone",
        k_schedule_kj_mol_nm2=(1000.0, 0.0),
        max_iterations_per_stage=200,
        platform_name="Reference",
        allow_reference=True,
    )
    assert relax["ok"] is True
    assert relax["final_unrestrained_potential_energy_kj_mol"] < relax["initial_unrestrained_potential_energy_kj_mol"]

    # 2. Staged equilibration
    eq_proto = plan_integrator_and_protocol(
        timestep_fs=2.0,
        implicit_solvent=True,
        pressure_bar=None,
        nvt_time_ns=0.00008,  # 40 steps
        npt_time_ns=0.0,
        production_time_ns=0.0002,
        segment_ns=0.0001,
    )
    eq = run_staged_equilibration(
        sys_xml,
        top_pdb,
        state_xml=relax["outputs"]["relaxed_state_xml"],
        output_dir=tmp_path / "eq",
        protocol=eq_proto,
        peptide_chains=["Z"],
        restraint_mode="receptor_backbone",
        platform_name="Reference",
        allow_reference=True,
    )
    assert eq["ok"] is True

    # 3. Segmented production (1 segment -> then resume to 2 segments via BOTH checkpoint and forced state_xml fallback!)
    prod_dir = tmp_path / "prod"
    proto1 = dict(eq_proto, segment_count=1, segment_steps=50)
    p1 = run_segmented_production(
        sys_xml,
        top_pdb,
        eq["outputs"]["equilibrated_state_xml"],
        output_dir=prod_dir,
        protocol=proto1,
        replica_id=1,
        random_seed=202601,
        existing_sibling_seeds=[202602, 202603],
        resume=True,
        platform_name="Reference",
        allow_reference=True,
    )
    assert p1["ok"] is True
    assert p1["executed_segments_count"] == 1
    assert p1["effective_integrator_seed"] == 202601

    # 3a. Forced state_xml resume fallback (monkeypatch loadCheckpoint to raise -> exercises setTime + non-colliding seed!)
    orig_load_chk = openmm.Context.loadCheckpoint
    try:
        def _fail_chk(self, data):
            raise RuntimeError("simulated cross-platform checkpoint mismatch")
        openmm.Context.loadCheckpoint = _fail_chk  # type: ignore[method-assign]
        proto2 = dict(eq_proto, segment_count=2, segment_steps=50)
        p2 = run_segmented_production(
            sys_xml,
            top_pdb,
            eq["outputs"]["equilibrated_state_xml"],
            output_dir=prod_dir,
            protocol=proto2,
            replica_id=1,
            random_seed=202601,
            existing_sibling_seeds=[202602, 202603],
            resume=True,
            platform_name="Reference",
            allow_reference=True,
        )
    finally:
        openmm.Context.loadCheckpoint = orig_load_chk  # type: ignore[method-assign]

    assert p2["ok"] is True
    assert p2["resumed_segments_count"] == 1
    assert p2["executed_segments_count"] == 1
    assert p2["resume_restored_via"] == "state_xml"
    assert p2["effective_integrator_seed"] not in {202601, 202602, 202603}
    seg2_csv_lines = (prod_dir / "segment_002_state_data.csv").read_text(encoding="utf-8").strip().splitlines()
    first_seg2_time_ps = float(seg2_csv_lines[1].split(",")[1])
    assert first_seg2_time_ps > 0.10, f"Expected continuous time > 0.10 ps on state_xml resume, got {first_seg2_time_ps}"

    # 3b. Checkpoint resume on segment 3 preserves active PRNG stream provenance
    proto3 = dict(eq_proto, segment_count=3, segment_steps=50)
    p3 = run_segmented_production(
        sys_xml,
        top_pdb,
        eq["outputs"]["equilibrated_state_xml"],
        output_dir=prod_dir,
        protocol=proto3,
        replica_id=1,
        random_seed=202601,
        existing_sibling_seeds=[202602, 202603],
        resume=True,
        platform_name="Reference",
        allow_reference=True,
    )
    assert p3["ok"] is True
    assert p3["resume_restored_via"] == "checkpoint"
    assert p3["effective_integrator_seed"] == p2["effective_integrator_seed"]

    # 3c. Tampered segment DCD must fail closed via SHA-256 verification
    (prod_dir / "segment_001.dcd").write_bytes(b"corrupted")
    with pytest.raises(ToolError, match="production_resume_integrity_error"):
        run_segmented_production(
            sys_xml,
            top_pdb,
            eq["outputs"]["equilibrated_state_xml"],
            output_dir=prod_dir,
            protocol=dict(eq_proto, segment_count=4, segment_steps=50),
            replica_id=1,
            random_seed=202601,
            existing_sibling_seeds=[202602, 202603],
            resume=True,
            platform_name="Reference",
            allow_reference=True,
        )


def test_pocket_shell_restraint_selection_and_shared_reference_persistence(tmp_path: Path):
    np = pytest.importorskip("numpy")
    pdb = _write_mini_complex_pdb(tmp_path / "mini_pocket.pdb")
    shell = select_restraint_atom_indices(
        pdb, mode="pocket_shell", peptide_chains=["Z"], receptor_chains=["A"], pocket_cutoff_angstrom=4.0
    )
    assert shell["mode"] == "pocket_shell"
    assert shell["restrained_count"] + len(shell["flexible_pocket_indices"]) == 5

    atoms = parse_pdb_atoms(pdb)
    ref = np.array([[a["x"], a["y"], a["z"]] for a in atoms], dtype=np.float64)
    shifted = ref.copy()
    shifted[5:, 0] += 1.5
    metrics = compute_md_persistence_metrics(
        pdb,
        [shifted, shifted],
        peptide_chains=["Z"],
        receptor_chains=["A"],
        reference_positions_angstrom=ref,
        contact_cutoff_angstrom=5.5,
        times_ns=[0.01, 0.02],
        temperatures_k=[300.0, 300.0],
        potential_energies_kj_mol=[-10.0, -10.0],
    )
    assert metrics["mean_ligand_pose_rmsd_angstrom"] > 1.0


def test_periodic_dcd_reporter_preserves_unwrapped_complex_coordinates(tmp_path: Path):
    """P2 regression: enforcePeriodicBox=False prevents periodic box splitting of receptor-ligand pairs."""
    openmm = pytest.importorskip("openmm")
    from openmm import app, unit
    import struct

    top = app.Topology()
    ch_a = top.addChain("A")
    res_a = top.addResidue("ALA", ch_a, "1")
    top.addAtom("CA", app.Element.getBySymbol("C"), res_a)
    ch_z = top.addChain("Z")
    res_z = top.addResidue("LIG", ch_z, "1")
    top.addAtom("C1", app.Element.getBySymbol("C"), res_z)
    box = (
        openmm.Vec3(3.0, 0.0, 0.0),
        openmm.Vec3(0.0, 3.0, 0.0),
        openmm.Vec3(0.0, 0.0, 3.0),
    ) * unit.nanometer
    top.setPeriodicBoxVectors(box)

    system = openmm.System()
    system.setDefaultPeriodicBoxVectors(*box)
    system.addParticle(12.0)
    system.addParticle(12.0)
    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.CutoffPeriodic)
    nb.setCutoffDistance(1.0 * unit.nanometer)
    nb.addParticle(0.0, 0.34, 0.0)
    nb.addParticle(0.0, 0.34, 0.0)
    system.addForce(nb)

    # Place receptor at x=2.9 nm and ligand at x=3.2 nm (0.3 nm apart, straddling the 3.0 nm box face!)
    positions = [openmm.Vec3(2.9, 1.5, 1.5), openmm.Vec3(3.2, 1.5, 1.5)] * unit.nanometer
    sys_xml = tmp_path / "sys.xml"
    top_pdb = tmp_path / "top.pdb"
    state_xml = tmp_path / "state.xml"
    sys_xml.write_text(openmm.XmlSerializer.serialize(system), encoding="utf-8")
    with top_pdb.open("w", encoding="utf-8") as fh:
        app.PDBFile.writeFile(top, positions, fh, keepIds=True)
    ctx = openmm.Context(system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(positions)
    ctx.setPeriodicBoxVectors(*box)
    state_xml.write_text(openmm.XmlSerializer.serialize(ctx.getState(getPositions=True, enforcePeriodicBox=False)), encoding="utf-8")
    del ctx

    proto = plan_integrator_and_protocol(timestep_fs=2.0, implicit_solvent=False)
    proto["segment_count"] = 1
    proto["segment_steps"] = 10
    proto["barostat_enabled"] = False
    proto["pressure_bar"] = None
    prod = run_segmented_production(
        sys_xml,
        top_pdb,
        state_xml,
        output_dir=tmp_path / "pbc_prod",
        protocol=proto,
        replica_id=1,
        random_seed=202601,
        platform_name="Reference",
        allow_reference=True,
    )
    assert prod["ok"] is True
    # Read first frame X coordinates from segment_001.dcd: atoms must remain ~3 A apart (NOT wrapped ~27 A apart!)
    dcd_path = Path(prod["segments"][0]["dcd"])
    with dcd_path.open("rb") as fh:
        assert struct.unpack("<i", fh.read(4))[0] == 84
        fh.seek(84 + 4, 1)
        t_len = struct.unpack("<i", fh.read(4))[0]
        fh.seek(t_len + 4, 1)
        fh.seek(12, 1)  # natoms block
        uc_len = struct.unpack("<i", fh.read(4))[0]
        fh.seek(uc_len + 4, 1)
        x_len = struct.unpack("<i", fh.read(4))[0]
        assert x_len == 8
        x0, x1 = struct.unpack("<2f", fh.read(8))
    assert abs(x1 - x0) < 10.0, f"Complex split across periodic box boundary: x0={x0}, x1={x1}"
