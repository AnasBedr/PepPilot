"""Comprehensive unit & real-RDKit integration test suite for PepPilot v0.2."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from peppilot.chemistry.notation import parse_notation
from peppilot.design.generators import (
    MonomerOptimizationEngine,
    TargetConditionedGenerator,
    score_macrocycle_developability,
)
from peppilot.infra.core.epistemic import (
    ClaimContract,
    EpistemicEngine,
    EvidenceObservation,
    EvidencePacket,
)
from peppilot.jobs.broker import Broker
from peppilot.jobs.catalog import catalog, source_files
from peppilot.jobs.contracts import artifact_reference, sha256
from peppilot.mcp.server import PepPilotMCPServer
from peppilot.validators.suite import (
    complex_interface_validator,
    conformer_geometry_validator,
    graph_validator,
    md_stability_validator,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_biln_helm_roundtrip_and_topologies():
    # 1. TBMB Bicyclic peptide (+5 sulfonium + Arg + Lys)
    bicyclic = parse_notation("ac-G-M-N-S-Q-W-R-S-M-K-V-Q-L-V-A-M-nh2@TBMB(2,9,16)", pH=7.4)
    assert bicyclic.topology_class == "crosslinked_bicyclic"
    assert bicyclic.total_charge == 5
    assert bicyclic.rdkit_verified is True

    helm_rt = parse_notation(bicyclic.canonical_helm, pH=7.4)
    assert helm_rt.canonical_biln == bicyclic.canonical_biln
    assert helm_rt.chemical_hash == bicyclic.chemical_hash
    assert helm_rt.isomeric_smiles == bicyclic.isomeric_smiles

    # 2. Head-to-tail cyclic peptide with D-amino acid, N-methylation & NNAA Aib
    macro = parse_notation("cyclo(G-A-V-dA-meL-Aib-F)", pH=7.4)
    assert macro.topology_class == "head_to_tail_cyclic"
    assert macro.total_charge == 0
    assert macro.rdkit_verified is True

    # 3. Disulfide cyclic peptide
    disulf = parse_notation("ac-C(1,3)-R-G-D-F-C(1,3)-nh2", pH=7.4)
    assert disulf.topology_class == "disulfide_cyclic"
    assert disulf.total_charge == 0
    assert disulf.rdkit_verified is True

    # 4. Proline N-methylation must be rejected deterministically
    with pytest.raises(ValueError):
        parse_notation("ac-G-meP-A-nh2")


def test_four_stage_scientific_validators(tmp_path: Path):
    ident = {"suite": "peppilot"}

    # Stage 1 & Stage 2: 3D conformer SDF
    mol = Chem.AddHs(Chem.MolFromSmiles("CC(=O)N[C@@H](C)C(=O)N[C@@H](CC(C)C)C(=O)N"))
    AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
    AllChem.MMFFOptimizeMolecule(mol)
    sdf_p = tmp_path / "good.sdf"
    w = Chem.SDWriter(str(sdf_p))
    w.write(mol)
    w.close()
    ref_sdf = artifact_reference(tmp_path, "good.sdf", job_id="j1", identity=ident)

    v_graph = graph_validator(
        {
            "candidates": {
                "c1": {
                    "artifact": "good.sdf",
                    "smiles": "CC(=O)N[C@@H](C)C(=O)N[C@@H](CC(C)C)C(=O)N",
                    "charge": 0,
                }
            }
        }
    )(tmp_path, [ref_sdf], ident)
    assert v_graph["passed_candidates"] == ["c1"]

    # Wrong stereochemistry (D-Ala instead of L-Ala) must FAIL graph_validator!
    v_graph_flip = graph_validator(
        {
            "candidates": {
                "c1": {
                    "artifact": "good.sdf",
                    "smiles": "CC(=O)N[C@H](C)C(=O)N[C@@H](CC(C)C)C(=O)N",
                    "charge": 0,
                }
            }
        }
    )(tmp_path, [ref_sdf], ident)
    assert v_graph_flip["passed_candidates"] == []
    assert len(v_graph_flip["failed_candidates"]) == 1

    v_geom = conformer_geometry_validator({"candidates": {"c1": {"artifact": "good.sdf"}}})(tmp_path, [ref_sdf], ident)
    assert v_geom["passed_candidates"] == ["c1"]

    # Stage 3: Complex interface validator (pass + steric clash failure)
    pdb_ok = "\n".join(
        [
            "ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N",
            "ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 20.00           C",
            "ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 20.00           C",
            "ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00 20.00           O",
            "HETATM    5  N   LIG B   1       0.200   2.900   2.200  1.00 20.00           N",
            "HETATM    6  CA  LIG B   1       1.500   3.200   2.500  1.00 20.00           C",
            "HETATM    7  O   LIG B   1       2.400   2.500   2.800  1.00 20.00           O",
        ]
    )
    (tmp_path / "ok_cpx.pdb").write_text(pdb_ok + "\n")
    ref_ok = artifact_reference(tmp_path, "ok_cpx.pdb", job_id="j1", identity=ident)
    res_ok = complex_interface_validator({"min_heavy_atom_contacts": 4, "candidates": {"c1": {"complex_pdb": "ok_cpx.pdb"}}})(
        tmp_path, [ref_ok], ident
    )
    assert res_ok["passed_candidates"] == ["c1"]

    pdb_clash = pdb_ok.replace("0.200   2.900   2.200", "0.100   0.100   0.100")
    (tmp_path / "clash_cpx.pdb").write_text(pdb_clash + "\n")
    ref_cl = artifact_reference(tmp_path, "clash_cpx.pdb", job_id="j1", identity=ident)
    res_cl = complex_interface_validator({"min_heavy_atom_contacts": 4, "candidates": {"c1": {"complex_pdb": "clash_cpx.pdb"}}})(
        tmp_path, [ref_cl], ident
    )
    assert res_cl["passed_candidates"] == []

    # Stage 4: Multi-replica MD stability validator
    for r in (1, 2, 3):
        segs = [
            {
                "time_ns": float(t),
                "temperature_k": 300.0 + 0.15 * r,
                "potential_energy_kj_mol": -145000.0,
                "receptor_rmsd_angstrom": 1.4,
                "ligand_pose_rmsd_angstrom": 1.7 + 0.01 * t,
            }
            for t in range(8)
        ]
        (tmp_path / f"rep{r}.json").write_text(json.dumps({"segments": segs}))
    md_refs = [artifact_reference(tmp_path, f"rep{r}.json", job_id="j1", identity=ident) for r in (1, 2, 3)]
    v_md = md_stability_validator({"candidates": {"c1": {"replica_summaries": ["rep1.json", "rep2.json", "rep3.json"]}}})(
        tmp_path, md_refs, ident
    )
    assert v_md["passed_candidates"] == ["c1"]


def test_two_tier_broker_exploratory_and_security_guards(tmp_path: Path):
    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    (in_dir / "seed.txt").write_text("seed\n")
    src_hashes = {rel: sha256(REPO_ROOT / rel) for rel in source_files(REPO_ROOT)}
    budget = {"seconds": 30, "cpu_seconds": 15, "memory_bytes": 2048 * 1024**2, "output_bytes": 16 * 1024**2, "cpus": 1}

    reg = {
        "input_root": str(in_dir),
        "inputs": {"seed": {"path": "seed.txt", "sha256": sha256(in_dir / "seed.txt")}},
        "profiles": {
            "explore_topo": {
                "tier": "exploratory_template",
                "method": "build_crosslinked_peptide_topology",
                "approved": True,
                "review_id": "exp-01",
                "purpose": "exploratory_design",
                "inputs": ["seed"],
                "identity": {"wf": "peppilot"},
                "interpreter": {"path": sys.executable, "sha256": sha256(sys.executable)},
                "source_root": str(REPO_ROOT),
                "source_hashes": src_hashes,
                "auto_graph_validator": {"artifact": "output/topology.sdf"},
                "parameter_slots": {
                    "notation": {"type": "peptide_notation", "required": True},
                    "pH": {"type": "number", "min": 1.0, "max": 12.0, "default": 7.4},
                },
                "arguments": {"chemical_spec_json": "$compiled_chemical_spec", "output_dir": "$output"},
                "resource_caps": budget,
            },
            "frozen_canary": {
                "tier": "production_qualified",
                "method": "engineering_canary",
                "approved": True,
                "review_id": "frozen-01",
                "purpose": "engineering_only",
                "inputs": ["seed"],
                "identity": {"wf": "canary"},
                "resource_caps": budget,
            },
        },
    }
    reg_p = tmp_path / "registry.json"
    reg_p.write_text(json.dumps(reg))
    broker = Broker(tmp_path / "jobs", reg_p)

    # Disallow slot injection on production_qualified frozen profiles
    with pytest.raises(ValueError, match="blocked_slot_values_not_allowed_on_frozen_profile"):
        broker.submit(
            profile="frozen_canary",
            input_refs=["seed"],
            idempotency_key="bad-slot",
            resources=budget,
            slot_values={"notation": "G-A-V"},
        )

    # Disallow path traversal in notation slot
    with pytest.raises(ValueError, match="invalid_notation"):
        broker.submit(
            profile="explore_topo",
            input_refs=["seed"],
            idempotency_key="bad-trav",
            resources=budget,
            slot_values={"notation": "../../etc/passwd"},
        )

    # Valid exploratory TBMB topology build + automatic independent graph/1.0 validation
    sub = broker.submit(
        profile="explore_topo",
        input_refs=["seed"],
        idempotency_key="good-biln",
        resources=budget,
        slot_values={"notation": "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)", "pH": 7.4},
    )
    jid = sub["job_id"]
    for _ in range(150):
        if broker.status(jid)["status"] not in {"queued", "running"}:
            break
        time.sleep(0.1)
    res = broker.collect(jid)
    assert res["execution_status"] == "ok"
    assert res["artifact_validation_status"] == "passed"
    assert res["scientific_validation_status"] == "passed"
    assert res["deliverable"] is True


def test_monomer_optimizer_boltzgen_and_epistemic_atms(tmp_path: Path):
    eng = MonomerOptimizationEngine()
    parent = "ac-G-M-N-S-Q-W-R-S-M-K-V-Q-L-V-A-M-nh2@TBMB(2,9,16)"
    mods = eng.enumerate_medicinal_modifications(parent, max_candidates=45)
    assert mods["locked_positions"] == [2, 9, 16]
    assert mods["candidate_count"] == 45

    batch = eng.propose_surrogate_pareto_batch(
        parent_notation=parent,
        history_records=[
            {"candidate_id": "wt", "notation": parent, "objectives": {"pKd": 5.5, "pampa": -6.3}},
            {
                "candidate_id": "c1",
                "notation": mods["candidates"][0]["canonical_biln"],
                "objectives": {"pKd": 4.0, "pampa": -5.6},
                "censoring": {"pKd": "left"},
            },
        ],
        objectives=[{"name": "pKd", "direction": "maximize"}, {"name": "pampa", "direction": "maximize"}],
        batch_size=5,
    )
    assert batch["batch_size"] == 5

    cif = tmp_path / "receptor.cif"
    cif.write_text("data_test\n#\n")
    gen = TargetConditionedGenerator()
    spec = gen.build_boltzgen_spec(
        target_structure_path=cif,
        target_chains=["A"],
        hotspot_residues={"A": [31, 35, 72]},
        modality="cyclic",
        output_dir=tmp_path / "boltzgen",
    )
    assert Path(spec["spec_yaml_path"]).is_file()

    # Epistemic claim + ATMS rollback
    epi = EpistemicEngine()
    epi.register_claim(ClaimContract(claim_id="C1", statement="meL boosts PAMPA", metric="dpampa", alt_effect_size=0.5))
    epi.ingest_evidence(
        EvidencePacket(
            evidence_id="ev1",
            source_receipt_sha256="a" * 64,
            observations=[EvidenceObservation(candidate_id="x1", metric="dpampa", value=0.9)],
            assumptions={"round_1_clean"},
        )
    )
    assert epi.claims["C1"].m_support > 1.0
    rb = epi.invalidate_assumption("round_1_clean", reason="plate_contaminated")
    assert rb["quarantined_evidence_ids"] == ["ev1"]
    assert epi.claims["C1"].m_support == 1.0


def test_mcp_server_jsonrpc_surface():
    srv = PepPilotMCPServer(repo_root=REPO_ROOT)
    init = srv.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}})
    assert init["result"]["protocolVersion"] == "2025-11-25"
    tlist = srv.handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert len(tlist["result"]["tools"]) == 29
    cat_call = srv.handle_rpc({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "peppilot_catalog_domain_tools", "arguments": {}}})
    assert cat_call["result"]["isError"] is False
    assert cat_call["result"]["structuredContent"]["tool_count"] == 14
    db_call = srv.handle_rpc({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "peppilot_list_public_dbs", "arguments": {}}})
    assert db_call["result"]["isError"] is False
    assert db_call["result"]["structuredContent"]["database_count"] == 12
    sk_call = srv.handle_rpc({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "peppilot_run_skill", "arguments": {"skill_id": "biln-helm-compiler", "cli_args": ["--describe"]}}})
    assert sk_call["result"]["isError"] is False
    assert sk_call["result"]["structuredContent"]["ok"] is True


def test_open_source_ecosystem_integrations_and_all_heavy_cli_skills():
    from peppilot.ecosystem import (
        build_pepinvent_chuckles_query,
        build_rosetta_kic_and_bindcraft_protocols,
        recommend_synthesis_and_assembly_conditions,
        reverse_decompose_cyclic_smiles,
        run_mcts_macrocycle_optimization,
        search_pypept_monomers,
    )

    # 1. pyPept 322-monomer catalog + PepINVENT CHUCKLES builder
    mon = search_pypept_monomers("meA", limit=10)
    assert mon["total_registered_monomers"] >= 300
    assert mon["matched_count"] >= 1

    chk = build_pepinvent_chuckles_query(
        "cyclo(G-dA-meL-V-P-F)",
        mask_positions=[2, 4],
        cyclization="head_to_tail",
        num_samples=50,
    )
    assert "?" in chk["pepinvent_source_mol"]
    assert chk["masked_positions"] == [2, 4]

    # 2. Reverse cyclic/modified peptide SMILES decomposition (`dfwlab/cyclicpeptide` + RDKit)
    comp = parse_notation("cyclo(G-dA-meL-V-P-F)")
    rev = reverse_decompose_cyclic_smiles(comp.isomeric_smiles)
    assert rev["is_macrocyclic"] is True
    assert max(rev["macrocycle_ring_sizes"]) >= 15
    assert rev["detected_n_methyl_amides"] >= 1

    # 3. Multi-step MCTS-UCT macrocycle optimizer (`MacromNex/highplay_mcp` inspired)
    mcts = run_mcts_macrocycle_optimization(
        "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)",
        max_depth=2,
        iterations=18,
        top_k=3,
    )
    assert mcts["locked_anchors"] == [2, 5, 8]
    assert len(mcts["top_combinatorial_candidates"]) >= 1

    # 4. SPPS route planner & MIT `peptide-agent` experimental corpus RAG
    spps = recommend_synthesis_and_assembly_conditions(
        "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)",
        top_k_literature=3,
    )
    assert "TBMB" in spps["spps_synthesis_plan"]["cyclization_or_crosslinking_route"]
    assert len(spps["retrieved_literature_precedents"]) == 3

    # 5. Rosetta GenKIC XML & BindCraft JSON protocol builders
    ros = build_rosetta_kic_and_bindcraft_protocols(mode="rosetta_kic", cyclic_closure=True)
    assert "<PeptideCyclizeMover" in ros["rosettascripts_xml"]
    bc = build_rosetta_kic_and_bindcraft_protocols(
        mode="bindcraft_peptide",
        hotspot_residues=[31, 35, 72],
        peptide_length_range=(8, 14),
    )
    assert bc["target_settings_json"]["peptide_mode"] is True

    # 6. Verify all 12 executable Heavy-CLI skills support `--describe` cleanly
    srv = PepPilotMCPServer(repo_root=REPO_ROOT)
    heavy_skills = [s for s in srv.skills.list_skills() if s.get("entrypoint")]
    expected_exec = sum(1 for p in (REPO_ROOT / "skills").rglob("SKILL.md") if "entrypoint:" in p.read_text(encoding="utf-8"))
    assert len(heavy_skills) == expected_exec >= 19
    for sk in heavy_skills:
        res = srv.handle_rpc(
            {
                "jsonrpc": "2.0",
                "id": 99,
                "method": "tools/call",
                "params": {"name": "peppilot_run_skill", "arguments": {"skill_id": sk["id"], "cli_args": ["--describe"]}},
            }
        )
        assert res["result"]["isError"] is False, f"Skill {sk['id']} failed --describe: {res}"
        assert res["result"]["structuredContent"]["ok"] is True, f"Skill {sk['id']} non-ok: {res}"

    # 7. Verify native 3D thioether/lariat/D-AA/N-Me macrocycle builder & physiological pH charge protonation
    from peppilot.design.pocket_docking import build_thioether_macrocycle_mol, protonate_physiological_pH

    mol_lar, biln_lar, c_pos = build_thioether_macrocycle_mol("Q-dF-N-R-I-meW-C-E-L")
    assert c_pos == 7  # Internal Cys7 lariat preserved (not stripped to C-terminus!)
    assert "dF" in biln_lar and "meW" in biln_lar
    prot_mol = protonate_physiological_pH(Chem.RemoveHs(mol_lar))
    # Arg (+1) and Glu (-1) + C-term (-1) ionized properly at physiological pH
    charges = [a.GetFormalCharge() for a in prot_mol.GetAtoms() if a.GetFormalCharge() != 0]
    assert 1 in charges and -1 in charges


def test_standalone_python_agent_with_mock_llm(tmp_path: Path):
    from peppilot.agent.runtime import PepPilotAgent

    class MockOpenAICompatibleLLM:
        def __init__(self):
            self.turn = 0

        def complete(self, messages, tools=None, tool_choice="auto"):
            self.turn += 1
            if self.turn == 1:
                return {
                    "provider": "mock_local_vllm_qwen3",
                    "model": "Qwen3-32B",
                    "content": "Compiling peptide via BILN compiler...",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "name": "peppilot_compile_notation",
                            "arguments_raw": '{"notation": "cyclo(G-dA-meL-V-P-Aib-F)"}',
                            "arguments": {"notation": "cyclo(G-dA-meL-V-P-Aib-F)"},
                        }
                    ],
                }
            return {
                "provider": "mock_local_vllm_qwen3",
                "model": "Qwen3-32B",
                "content": "Verified cyclic peptide chemical_hash compiled cleanly.",
                "tool_calls": [],
            }

    agent = PepPilotAgent(llm_client=MockOpenAICompatibleLLM(), work_dir=tmp_path / "agent_run", repo_root=REPO_ROOT)
    out = agent.run("Compile cyclo(G-dA-meL-V-P-Aib-F)")
    assert out["status"] == "completed"
    assert out["tool_calls_count"] == 1
    assert out["lineage_verified"] is True

