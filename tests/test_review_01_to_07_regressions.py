"""Comprehensive regression test suite verifying all 7 items in PepPilot-v0.3.0-Review.md."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from peppilot.agent.runtime import PepPilotAgent, build_flexible_llm_client
from peppilot.chemistry.notation import compile_helm, parse_notation
from peppilot.infra.core.lineage import LineageGraph
from peppilot.jobs.broker import Broker
from peppilot.jobs.contracts import artifact_reference, sha256
from peppilot.mcp.server import PepPilotMCPServer
from peppilot.validators.suite import md_stability_validator

REPO_ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------------------
# Review 01: Local LLM privacy (zero silent cloud fallback on timeout/unreachable)
# ------------------------------------------------------------------------------
def test_01_local_llm_never_falls_back_to_cloud_on_failure(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-simulated-cloud-secret-1")
    monkeypatch.setenv("HUOSHYAN_API_KEY", "sk-simulated-cloud-secret-2")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-simulated-cloud-secret-3")

    client = build_flexible_llm_client(
        base_url="http://127.0.0.1:18999/v1",
        model="Qwen/Qwen3-32B-Local",
    )
    assert client.fallback_configs == [], "Local endpoint must have ZERO cloud fallbacks by default!"

    attempted_urls: list[str] = []

    def _fake_complete_single(cfg, messages, *, tools=None, tool_choice=None, extra=None):
        attempted_urls.append(cfg.base_url)
        raise TimeoutError("Simulated local vLLM timeout")

    monkeypatch.setattr(client, "_complete_single", _fake_complete_single)
    with pytest.raises(RuntimeError):
        client.complete([{"role": "user", "content": "Proprietary macrocycle sequence"}])

    assert attempted_urls == ["http://127.0.0.1:18999/v1"]


# ------------------------------------------------------------------------------
# Review 02: Submit A -> Idempotent A -> Submit B -> Restart -> Backtrack A & B
# ------------------------------------------------------------------------------
def test_02_second_job_submission_restart_and_lineage_backtrack(tmp_path: Path, monkeypatch):
    in_dir = tmp_path / "inputs"
    in_dir.mkdir()
    seed = in_dir / "seed.txt"
    seed.write_text("macrocycle_input_v1", encoding="utf-8")
    budget = {"seconds": 5, "cpu_seconds": 4, "memory_bytes": 256 * 1024**2, "output_bytes": 2 * 1024**2, "cpus": 1}
    reg_path = tmp_path / "registry.json"
    reg_path.write_text(
        json.dumps(
            {
                "input_root": str(in_dir),
                "inputs": {"seed": {"path": "seed.txt", "sha256": sha256(seed)}},
                "profiles": {
                    "canary": {
                        "method": "engineering_canary",
                        "approved": True,
                        "review_id": "rev-02",
                        "inputs": ["seed"],
                        "identity": {"chemical": "synthetic"},
                        "resource_caps": budget,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    jobs_root = tmp_path / "jobs"
    monkeypatch.setattr(Broker, "_dispatch", lambda self, folder: None)

    broker1 = Broker(jobs_root, reg_path)
    sub_a1 = broker1.submit(profile="canary", input_refs=["seed"], idempotency_key="job-key-A", resources=budget)
    sub_a2 = broker1.submit(profile="canary", input_refs=["seed"], idempotency_key="job-key-A", resources=budget)
    assert sub_a1["job_id"] == sub_a2["job_id"]

    # Second distinct job submission previously crashed with AttributeError on LineageGraph.load!
    sub_b = broker1.submit(profile="canary", input_refs=["seed"], idempotency_key="job-key-B", resources=budget)
    assert sub_b["job_id"] != sub_a1["job_id"]

    # Simulate process restart: reload lineage & backtrack via fresh PepPilotMCPServer
    loaded_lg = LineageGraph.load(jobs_root / "lineage.json")
    integrity = loaded_lg.verify_integrity(require_nonempty=True)
    assert integrity["verified"] is True and integrity["acyclic"] is True

    srv = PepPilotMCPServer(repo_root=REPO_ROOT, workspace_dir=tmp_path / "mcp_ws")
    for jid in (sub_a1["job_id"], sub_b["job_id"]):
        bt = srv.call_tool("peppilot_backtrack_lineage", {"work_dir": str(jobs_root), "node_id": f"job:{jid}"})
        assert bt["lineage_integrity"]["verified"] is True
        assert any(n["node_id"] == f"job:{jid}" and n["parents"] for n in bt["provenance_chain"])

    # Reconcile SQLite rows == Journal events == Job folders
    with broker1.connect() as db:
        db_ids = {r[0] for r in db.execute("SELECT id FROM jobs").fetchall()}
    assert db_ids == {sub_a1["job_id"], sub_b["job_id"]}
    assert len(broker1.journal.events) == 2


# ------------------------------------------------------------------------------
# Review 03: Reject duplicate MD replica paths/hashes & idempotent evidence replay
# ------------------------------------------------------------------------------
def test_03_duplicate_md_replica_rejected_and_evidence_replay_idempotent(tmp_path: Path):
    md_csv = "time_ns,temperature_k,potential_energy_kj_mol,receptor_rmsd_angstrom,ligand_pose_rmsd_angstrom\n0.0,300.1,-50000,1.2,1.5\n2.0,299.8,-50010,1.4,1.6\n"
    (tmp_path / "rep1.csv").write_text(md_csv, encoding="utf-8")
    (tmp_path / "rep1_copy.csv").write_text(md_csv, encoding="utf-8")  # Identical content SHA-256!
    (tmp_path / "rep2_distinct.csv").write_text(md_csv.replace("1.6", "1.7"), encoding="utf-8")

    ident = {"md": "test"}
    ref1 = artifact_reference(tmp_path, "rep1.csv", job_id="j_md", identity=ident)
    ref_copy = artifact_reference(tmp_path, "rep1_copy.csv", job_id="j_md", identity=ident)
    ref2 = artifact_reference(tmp_path, "rep2_distinct.csv", job_id="j_md", identity=ident)

    # Case A: Same relative path repeated twice -> MUST FAIL
    v_dup_path = md_stability_validator(
        {"min_passing_replicas": 2, "candidates": {"c1": {"replica_summaries": ["rep1.csv", "rep1.csv"]}}}
    )(tmp_path, [ref1], ident)
    assert v_dup_path["passed_candidates"] == []

    # Case B: Different path but identical file SHA-256 -> MUST FAIL
    v_dup_sha = md_stability_validator(
        {"min_passing_replicas": 2, "candidates": {"c1": {"replica_summaries": ["rep1.csv", "rep1_copy.csv"]}}}
    )(tmp_path, [ref1, ref_copy], ident)
    assert v_dup_sha["passed_candidates"] == []

    # Case C: Two genuinely distinct replica trajectories -> PASSES
    v_ok = md_stability_validator(
        {"min_passing_replicas": 2, "candidates": {"c1": {"replica_summaries": ["rep1.csv", "rep2_distinct.csv"]}}}
    )(tmp_path, [ref1, ref2], ident)
    assert v_ok["passed_candidates"] == ["c1"]

    # Case D: Idempotent MCP `ingest_evidence` replay vs independent replicate with equal value
    srv = PepPilotMCPServer(repo_root=REPO_ROOT, workspace_dir=tmp_path / "epi_ws")
    srv.call_tool("peppilot_epistemic_claim", {"action": "register_claim", "claim_id": "C_perm", "statement": "N-Me increases PAMPA", "metric": "dpampa"})

    req = {"action": "ingest_evidence", "claim_id": "C_perm", "round_id": "r1", "metric": "dpampa", "effect_value": 1.1}
    srv.call_tool("peppilot_epistemic_claim", req)
    m_after_first = srv.epistemic.claims["C_perm"].m_support
    assert m_after_first > 1.0

    # Exact retry replay -> must NOT change cumulative m_support!
    replay_out = srv.call_tool("peppilot_epistemic_claim", req)
    assert replay_out["status"] == "idempotent_replay_ignored"
    assert srv.epistemic.claims["C_perm"].m_support == m_after_first

    # Independent biological replicate (`replicate_id="rep_2"`) happening to measure the same 1.1 -> MUST update!
    srv.call_tool("peppilot_epistemic_claim", {**req, "replicate_id": "rep_2"})
    assert srv.epistemic.claims["C_perm"].m_support > m_after_first


# ------------------------------------------------------------------------------
# Review 04: All 16 selected sequences in public scorecard compile & roundtrip BILN <-> HELM losslessly!
# ------------------------------------------------------------------------------
def test_04_all_16_scorecard_clac_thioether_sequences_compile_and_roundtrip():
    scorecard_path = REPO_ROOT / "examples" / "results" / "anewdesignbench_peptide_ablation.json"
    data = json.loads(scorecard_path.read_text(encoding="utf-8"))

    selected_sequences: list[str] = []
    for model in data["models"]:
        for task in model["tasks"]:
            selected_sequences.append(task["arm3_best_of_4_same_3d_pose_opt"]["sequence"])
            selected_sequences.append(task["arm4_peppilot_closed_loop_agent"]["sequence"])

    assert len(selected_sequences) == 16
    srv = PepPilotMCPServer(repo_root=REPO_ROOT)

    for seq in selected_sequences:
        # 1. Compile via MCP `peppilot_compile_notation`
        mcp_out = srv.call_tool("peppilot_compile_notation", {"notation": seq, "pH": 7.4})
        assert mcp_out["rdkit_verified"] is True, f"Failed RDKit compile for scorecard sequence: {seq}"

        # 2. Roundtrip via HELM -> CompiledPeptide -> canonical BILN -> CompiledPeptide
        c1 = parse_notation(seq, pH=7.4, verify_rdkit=True)
        c_from_helm = compile_helm(c1.canonical_helm, pH=7.4, verify_rdkit=True)
        c_from_biln = parse_notation(c1.canonical_biln, pH=7.4, verify_rdkit=True)

        assert c1.isomeric_smiles == c_from_helm.isomeric_smiles == c_from_biln.isomeric_smiles
        assert c1.total_charge == c_from_helm.total_charge == c_from_biln.total_charge
        assert c1.chemical_hash == c_from_helm.chemical_hash == c_from_biln.chemical_hash


# ------------------------------------------------------------------------------
# Review 05: Unmounted databases return `status="unmounted"` and 0 hits (never fake demo hits!)
# ------------------------------------------------------------------------------
def test_05_unmounted_databases_return_zero_hits_and_honest_catalog(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("PEPPILOT_DBAASP_DIR", str(tmp_path / "nonexistent_dbaasp"))
    monkeypatch.setenv("PEPPILOT_CYCPEPTMPDB_CSV", str(tmp_path / "nonexistent_cycpept.csv"))

    srv = PepPilotMCPServer(repo_root=REPO_ROOT, workspace_dir=tmp_path / "db_ws")
    db_list = srv.call_tool("peppilot_list_public_dbs", {})
    assert db_list["database_count"] == 12
    assert db_list["live_queryable_count"] == 3

    dbaasp_res = srv.call_tool("peppilot_query_public_db", {"database": "dbaasp", "query": "IMPOSSIBLE_MOTIF_ZZZ", "max_length": 1})
    assert dbaasp_res["status"] == "unmounted"
    assert dbaasp_res["matched_count"] == 0
    assert dbaasp_res["records"] == []

    cyc_res = srv.call_tool("peppilot_query_public_db", {"database": "cycpeptmpdb", "query": "IMPOSSIBLE_MOTIF_ZZZ", "max_length": 1})
    assert cyc_res["status"] == "unmounted"
    assert cyc_res["matched_count"] == 0
    assert cyc_res["records"] == []


# ------------------------------------------------------------------------------
# Review 06: Causal memory persistence, unrecorded propensity=None, and Agent failure status
# ------------------------------------------------------------------------------
def test_06_causal_memory_persistence_and_agent_terminal_failure_status(tmp_path: Path):
    ws = tmp_path / "mem_persist_ws"
    srv1 = PepPilotMCPServer(repo_root=REPO_ROOT, workspace_dir=ws)
    rec = srv1.call_tool(
        "peppilot_causal_memory",
        {"action": "record_episode", "experience_id": "exp_lariat", "round_id": "r3", "treated": True, "outcome": 18.0},
    )
    assert rec["round_index"] == 3
    assert rec["logged_propensity"] is None  # Never fabricates 0.5 when propensity was not logged!

    # Restart a brand-new server instance pointing at the same workspace -> persisted tuple reloads!
    srv2 = PepPilotMCPServer(repo_root=REPO_ROOT, workspace_dir=ws)
    assert srv2.memory.summary()["layer2_episodic"]["total_causal_tuples"] == 1
    assert srv2.memory.causal_engine.tuples[0].round_index == 3
    assert srv2.memory.causal_engine.tuples[0].logged_propensity is None

    # Agent calling a nonexistent tool on its final turn with empty answer MUST NOT report `completed`!
    class FailingToolMockLLM:
        def complete(self, messages, tools=None, tool_choice="auto"):
            return {
                "provider": "mock",
                "model": "mock",
                "content": "",
                "tool_calls": [{"id": "bad_1", "name": "nonexistent_ghost_tool", "arguments_raw": "{}", "arguments": {}}],
            }

    agent = PepPilotAgent(llm_client=FailingToolMockLLM(), work_dir=tmp_path / "fail_agent", repo_root=REPO_ROOT, max_steps=1)
    out = agent.run("Trigger nonexistent tool")
    assert out["status"] == "failed_tool_error"
    assert out["tool_calls_failed"] == 1
    assert out["lineage_dag_valid"] is True


# ------------------------------------------------------------------------------
# Review 07: Unreadable directory PermissionError resilience & RDKit-absent minimal boot
# ------------------------------------------------------------------------------
def test_07_permission_denied_path_resilience_and_minimal_no_rdkit_boot(tmp_path: Path, monkeypatch):
    locked_dir = tmp_path / "locked_root_like_dir"
    locked_dir.mkdir()
    (locked_dir / "secret.csv").write_text("id,helm\n", encoding="utf-8")
    locked_dir.chmod(0o000)
    try:
        monkeypatch.setenv("PEPPILOT_CYCPEPTMPDB_CSV", str(locked_dir / "secret.csv"))
        srv = PepPilotMCPServer(repo_root=REPO_ROOT, workspace_dir=tmp_path / "perm_ws")
        res = srv.handle_rpc({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "peppilot_list_public_dbs", "arguments": {}}})
        assert res["result"]["isError"] is False
    finally:
        locked_dir.chmod(0o700)

    # Subprocess blocking `rdkit`, `prolif`, and `MDAnalysis` completely -> `peppilot doctor` & MCP `tools/list` still boot cleanly!
    no_rdkit_script = """
import importlib.abc, json, sys
class BlockHeavy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] in {'rdkit', 'prolif', 'MDAnalysis', 'openmm', 'boltz'}:
            raise ModuleNotFoundError(f'Blocked optional dependency: {fullname}')
        return None
sys.meta_path.insert(0, BlockHeavy())

import peppilot
from peppilot.cli import _doctor_report
from peppilot.mcp.server import PepPilotMCPServer
from pathlib import Path

rep = _doctor_report(Path.cwd())
assert rep['packages']['rdkit'] is None
assert rep['registered_domain_tools'] == 14
srv = PepPilotMCPServer(repo_root=Path.cwd())
tools = srv.handle_rpc({'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list'})['result']['tools']
assert len(tools) == 25
comp_no_rd = peppilot.parse_notation('cyclo(G-dA-meL-V-P-F)', verify_rdkit=False)
assert comp_no_rd.rdkit_verified is False and comp_no_rd.length == 6
print('MINIMAL_NO_RDKIT_BOOT_OK')
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run([sys.executable, "-c", no_rdkit_script], cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0, f"No-RDKit minimal boot failed: {proc.stderr}"
    assert "MINIMAL_NO_RDKIT_BOOT_OK" in proc.stdout
