"""Regression test suite verifying all 4 items in the v0.3.1 -> v0.3.2 follow-up audit:
1. Packaged wheel skill parity (`25` mounted skills, `15` executable Heavy-CLI skills, real `peppilot_run_skill` execution outside repo tree);
2. Unified local LLM URL & API key resolution (`base_url=...` vs `PEPPILOT_LLM_BASE_URL=...`);
3. Cross-process persistence of scientific claims & evidence packets (`epistemic_state.json`) + strict JSON Schema validation for `replicate_id`;
4. Quickstart 3D macrocycle conformer geometry pass (`conformer_geometry_passed == True`) + unembedded 2D negative control rejection.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

from peppilot.agent.runtime import build_flexible_llm_client
from peppilot.cli import _doctor_report
from peppilot.mcp.server import PepPilotMCPServer

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_v032_01_isolated_dir_resolves_packaged_25_skills_and_executes_heavy_cli(tmp_path: Path):
    # Point repo_root to an empty temporary directory outside the git repository (simulating pure wheel install in `/tmp`)
    empty_outside_dir = tmp_path / "outside_repo_cwd"
    empty_outside_dir.mkdir()

    doc = _doctor_report(empty_outside_dir)
    assert doc["install_mode"] == "wheel_package"
    assert doc["agents_md_present"] is True
    assert doc["registered_domain_tools"] == 14
    # Ensure packaged `assets/skills` matches top-level `skills/` 1-to-1 dynamically
    top_skill_mds = sorted(p.relative_to(REPO_ROOT / "skills").as_posix() for p in (REPO_ROOT / "skills").rglob("SKILL.md"))
    pkg_skill_mds = sorted(
        p.relative_to(REPO_ROOT / "src" / "peppilot" / "assets" / "skills").as_posix()
        for p in (REPO_ROOT / "src" / "peppilot" / "assets" / "skills").rglob("SKILL.md")
    )
    expected_total = len(top_skill_mds)
    expected_exec = sum(
        1 for p in (REPO_ROOT / "skills").rglob("SKILL.md") if "entrypoint:" in p.read_text(encoding="utf-8")
    )
    assert top_skill_mds == pkg_skill_mds and expected_total >= 29
    assert doc["mounted_skills_total"] == expected_total
    assert doc["executable_heavy_cli_skills"] == expected_exec >= 19

    # Verify PepPilotMCPServer initialized outside repo mounts all packaged skills and executes Heavy-CLI cleanly
    srv = PepPilotMCPServer(repo_root=empty_outside_dir, workspace_dir=tmp_path / "wheel_mcp_ws")
    found = srv.call_tool("peppilot_search_skills", {"executable_only": True, "limit": 200})
    assert found["total_mounted"] == expected_total
    assert found["total_matched"] == expected_exec

    exec_out = srv.call_tool(
        "peppilot_run_skill",
        {
            "skill_id": "biln-helm-compiler",
            "stdin_json": {"notation": "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)", "pH": 7.4},
        },
    )
    assert exec_out["ok"] is True
    assert exec_out["result"]["rdkit_verified"] is True


def test_v032_02_local_llm_base_url_arg_and_env_select_identical_key_env(monkeypatch):
    # Simulate cloud keys present in user's shell while configuring a local endpoint
    monkeypatch.setenv("OPENAI_API_KEY", "sk-cloud-openai-should-not-be-selected")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-cloud-deepseek-should-not-be-selected")
    monkeypatch.setenv("HUOSHYAN_API_KEY", "sk-cloud-ark-should-not-be-selected")
    monkeypatch.delenv("PEPPILOT_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("PEPPILOT_LLM_API_KEY_ENV", raising=False)

    # Way A: Explicit `base_url` argument
    client_arg = build_flexible_llm_client(base_url="http://127.0.0.1:8000/v1", model="qwen3-32b")
    assert client_arg.config.base_url == "http://127.0.0.1:8000/v1"
    assert client_arg.config.api_key_env == "PEPPILOT_LOCAL_LLM_KEY"
    assert client_arg.config.provider_name == "local_openai_compatible"
    assert client_arg.fallback_configs == []

    # Way B: Via `PEPPILOT_LLM_BASE_URL` environment variable (without passing `base_url` argument)
    monkeypatch.setenv("PEPPILOT_LLM_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("PEPPILOT_LLM_MODEL", "qwen3-32b")
    client_env = build_flexible_llm_client()

    assert client_env.config.base_url == client_arg.config.base_url
    assert client_env.config.api_key_env == "PEPPILOT_LOCAL_LLM_KEY"
    assert client_env.config.provider_name == "local_openai_compatible"
    assert client_env.fallback_configs == []

    # Also test `localhost` and IPv6 `[::1]` via environment variable
    for local_u in ("http://localhost:11434/v1", "http://[::1]:8080/v1"):
        monkeypatch.setenv("PEPPILOT_LLM_BASE_URL", local_u)
        c_loc = build_flexible_llm_client()
        assert c_loc.config.api_key_env == "PEPPILOT_LOCAL_LLM_KEY"
        assert c_loc.config.provider_name == "local_openai_compatible"


def test_v032_03_epistemic_claims_and_evidence_persist_across_mcp_restart_and_schema_declares_replicate_id(tmp_path: Path):
    ws = tmp_path / "persistent_lab_ws"
    srv1 = PepPilotMCPServer(repo_root=REPO_ROOT, workspace_dir=ws)

    # 1. Verify strict MCP inputSchema declares `replicate_id`, `candidate_id`, `register_claim`, etc.
    epi_tool = next(t for t in srv1.tool_definitions() if t["name"] == "peppilot_epistemic_claim")
    props = epi_tool["inputSchema"]["properties"]
    assert "replicate_id" in props
    assert "candidate_id" in props
    assert "source_receipt_sha256" in props
    assert "register_claim" in props["action"]["enum"]

    # 2. Record 2 causal episodes, 1 scientific claim, and 2 distinct evidence replicates (`rep_1`, `rep_2`)
    srv1.call_tool("peppilot_causal_memory", {"action": "record_episode", "experience_id": "exp_1", "round_id": "r1", "outcome": 12.0})
    srv1.call_tool("peppilot_causal_memory", {"action": "record_episode", "experience_id": "exp_1", "round_id": "r2", "outcome": 16.0})
    srv1.call_tool("peppilot_epistemic_claim", {"action": "register", "claim_id": "C_lariat", "statement": "Cys7 lariat improves pocket contacts", "metric": "dscore"})
    srv1.call_tool(
        "peppilot_epistemic_claim",
        {"action": "ingest_evidence", "claim_id": "C_lariat", "round_id": "r1", "replicate_id": "rep_1", "metric": "dscore", "effect_value": 1.2},
    )
    srv1.call_tool(
        "peppilot_epistemic_claim",
        {"action": "ingest_evidence", "claim_id": "C_lariat", "round_id": "r2", "replicate_id": "rep_2", "metric": "dscore", "effect_value": 1.4},
    )

    pre_summary = srv1.call_tool("peppilot_epistemic_claim", {"action": "summary"})
    pre_m_support = pre_summary["claims"]["C_lariat"]["m_support"]
    assert len(pre_summary["claims"]) == 1
    assert pre_summary["total_evidence_packets"] == 2

    # 3. Restart a brand-new `PepPilotMCPServer` on the exact same `workspace_dir`
    srv2 = PepPilotMCPServer(repo_root=REPO_ROOT, workspace_dir=ws)
    post_mem = srv2.call_tool("peppilot_causal_memory", {"action": "summary"})
    post_epi = srv2.call_tool("peppilot_epistemic_claim", {"action": "summary"})

    assert post_mem["layer2_episodic"]["total_causal_tuples"] == 2
    assert len(post_epi["claims"]) == 1
    assert post_epi["total_evidence_packets"] == 2
    assert post_epi["claims"]["C_lariat"]["m_support"] == pre_m_support

    # 4. Replaying an already-persisted replicate after restart MUST STILL be caught as idempotent!
    raw_m_before_replay = srv2.epistemic.claims["C_lariat"].m_support
    replay_after_restart = srv2.call_tool(
        "peppilot_epistemic_claim",
        {"action": "ingest_evidence", "claim_id": "C_lariat", "round_id": "r1", "replicate_id": "rep_1", "metric": "dscore", "effect_value": 1.2},
    )
    assert replay_after_restart["status"] == "idempotent_replay_ignored"
    assert srv2.epistemic.claims["C_lariat"].m_support == raw_m_before_replay
    assert round(srv2.epistemic.claims["C_lariat"].m_support, 6) == pre_m_support


def test_v032_04_quickstart_pipeline_passes_3d_conformer_geometry_and_rejects_2d_control():
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "examples" / "quickstart_pipeline.py")],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert proc.returncode == 0, f"Quickstart failed: {proc.stderr}"
    payload = json.loads(proc.stdout)
    step3 = payload["step3_3d_lariat_macrocycle"]
    assert step3["conformer_geometry_passed"] is True
    assert step3["metrics_3d"]["min_nonbonded_angstrom"] >= 1.85
    assert step3["negative_control_2d_rejected_as"] == "missing_3d_coordinates"
