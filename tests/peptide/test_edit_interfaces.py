"""Single-edit CLI, MCP, bundled skill, and agent behavior. No external data."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from peppilot.agent.runtime import PepPilotAgent, _tool_text
from peppilot.cli import main
from peppilot.design.edit_inputs import _ENUM_FIELDS, _RANK_FIELDS
from peppilot.design.generators import MonomerOptimizationEngine
from peppilot.mcp.server import PepPilotMCPServer

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path("skills/native/pareto-lead-optimization/scripts/run.py")
ENUM = "peppilot_enumerate_modifications"
RANK = "peppilot_propose_pareto_batch"
RING = "cyclo(F-L-G-A-L-F)"
LINEAR = "ac-A-G-L-F-nh2"
SCORE = [{"metric": "test_score"}]


def rpc(server, tool, **arguments):
    msg = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool, "arguments": arguments},
    }
    return server.handle_rpc(msg)["result"]


def skill(args):
    proc = subprocess.run(
        [sys.executable, str(ROOT / SCRIPT)],
        input=json.dumps(args),
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )
    return json.loads(proc.stdout)


def test_shared_schema_and_minimal_skill_description(tmp_path):
    assert (ROOT / SCRIPT).read_bytes() == (ROOT / "src/peppilot/assets" / SCRIPT).read_bytes()
    # No site packages, including RDKit or NumPy, are needed to inspect the tool.
    desc = json.loads(
        subprocess.check_output(
            [sys.executable, "-S", str(ROOT / SCRIPT), "--describe"],
            cwd=tmp_path,
            text=True,
            timeout=30,
        )
    )
    schemas = {
        t["name"]: t["inputSchema"]["properties"]
        for t in PepPilotMCPServer(workspace_dir=tmp_path).tool_definitions()
    }
    assert set(schemas[ENUM]) == _ENUM_FIELDS
    assert set(schemas[RANK]) == _RANK_FIELDS
    assert desc["scan_modes"] == schemas[ENUM]["scan_mode"]["enum"]
    assert desc["feature_modes"] == schemas[RANK]["feature_mode"]["enum"]
    assert {"residue_pairs", "morgan3"} <= set(desc["feature_modes"])
    for tool in (ENUM, RANK):
        assert schemas[tool]["edit_types"]["items"]["enum"] == desc["edit_types"]
        assert {"max_candidates", "canonical_subset", "nnaa_subset"} <= schemas[tool].keys()


@pytest.mark.parametrize("feature_mode", ["residue_pairs", "morgan3", "legacy"])
def test_single_edit_abstention_on_all_interfaces(tmp_path, capsys, feature_mode):
    pytest.importorskip("rdkit")
    req = {
        "parent_notation": LINEAR,
        "objectives": SCORE,
        "feature_mode": feature_mode,
        "edit_types": ["d_inversion", "nnaa"],
        "nnaa_subset": ["Nle", "Aib"],
        "fixed_positions": [3],
        "max_candidates": 3,
        "batch_size": 2,
    }
    expected = MonomerOptimizationEngine().propose_surrogate_pareto_batch(history_records=[], **req)
    assert expected["status"] == "no_observations" and not expected["proposed_candidates"]
    assert len(expected["unranked_candidates"]) == 3
    server = PepPilotMCPServer(workspace_dir=tmp_path)
    response = rpc(server, RANK, **req)
    assert not response["isError"] and response["structuredContent"] == expected
    assert skill(req) == expected
    hist = tmp_path / "observations.json"
    hist.write_text(json.dumps({"history": [], "objectives": SCORE}), encoding="utf-8")
    assert (
        main(
            [
                "optimize",
                LINEAR,
                "--history-json",
                str(hist),
                "--feature-mode",
                feature_mode,
                "--edit-types",
                "d_inversion",
                "nnaa",
                "--nnaa-subset",
                "Nle",
                "Aib",
                "--fixed-positions",
                "3",
                "--max-candidates",
                "3",
                "--batch-size",
                "2",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == expected


def test_single_edit_enumeration_parity(tmp_path, capsys):
    pytest.importorskip("rdkit")
    req = {
        "parent_notation": RING,
        "scan_mode": "single_edit",
        "edit_types": ["canonical"],
        "canonical_subset": "AF",
        "fixed_positions": [2, 3],
        "max_candidates": 2,
    }
    expected = MonomerOptimizationEngine().enumerate_medicinal_modifications(**req)
    assert expected["candidate_count"] == 2 and expected["truncated"]
    server = PepPilotMCPServer(workspace_dir=tmp_path)
    assert rpc(server, ENUM, **req)["structuredContent"] == expected
    assert skill(req) == expected
    assert (
        main(
            [
                "optimize",
                RING,
                "--scan-mode",
                "single_edit",
                "--edit-types",
                "canonical",
                "--canonical-subset",
                "AF",
                "--fixed-positions",
                "2",
                "3",
                "--max-candidates",
                "2",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == expected


def test_observed_rank_roundtrip(tmp_path, capsys):
    pytest.importorskip("rdkit")
    pytest.importorskip("numpy")
    req = {
        "objectives": SCORE,
        "feature_mode": "morgan3",
        "edit_types": ["canonical"],
        "canonical_subset": "AF",
        "history_records": [
            {"notation": RING, "metrics": {"test_score": 0.0}},
            {"notation": "cyclo(F-L-G-F-L-F)", "metrics": {"test_score": 1.0}},
        ],
    }
    path = tmp_path / "history.json"
    path.write_text(json.dumps(req), encoding="utf-8")
    expected = MonomerOptimizationEngine().propose_surrogate_pareto_batch(
        parent_notation=RING, batch_size=2, **req
    )
    assert expected["status"] == "ok" and expected["observed_excluded"] == 1
    assert main(["optimize", RING, "--history-json", str(path), "--batch-size", "2"]) == 0
    assert json.loads(capsys.readouterr().out) == expected
    server = PepPilotMCPServer(workspace_dir=tmp_path)
    assert rpc(server, RANK, parent_notation=RING, batch_size=2, **req)["structuredContent"] == expected


def test_mcp_rejects_ambiguous_edit_options(tmp_path):
    pytest.importorskip("rdkit")
    server = PepPilotMCPServer(workspace_dir=tmp_path)
    for bad in (
        {"edit_types": None},
        {"edit_types": "canonical"},
        {"nnaa_subset": "Nle"},
        {"max_candidates": 1.5},
        {"pH": True},
        {"edit_types": []},
    ):
        assert rpc(server, ENUM, parent_notation=LINEAR, scan_mode="single_edit", **bad)["isError"]
        assert rpc(
            server,
            RANK,
            parent_notation=LINEAR,
            objectives=SCORE,
            feature_mode="residue_pairs",
            **bad,
        )["isError"]
    assert rpc(server, ENUM, parent_notation=LINEAR, edit_types=["canonical"])["isError"]
    assert rpc(
        server,
        ENUM,
        parent_notation=LINEAR,
        scan_mode="single_edit",
        enable_d_enantiomer_shield="false",
    )["isError"]
    assert rpc(
        server,
        RANK,
        parent_notation=LINEAR,
        feature_mode="legacy",
        edit_types=["canonical"],
        batch_size=True,
        objectives=SCORE,
    )["isError"]


@pytest.mark.parametrize("feature_mode", ["residue_pairs", "morgan3", "legacy"])
def test_agent_with_large_unranked_pool(tmp_path, feature_mode):
    pytest.importorskip("rdkit")
    args = {
        "parent_notation": RING,
        "feature_mode": feature_mode,
        "edit_types": ["canonical"],
        "objectives": SCORE,
        "max_candidates": 22,
    }

    class Stub:
        def complete(self, messages, tools, tool_choice):
            if messages[-1]["role"] == "tool":
                msg = json.loads(messages[-1]["content"])
                assert msg["status"] == "no_observations"
                assert msg["preview_truncated"] and msg["omitted_counts"]["unranked_candidates"] == 22
                assert msg["unranked_candidates"] == []
                return {"content": "Choose the first one.", "tool_calls": []}
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call1",
                        "name": RANK,
                        "arguments": args,
                        "arguments_raw": json.dumps(args),
                    }
                ],
            }

    out = PepPilotAgent(llm_client=Stub(), work_dir=tmp_path, max_steps=2).run("Compare single edits.")
    assert out["ranking_abstention"] == "no_observations"
    assert "No site is recommended" in out["answer"]
    assert out["tool_trace"][0]["edit_types"] == ["canonical"]


def test_agent_large_preview_preserves_status_and_full_result():
    result = {
        "scan_mode": "single_edit",
        "status": "ok",
        "warnings": ["Conditional result"],
        "top_tie_count": 2,
        "proposed_candidates": [{"text": "x" * 1024} for _ in range(40)],
    }
    preview = json.loads(_tool_text(result))
    assert preview["status"] == "ok" and preview["warnings"] == result["warnings"]
    assert preview["top_tie_count"] == 2 and preview["preview_truncated"]
    assert len(preview["proposed_candidates"]) + preview["omitted_counts"]["proposed_candidates"] == 40
    assert len(result["proposed_candidates"]) == 40 and "preview_truncated" not in result


def test_new_enum_default_and_legacy_cli_limits(tmp_path, capsys):
    pytest.importorskip("rdkit")
    server = PepPilotMCPServer(workspace_dir=tmp_path)
    req = {"parent_notation": LINEAR, "scan_mode": "single_edit", "edit_types": ["d_inversion"]}
    expected = MonomerOptimizationEngine().enumerate_medicinal_modifications(**req)
    assert expected["max_candidates"] == 120
    assert rpc(server, ENUM, **req)["structuredContent"] == expected
    assert skill(req) == expected
    assert main(["optimize", LINEAR, "--scan-mode", "single_edit", "--edit-types", "d_inversion"]) == 0
    assert json.loads(capsys.readouterr().out) == expected
    legacy = MonomerOptimizationEngine().enumerate_medicinal_modifications(LINEAR, max_candidates=40)
    assert main(["optimize", LINEAR]) == 0
    assert json.loads(capsys.readouterr().out) == legacy
    assert skill({"parent_notation": LINEAR}) == legacy


def test_cli_mismatched_task_rejected(tmp_path):
    with pytest.raises(SystemExit, match="2"):
        main(["optimize", LINEAR, "--feature-mode", "residue_pairs"])
    hist = tmp_path / "invalid.json"
    hist.write_text(json.dumps({"history": [{"metrics": {}}], "history_records": []}), encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        main(["optimize", LINEAR, "--history-json", str(hist)])


@pytest.mark.parametrize("key", ["fixed_position", "edit_type", "feature_modes"])
def test_unknown_fields_do_not_silently_widen_search(tmp_path, capsys, key):
    server = PepPilotMCPServer(workspace_dir=tmp_path)
    request = {"parent_notation": RING, key: ["unexpected"]}
    for tool, options in (
        (ENUM, {"scan_mode": "single_edit"}),
        (RANK, {"objectives": SCORE, "feature_mode": "morgan3"}),
    ):
        result = rpc(server, tool, **request, **options)
        assert result["isError"] and key in result["content"][0]["text"]
    with pytest.raises(subprocess.CalledProcessError) as error:
        skill(request)
    assert key in error.value.stderr
    file = tmp_path / "request.json"
    file.write_text(json.dumps({**request, "objectives": SCORE}), encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        main(["optimize", RING, "--history-json", str(file)])
    assert key in capsys.readouterr().err


def test_cli_complete_ranking_request_and_explicit_overrides(tmp_path, capsys):
    pytest.importorskip("rdkit")
    pytest.importorskip("numpy")
    parent = "A-D-G-L-K"
    request = {
        "parent_notation": parent,
        "feature_mode": "morgan3",
        "edit_types": ["d_inversion"],
        "objectives": SCORE,
        "fixed_positions": [2],
        "batch_size": 1,
        "pH": 2.0,
        "seed": 7,
        "history_records": [
            {"notation": parent, "metrics": {"test_score": 0.0}},
            {"notation": "A-D-G-V-K", "metrics": {"test_score": 1.0}},
        ],
    }
    file = tmp_path / "request.json"
    file.write_text(json.dumps(request), encoding="utf-8")
    args = ["optimize", parent, "--history-json", str(file)]
    server = PepPilotMCPServer(workspace_dir=tmp_path)
    expected = rpc(server, RANK, **request)["structuredContent"]
    assert expected["status"] == "ok" and expected["batch_size"] == 1
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out) == expected == skill(request)
    overrides = {"batch_size": 2, "pH": 7.4, "fixed_positions": [4]}
    changed = rpc(server, RANK, **{**request, **overrides})["structuredContent"]
    assert changed["batch_size"] == 2
    assert all(c["site_index"] != 4 for c in changed["proposed_candidates"])
    assert (
        main([*args, "--batch-size", "2", "--pH", "7.4", "--fixed-positions", "4"]) == 0
    )
    assert json.loads(capsys.readouterr().out) == changed


def test_empty_skill_objectives_still_enumerate():
    pytest.importorskip("rdkit")
    assert skill(
        {"parent_notation": RING, "objectives": [], "history_records": []}
    ) == skill({"parent_notation": RING})
