"""Dedicated JSON-RPC 2.0 protocol, schema, and error-boundary tests for `PepPilotMCPServer` (25 MCP tools)."""
from __future__ import annotations

from pathlib import Path

from peppilot.mcp.server import PepPilotMCPServer

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_mcp_initialize_and_all_25_tool_schemas(tmp_path: Path):
    srv = PepPilotMCPServer(repo_root=REPO_ROOT, workspace_dir=tmp_path / "mcp_ws")
    init_res = srv.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_res["result"]["protocolVersion"] == "2025-11-25"

    list_res = srv.handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    tools = list_res["result"]["tools"]
    assert len(tools) == 25
    names = {t["name"] for t in tools}
    assert "peppilot_build_pocket_macrocycle" in names
    assert "peppilot_compile_notation" in names
    assert "peppilot_propose_pareto_batch" in names
    for t in tools:
        assert t["inputSchema"]["type"] == "object"


def test_mcp_unknown_tool_and_invalid_chemistry_fail_closed(tmp_path: Path):
    srv = PepPilotMCPServer(repo_root=REPO_ROOT, workspace_dir=tmp_path / "mcp_ws")
    bad_tool = srv.handle_rpc(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "nonexistent_tool", "arguments": {}}}
    )
    assert bad_tool["result"]["isError"] is True

    bad_chem = srv.handle_rpc(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "peppilot_compile_notation", "arguments": {"notation": "ac-G-A-nh2@TBMB(1,2,99)"}},
        }
    )
    assert bad_chem["result"]["isError"] is True


def test_mcp_causal_memory_record_episode_roundtrip(tmp_path: Path):
    srv = PepPilotMCPServer(repo_root=REPO_ROOT, workspace_dir=tmp_path / "mcp_ws2")
    res = srv.handle_rpc(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "peppilot_causal_memory",
                "arguments": {
                    "action": "record_episode",
                    "experience_id": "lariat_closure",
                    "round_id": "r1",
                    "treated": True,
                    "outcome": 18.0,
                },
            },
        }
    )
    assert res["result"]["isError"] is False
    assert res["result"]["structuredContent"]["status"] == "recorded_causal_tuple"
