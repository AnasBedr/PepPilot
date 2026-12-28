"""Standalone Open-Source Python Agent Runtime for PepPilot (`peppilot.agent.runtime`).

Ensures 100% zero vendor/binary lock-in:
- Users CAN run PepPilot inside the open-source **OpenAI Codex CLI** (`codex` + `peppilot-mcp`);
- OR users CAN run PepPilot directly as a **pure-Python autonomous agent** (`peppilot agent "..."` or `PepPilotAgent`)
  connected to ANY OpenAI-compatible LLM endpoint:
  * DeepSeek-V3 / V4 / R1 (Official API or Volcengine Ark)
  * Local open-weights models via **vLLM / SGLang / Ollama** (Qwen3, Llama-3.3, DeepSeek-R1-Distill)
  * OpenAI GPT / Anthropic Claude (via OpenRouter or proxy)

Every tool turn automatically binds to PepPilot's tamper-evident SHA-256 `ScientificJournal`,
`LineageGraph`, and `CausalFourLayerMemory` (`Working -> Episodic -> Semantic -> Procedural`).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from ..infra.core.causal_memory import CausalFourLayerMemory
from ..infra.core.journal import ScientificJournal
from ..infra.core.lineage import LineageGraph
from ..infra.core.llm import LLMConfig, ResilientLLMClient, build_provider_configs, load_env_file
from ..mcp.server import PepPilotMCPServer


def build_flexible_llm_client(
    *,
    model: str | None = None,
    base_url: str | None = None,
    api_key_env: str | None = None,
    env_file: str | Path | None = None,
    temperature: float = 0.2,
    allow_fallback: bool = True,
) -> ResilientLLMClient:
    """Create an LLM client for ANY OpenAI-compatible provider (local vLLM/Ollama, DeepSeek, Ark, OpenAI, OpenRouter)."""
    if env_file:
        load_env_file(env_file, override=False)

    if base_url or model or api_key_env:
        resolved_env = api_key_env or (
            "HUOSHYAN_API_KEY"
            if os.environ.get("HUOSHYAN_API_KEY") and not os.environ.get("OPENAI_API_KEY")
            else "DEEPSEEK_API_KEY"
            if os.environ.get("DEEPSEEK_API_KEY") and not os.environ.get("OPENAI_API_KEY")
            else "OPENAI_API_KEY"
        )
        resolved_url = (
            base_url
            or os.environ.get("PEPPILOT_LLM_BASE_URL")
            or ("https://ark.cn-beijing.volces.com/api/v3" if resolved_env == "HUOSHYAN_API_KEY" else None)
            or ("https://api.deepseek.com/v1" if resolved_env == "DEEPSEEK_API_KEY" else None)
            or "https://api.openai.com/v1"
        )
        resolved_model = model or os.environ.get("PEPPILOT_LLM_MODEL") or "deepseek-chat"
        eff_temp = 1.0 if any(t in resolved_model.lower() for t in ("kimi-k3", "kimi-k2.5", "reasoner")) else temperature
        # Allow keyless local vLLM / Ollama endpoints
        if ("localhost" in resolved_url or "127.0.0.1" in resolved_url) and not os.environ.get(resolved_env):
            os.environ.setdefault(resolved_env, "EMPTY_LOCAL_KEY")
        cfg = LLMConfig(
            base_url=resolved_url,
            model=resolved_model,
            api_key_env=resolved_env,
            provider_name="custom_openai_compatible",
            temperature=eff_temp,
            timeout_s=360.0,
            max_retries=3,
        )
        if not allow_fallback:
            return ResilientLLMClient(cfg, fallback_configs=[])
        fallbacks = build_provider_configs(env_file=env_file)
        return ResilientLLMClient(cfg, fallback_configs=[f for f in fallbacks if f.base_url != cfg.base_url])

    configs = build_provider_configs(env_file=env_file)
    if configs:
        return ResilientLLMClient(configs[0], fallback_configs=configs[1:])

    # Default fallback to OPENAI_API_KEY / PEPPILOT_LLM_BASE_URL
    cfg = LLMConfig(
        base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        model=os.environ.get("PEPPILOT_LLM_MODEL", "gpt-4.1"),
        api_key_env="OPENAI_API_KEY",
        provider_name="openai_default",
        temperature=temperature,
    )
    return ResilientLLMClient(cfg)


class PepPilotAgent:
    """Native Python tool-calling scientific agent backed by PepPilotMCPServer + CausalFourLayerMemory."""

    def __init__(
        self,
        *,
        llm_client: Any,
        work_dir: str | Path,
        repo_root: str | Path | None = None,
        registry_path: str | Path | None = None,
        job_root: str | Path | None = None,
        max_steps: int = 12,
    ) -> None:
        self.repo_root = Path(repo_root or Path(__file__).resolve().parents[3]).resolve()
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.journal = ScientificJournal(self.work_dir / "journal.jsonl", run_id="peppilot-agent")
        self.lineage = LineageGraph(experiment_id="peppilot-agent")
        self.memory = CausalFourLayerMemory(journal=self.journal, lineage=self.lineage)
        self.mcp = PepPilotMCPServer(
            repo_root=self.repo_root,
            registry_path=registry_path,
            job_root=job_root,
            workspace_dir=self.work_dir,
        )
        self.mcp.memory = self.memory
        self.llm_client = llm_client
        self.max_steps = max(1, int(max_steps))

    def openai_tools(self) -> list[dict[str, Any]]:
        """Convert all registered PepPilot MCP tools directly into OpenAI function-calling format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["inputSchema"],
                },
            }
            for t in self.mcp.tool_definitions()
        ]

    def system_prompt(self) -> str:
        agents_md = self.repo_root / "AGENTS.md"
        charter = agents_md.read_text(encoding="utf-8") if agents_md.is_file() else "You are PepPilot."
        return charter

    def run(self, query: str) -> dict[str, Any]:
        """Execute an evidence-grounded multi-turn tool-calling scientific session."""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt()},
            {"role": "user", "content": query},
        ]
        tools = self.openai_tools()
        tool_trace: list[dict[str, Any]] = []
        final_answer = ""

        self.journal.append("agent_query_started", {"query": query})
        q_node = f"query:{len(self.journal.events)}"
        self.lineage.record(q_node, kind="input_data", payload={"query": query})
        last_node = q_node

        for step in range(1, self.max_steps + 1):
            resp = self.llm_client.complete(messages, tools=tools, tool_choice="auto")
            content = str(resp.get("content") or "")
            tool_calls = list(resp.get("tool_calls") or [])
            final_answer = content

            self.journal.append(
                "agent_turn",
                {
                    "step": step,
                    "provider": resp.get("provider"),
                    "model": resp.get("model"),
                    "tool_calls": [tc["name"] for tc in tool_calls],
                },
            )

            asst_msg: dict[str, Any] = {"role": "assistant", "content": content}
            if tool_calls:
                asst_msg["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": tc["arguments_raw"]},
                    }
                    for tc in tool_calls
                ]
            messages.append(asst_msg)

            if not tool_calls:
                break

            for tc in tool_calls:
                try:
                    out = self.mcp.call_tool(tc["name"], tc["arguments"])
                    ok = True
                except Exception as exc:
                    out = {"error": type(exc).__name__, "message": str(exc)}
                    ok = False

                t_node = f"tool:{step}:{tc['id']}"
                self.lineage.record(
                    t_node,
                    kind="compute_artifact",
                    payload={"tool": tc["name"], "ok": ok},
                    parents=[last_node],
                    metadata={"tool": tc["name"], "ok": ok},
                )
                last_node = t_node
                self.memory.record_working_tool_receipt({"step": step, "tool": tc["name"], "ok": ok})
                tool_trace.append({"step": step, "tool": tc["name"], "ok": ok, "arguments": tc["arguments"]})

                serialized = json.dumps(out, ensure_ascii=False)
                if len(serialized) > 12000:
                    serialized = serialized[:12000] + "...<truncated>"
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": serialized,
                    }
                )

        self.lineage.save(self.work_dir / "lineage.json")
        self.journal.append("agent_query_finished", {"steps_executed": len(tool_trace)})
        return {
            "status": "completed",
            "answer": final_answer,
            "tool_calls_count": len(tool_trace),
            "tool_trace": tool_trace,
            "journal_events": len(self.journal.events),
            "journal_head_sha256": self.journal.head,
            "lineage_verified": self.lineage.verify_integrity()["verified"],
            "work_dir": str(self.work_dir),
        }
