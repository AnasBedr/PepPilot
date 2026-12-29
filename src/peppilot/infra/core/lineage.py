"""Unified dry-wet provenance lineage graph (data, scripts, protocols, assays)."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from .journal import digest


@dataclass
class LineageNode:
    node_id: str
    kind: str  # input_data | compute_artifact | protocol_ir | actuation | assay
    sha256: str
    parents: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class LineageGraph:
    """Directed acyclic provenance graph spanning dry compute and wet lab runs."""

    def __init__(self, experiment_id: str) -> None:
        self.experiment_id = experiment_id
        self.nodes: dict[str, LineageNode] = {}

    def record(
        self,
        node_id: str,
        *,
        kind: str,
        payload: Any = None,
        sha256: str | None = None,
        parents: list[str] | None = None,
        metadata: dict[str, Any] = None,
    ) -> LineageNode:
        if node_id in self.nodes:
            raise ValueError(f"Duplicate lineage node: {node_id}")
        parent_ids = list(parents or [])
        missing = [pid for pid in parent_ids if pid not in self.nodes]
        if missing:
            raise ValueError(f"Unknown parent lineage nodes: {missing}")
        node_sha = sha256 or digest(payload if payload is not None else {"node_id": node_id, "kind": kind})
        node = LineageNode(
            node_id=node_id,
            kind=kind,
            sha256=node_sha,
            parents=parent_ids,
            metadata=dict(metadata or {}),
        )
        self.nodes[node_id] = node
        return node

    def ancestors(self, node_id: str) -> list[str]:
        if node_id not in self.nodes:
            raise KeyError(node_id)
        visited: list[str] = []
        stack = list(self.nodes[node_id].parents)
        seen: set[str] = set()
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            visited.append(current)
            stack.extend(self.nodes[current].parents)
        return visited

    def trace_provenance(self, node_id: str) -> list[dict[str, Any]]:
        """Backtrack full causal provenance chain from genesis up to node_id (inclusive)."""
        if node_id not in self.nodes:
            raise KeyError(node_id)
        needed = set(self.ancestors(node_id)) | {node_id}
        ordered_chain: list[dict[str, Any]] = []
        for nid, node in self.nodes.items():
            if nid in needed:
                ordered_chain.append(
                    {
                        "node_id": node.node_id,
                        "kind": node.kind,
                        "sha256": node.sha256,
                        "parents": list(node.parents),
                        "metadata": dict(node.metadata),
                    }
                )
        return ordered_chain

    def verify_integrity(self, *, require_nonempty: bool = False) -> dict[str, Any]:
        """Verify referential integrity and acyclicity across the lineage DAG."""
        missing_refs: list[str] = []
        state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done

        def dfs(nid: str) -> bool:
            state[nid] = 1
            for pid in self.nodes[nid].parents:
                if pid not in self.nodes:
                    missing_refs.append(f"{nid}->{pid}")
                    continue
                p_state = state.get(pid, 0)
                if p_state == 1 or (p_state == 0 and not dfs(pid)):
                    return False
            state[nid] = 2
            return True

        acyclic = True
        for nid in self.nodes:
            if state.get(nid, 0) == 0 and not dfs(nid):
                acyclic = False
                break

        payload = self.to_dict()
        empty_fail = bool(require_nonempty and len(self.nodes) == 0)
        return {
            "verified": bool(acyclic and not missing_refs and not empty_fail),
            "reason": "lineage_empty_for_executed_run" if empty_fail else None,
            "acyclic": acyclic,
            "missing_parent_refs": missing_refs,
            "node_count": len(self.nodes),
            "graph_sha256": payload["graph_sha256"],
        }

    def to_dict(self) -> dict[str, Any]:
        ordered = [
            {
                "node_id": n.node_id,
                "kind": n.kind,
                "sha256": n.sha256,
                "parents": n.parents,
                "metadata": n.metadata,
            }
            for n in self.nodes.values()
        ]
        return {
            "schema": "peppilot-lineage-v1",
            "experiment_id": self.experiment_id,
            "nodes": ordered,
            "graph_sha256": digest(ordered),
        }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(target)
        return target

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "LineageGraph":
        exp_id = str(raw.get("experiment_id") or "peppilot-lineage")
        g = cls(experiment_id=exp_id)
        nodes_raw = list(raw.get("nodes") or [])
        for item in nodes_raw:
            nid = str(item["node_id"])
            if nid in g.nodes:
                raise ValueError(f"Duplicate node_id in serialized lineage: {nid}")
            g.nodes[nid] = LineageNode(
                node_id=nid,
                kind=str(item["kind"]),
                sha256=str(item["sha256"]),
                parents=[str(p) for p in (item.get("parents") or [])],
                metadata=dict(item.get("metadata") or {}),
            )
        expected_sha = raw.get("graph_sha256")
        integrity = g.verify_integrity()
        if not integrity["verified"]:
            raise ValueError(
                f"Corrupted lineage DAG (acyclic={integrity['acyclic']}, missing={integrity['missing_parent_refs']})"
            )
        if expected_sha and integrity["graph_sha256"] != expected_sha:
            raise ValueError("Lineage graph_sha256 mismatch (tampered lineage file)")
        return g

    @classmethod
    def load(cls, path: str | Path) -> "LineageGraph":
        p = Path(path)
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Invalid lineage JSON root")
        return cls.from_dict(raw)
