"""Unified Capability & Lab Device manifest parsing (compatible with SKILL.md)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


VALID_RISK_TIERS = frozenset({"read_only", "sandbox_compute", "physical_dry_run", "physical_actuation"})
VALID_KINDS = frozenset({"skill", "mcp_server", "device_driver"})


@dataclass(frozen=True)
class CapabilityManifest:
    id: str
    name: str
    description: str
    kind: str = "skill"
    risk_tier: str = "read_only"
    root_dir: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id or not self.name:
            raise ValueError("CapabilityManifest requires non-empty id and name")
        if self.kind not in VALID_KINDS:
            raise ValueError(f"Unsupported capability kind: {self.kind}")
        if self.risk_tier not in VALID_RISK_TIERS:
            raise ValueError(f"Unsupported risk_tier: {self.risk_tier}")


def parse_skill_frontmatter(skill_md: Path) -> CapabilityManifest:
    """Parse standard YAML frontmatter from a SKILL.md file using stdlib only.

    Handles single-line scalars, folded/literal multiline blocks (`>` / `|`),
    inline lists (`[a, b]`), and bullet lists (`- item`) without letting nested
    indented keys clobber top-level fields.
    """
    text = skill_md.read_text(encoding="utf-8-sig", errors="replace")
    lines = text.splitlines()
    meta: dict[str, Any] = {}
    if lines and lines[0].strip() == "---":
        idx = 1
        n = len(lines)
        while idx < n:
            raw_line = lines[idx]
            stripped = raw_line.strip()
            if stripped == "---":
                break
            if not stripped or stripped.startswith("#"):
                idx += 1
                continue
            # Ignore deeply indented nested YAML sub-blocks under a parent mapping
            if raw_line[0].isspace():
                idx += 1
                continue
            if ":" not in raw_line:
                idx += 1
                continue
            key, _, value = raw_line.partition(":")
            key = key.strip()
            val = value.strip()

            # Block scalar (`|` or `>` or `|-` or `>-`)
            if val in {"|", ">", "|-", ">-", "|+", ">+"}:
                block_lines: list[str] = []
                idx += 1
                while idx < n and lines[idx].strip() != "---":
                    nxt = lines[idx]
                    if nxt and not nxt[0].isspace():
                        break
                    block_lines.append(nxt.strip())
                    idx += 1
                sep = "\n" if val.startswith("|") else " "
                meta[key] = sep.join(ln for ln in block_lines if ln).strip()
                continue

            # Empty value followed by bullet list (`- foo`) or nested mapping
            if not val:
                items: list[str] = []
                idx += 1
                while idx < n and lines[idx].strip() != "---":
                    nxt = lines[idx]
                    if nxt and not nxt[0].isspace():
                        break
                    s_nxt = nxt.strip()
                    if s_nxt.startswith("- "):
                        items.append(s_nxt[2:].strip().strip('"').strip("'"))
                    idx += 1
                if items:
                    meta[key] = items
                continue

            # Inline bracket list (`[a, b, c]`)
            if val.startswith("[") and val.endswith("]"):
                inner = val[1:-1].strip()
                meta[key] = [
                    part.strip().strip('"').strip("'")
                    for part in inner.split(",")
                    if part.strip()
                ]
                idx += 1
                continue

            # Standard scalar (with optional indented continuation lines)
            scalar = val.strip('"').strip("'")
            cont_lines: list[str] = []
            idx += 1
            while idx < n and lines[idx].strip() != "---":
                nxt = lines[idx]
                if not nxt or not nxt[0].isspace():
                    break
                s_nxt = nxt.strip()
                if s_nxt.startswith("- ") or ":" in s_nxt:
                    break
                cont_lines.append(s_nxt)
                idx += 1
            if cont_lines:
                scalar = (scalar + " " + " ".join(cont_lines)).strip()
            meta[key] = scalar

    slug = str(meta.get("name") or skill_md.parent.name).strip() or skill_md.parent.name
    description = str(meta.get("description") or f"Skill loaded from {skill_md.parent.name}").strip()
    risk = str(meta.get("risk_tier") or "sandbox_compute").strip()
    if risk not in VALID_RISK_TIERS:
        risk = "sandbox_compute"
    return CapabilityManifest(
        id=slug,
        name=slug,
        description=description,
        kind="skill",
        risk_tier=risk,
        root_dir=skill_md.parent.resolve(),
        metadata=meta,
    )
