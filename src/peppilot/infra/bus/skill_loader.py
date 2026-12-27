"""Auto-discovery registry and on-demand search for plug-and-play SKILL.md catalogs."""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from .manifest import CapabilityManifest, parse_skill_frontmatter

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_VERIFIED_TIERS = frozenset({"verified", "verified_readonly", "t2_verified"})


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _normalize_tags(raw: Any) -> list[str]:
    if isinstance(raw, (list, tuple, set)):
        return [str(x).strip() for x in raw if str(x).strip()]
    if isinstance(raw, str) and raw.strip():
        return [p.strip() for p in re.split(r"[,;]+", raw) if p.strip()]
    return []


class SkillRegistry:
    """Discovers, mounts, and searches standard SKILL.md directories (core or 100+ external skill packs)."""

    def __init__(self, roots: list[str | Path] | None = None) -> None:
        self._skills: dict[str, CapabilityManifest] = {}
        self.duplicate_ids: list[dict[str, str]] = []
        for root in roots or []:
            self.discover(root)

    def discover(self, root: str | Path) -> list[CapabilityManifest]:
        base = Path(root)
        loaded: list[CapabilityManifest] = []
        if not base.is_dir():
            return loaded
        for skill_md in sorted(base.rglob("SKILL.md")):
            manifest = parse_skill_frontmatter(skill_md)
            if manifest.id in self._skills:
                prev = self._skills[manifest.id]
                self.duplicate_ids.append(
                    {
                        "id": manifest.id,
                        "previous_path": str(prev.root_dir) if prev.root_dir else "",
                        "overridden_by": str(manifest.root_dir) if manifest.root_dir else "",
                    }
                )
            self._skills[manifest.id] = manifest
            loaded.append(manifest)
        return loaded

    def _serialize_manifest(self, s: CapabilityManifest) -> dict[str, Any]:
        meta = s.metadata or {}
        return {
            "id": s.id,
            "name": s.name,
            "description": s.description,
            "risk_tier": s.risk_tier,
            "entrypoint": meta.get("entrypoint"),
            "backend": str(meta.get("backend") or "local_cpu"),
            "verification_tier": str(meta.get("verification_tier") or "unverified"),
            "domain": str(meta.get("domain") or meta.get("category") or ""),
            "tags": _normalize_tags(meta.get("tags") or meta.get("keywords")),
            "path": str(s.root_dir) if s.root_dir else None,
        }

    def list_skills(self) -> list[dict[str, Any]]:
        return [self._serialize_manifest(s) for s in self._skills.values()]

    def search_skills(
        self,
        query: str = "",
        *,
        backend: str | None = None,
        risk_tier: str | None = None,
        domain: str | None = None,
        verified_only: bool = False,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Rank mounted skills by relevance without dumping large catalogs into LLM context."""
        q_clean = (query or "").strip().lower()
        q_tokens = list(dict.fromkeys(_tokenize(q_clean)))
        b_filter = (backend or "").strip().lower() or None
        r_filter = (risk_tier or "").strip().lower() or None
        d_filter = (domain or "").strip().lower() or None
        max_n = max(1, int(limit))

        scored: list[tuple[float, int, str, dict[str, Any]]] = []
        for s in self._skills.values():
            item = self._serialize_manifest(s)
            if b_filter and item["backend"].lower() != b_filter:
                continue
            if r_filter and item["risk_tier"].lower() != r_filter:
                continue
            if d_filter and d_filter not in item["domain"].lower():
                continue
            is_ver = item["verification_tier"].lower() in _VERIFIED_TIERS
            if verified_only and not is_ver:
                continue

            if not q_clean:
                score = 1.0 + (0.5 if is_ver else 0.0)
            else:
                id_l = item["id"].lower()
                desc_l = item["description"].lower()
                dom_l = item["domain"].lower()
                tags_l = " ".join(item["tags"]).lower()
                id_toks = set(_tokenize(id_l))
                meta_toks = set(_tokenize(f"{dom_l} {tags_l} {item['backend']}"))
                desc_toks = set(_tokenize(desc_l))

                score = 0.0
                if q_clean == id_l:
                    score += 15.0
                elif q_clean in id_l:
                    score += 10.0
                if q_clean in desc_l:
                    score += 4.0
                if q_clean in tags_l or (dom_l and q_clean in dom_l):
                    score += 5.0

                matched_toks = 0
                for tok in q_tokens:
                    hit = False
                    stem = tok[:4] if len(tok) >= 5 else ""
                    if tok in id_toks or tok in id_l:
                        score += 4.0
                        hit = True
                    elif stem and (stem in id_l):
                        score += 2.0
                        hit = True
                    if tok in meta_toks:
                        score += 3.0
                        hit = True
                    elif stem and any(t.startswith(stem) for t in meta_toks):
                        score += 1.5
                        hit = True
                    if tok in desc_toks or tok in desc_l:
                        score += 1.5
                        hit = True
                    elif stem and any(t.startswith(stem) for t in desc_toks):
                        score += 0.75
                        hit = True
                    if hit:
                        matched_toks += 1
                if q_tokens and matched_toks == len(q_tokens):
                    score += 3.0
                if score <= 0.0:
                    continue
                if is_ver:
                    score += 1.5

            scored.append((round(score, 4), 0 if is_ver else 1, item["id"], item))

        scored.sort(key=lambda row: (-row[0], row[1], row[2]))
        return [{**item, "score": sc} for sc, _, _, item in scored[:max_n]]

    def get_manifest(self, skill_id: str) -> CapabilityManifest:
        if skill_id not in self._skills:
            raise KeyError(f"Unknown skill: {skill_id}")
        return self._skills[skill_id]

    def read_skill(self, skill_id: str) -> str:
        if skill_id not in self._skills or self._skills[skill_id].root_dir is None:
            raise KeyError(f"Unknown skill: {skill_id}")
        return (self._skills[skill_id].root_dir / "SKILL.md").read_text(encoding="utf-8-sig", errors="replace")
