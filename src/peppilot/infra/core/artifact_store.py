"""Tiered Scientific Artifact Store & Producer–Reuser Reuse Governance (T0 -> T1 -> T2 -> T3).

Prevents both cascading error poisoning and procedural bloat when an autonomous scientific
agent acts as BOTH Producer and Reuser of artifacts:
- Trust Tiers:
    T0_CANDIDATE   : Newly produced by agent/world-model; inspectable, NEVER auto-reused.
    T1_VERIFIED    : Certified by an independent non-LLM verifier (physical QC, 17-guard
                     deterministic audit, replay test suite, or fork audit). LLM self-review
                     is explicitly forbidden from certifying T0 -> T1.
    T2_REUSABLE    : Promoted after passing the Anti-Bloat Utility Gate (strict positive
                     delta_utility > 0, zero regressions, bounded complexity_delta).
    T3_QUARANTINED : Automatically demoted via ATMS assumption invalidation; excluded from reuse.
- Context Scoping:
    Reusing a T2 artifact requires matching its `context_contract` (e.g., instrument, plate_type,
    assay) against the target campaign context to prevent cross-context leakage.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

from .journal import ScientificJournal, digest as canonical_digest
from .lineage import LineageGraph


VALID_ARTIFACT_KINDS = frozenset(
    {
        "physical_calibration",
        "epistemic_prior",
        "analytical_script",
        "skill_patch",
        "quantitative_prior",
        "causal_claim",
        "heavy_cli_skill",
        "continual_adapter_checkpoint",
    }
)
VALID_TRUST_TIERS = frozenset({"T0_CANDIDATE", "T1_VERIFIED", "T2_REUSABLE", "T3_QUARANTINED"})
ALLOWED_INDEPENDENT_VERIFIERS = frozenset(
    {
        "physical_assay_qc",
        "deterministic_guard",
        "replay_suite",
        "fork_audit",
        "continual_jsd_triangle_audit",
    }
)


@dataclass
class VerificationReceipt:
    verifier_type: str  # must be in ALLOWED_INDEPENDENT_VERIFIERS
    passed: bool
    receipt_sha256: str
    evidence_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class UtilityGateEvaluation:
    """Counterfactual / replay utility check preventing procedural bloat."""

    baseline_utility: float
    candidate_utility: float
    regression_failures: int = 0
    complexity_delta: float = 0.0  # e.g., extra LOC / latency / token overhead fraction
    max_complexity_delta: float = 0.25
    replay_cases_tested: int = 1

    @property
    def delta_utility(self) -> float:
        return self.candidate_utility - self.baseline_utility

    def passed(self) -> tuple[bool, list[str]]:
        reasons: list[str] = []
        if self.replay_cases_tested < 1:
            reasons.append("replay_cases_tested must be >= 1")
        if self.regression_failures > 0:
            reasons.append(f"regression_failures={self.regression_failures} > 0")
        if self.delta_utility <= 0.0:
            reasons.append(f"delta_utility={self.delta_utility:.5f} <= 0")
        if self.complexity_delta > self.max_complexity_delta:
            reasons.append(
                f"complexity_delta={self.complexity_delta:.3f} exceeds budget {self.max_complexity_delta:.3f} (anti-bloat)"
            )
        return (len(reasons) == 0), reasons

    def to_dict(self) -> dict[str, Any]:
        ok, reasons = self.passed()
        return {
            **asdict(self),
            "delta_utility": round(self.delta_utility, 6),
            "passed": ok,
            "reasons": reasons,
        }


@dataclass
class ScientificArtifact:
    artifact_id: str
    kind: str
    producer: str  # e.g., "agent:volcengine", "calibrator:spatial_batch", "epistemic:refutation"
    payload: dict[str, Any]
    context_contract: dict[str, Any] = field(default_factory=dict)
    assumptions: set[str] = field(default_factory=set)
    parent_artifact_ids: list[str] = field(default_factory=list)
    trust_tier: str = "T0_CANDIDATE"
    payload_sha256: str = ""
    verification: VerificationReceipt | None = None
    utility_eval: dict[str, Any] | None = None
    quarantine_reason: str | None = None
    reuse_count: int = 0

    def __post_init__(self) -> None:
        if self.kind not in VALID_ARTIFACT_KINDS:
            raise ValueError(f"Unsupported artifact kind: {self.kind}")
        if self.trust_tier not in VALID_TRUST_TIERS:
            raise ValueError(f"Unsupported trust_tier: {self.trust_tier}")
        if not self.payload_sha256:
            self.payload_sha256 = canonical_digest(
                {"kind": self.kind, "payload": self.payload, "context_contract": self.context_contract}
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "kind": self.kind,
            "producer": self.producer,
            "payload": self.payload,
            "context_contract": self.context_contract,
            "assumptions": sorted(self.assumptions),
            "parent_artifact_ids": list(self.parent_artifact_ids),
            "trust_tier": self.trust_tier,
            "payload_sha256": self.payload_sha256,
            "verification": self.verification.to_dict() if self.verification else None,
            "utility_eval": self.utility_eval,
            "quarantine_reason": self.quarantine_reason,
            "reuse_count": self.reuse_count,
        }


def _context_matches(contract: dict[str, Any], target_context: dict[str, Any]) -> tuple[bool, list[str]]:
    """Verify every required context constraint in an artifact's contract matches target_context."""
    mismatches: list[str] = []
    for key, expected in contract.items():
        if key not in target_context:
            mismatches.append(f"missing_context_key:{key}")
            continue
        actual = target_context[key]
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                mismatches.append(f"{key}={actual!r} not in {list(expected)!r}")
        elif actual != expected:
            mismatches.append(f"{key}={actual!r} != {expected!r}")
    return (len(mismatches) == 0), mismatches


class ArtifactStore:
    """Enforces Producer–Reuser trust tiers, context scoping, and ATMS quarantine."""

    def __init__(
        self,
        *,
        journal: ScientificJournal | None = None,
        lineage: LineageGraph | None = None,
    ) -> None:
        self.journal = journal
        self.lineage = lineage
        self.artifacts: dict[str, ScientificArtifact] = {}

    def register_candidate(
        self,
        *,
        artifact_id: str,
        kind: str,
        producer: str,
        payload: dict[str, Any],
        context_contract: dict[str, Any] | None = None,
        assumptions: set[str] | list[str] | None = None,
        parent_artifact_ids: list[str] | None = None,
    ) -> ScientificArtifact:
        """Register any newly produced artifact strictly at T0_CANDIDATE (never immediately reusable)."""
        if artifact_id in self.artifacts:
            raise ValueError(f"Duplicate artifact_id: {artifact_id}")
        art = ScientificArtifact(
            artifact_id=artifact_id,
            kind=kind,
            producer=producer,
            payload=dict(payload),
            context_contract=dict(context_contract or {}),
            assumptions=set(assumptions or ()),
            parent_artifact_ids=list(parent_artifact_ids or ()),
            trust_tier="T0_CANDIDATE",
        )
        self.artifacts[artifact_id] = art
        if self.journal is not None:
            self.journal.append(
                "artifact_registered_t0",
                {
                    "artifact_id": art.artifact_id,
                    "kind": art.kind,
                    "producer": art.producer,
                    "payload_sha256": art.payload_sha256,
                    "assumptions": sorted(art.assumptions),
                },
            )
        if self.lineage is not None:
            self.lineage.record(
                f"artifact:{art.artifact_id}",
                kind="artifact",
                sha256=art.payload_sha256,
                parents=[f"artifact:{pid}" for pid in art.parent_artifact_ids if pid in self.artifacts],
                metadata={"kind": art.kind, "tier": art.trust_tier, "producer": art.producer},
            )
        return art

    def verify_candidate(self, artifact_id: str, receipt: VerificationReceipt) -> ScientificArtifact:
        """Promote T0_CANDIDATE -> T1_VERIFIED strictly via an independent non-LLM verifier receipt."""
        art = self.artifacts[artifact_id]
        if art.trust_tier == "T3_QUARANTINED":
            raise PermissionError(f"Cannot verify quarantined artifact {artifact_id!r}")
        if receipt.verifier_type not in ALLOWED_INDEPENDENT_VERIFIERS:
            raise PermissionError(
                f"Refused T0->T1 promotion for {artifact_id!r}: verifier_type={receipt.verifier_type!r} is not "
                f"an independent non-LLM verifier (allowed={sorted(ALLOWED_INDEPENDENT_VERIFIERS)})."
            )
        if not receipt.passed or not receipt.receipt_sha256:
            raise ValueError(f"Verification receipt for {artifact_id!r} did not pass or lacks receipt_sha256.")

        art.verification = receipt
        art.trust_tier = "T1_VERIFIED"
        if self.journal is not None:
            self.journal.append(
                "artifact_verified_t1",
                {
                    "artifact_id": art.artifact_id,
                    "verifier_type": receipt.verifier_type,
                    "receipt_sha256": receipt.receipt_sha256,
                },
            )
        return art

    def promote_reusable(self, artifact_id: str, evaluation: UtilityGateEvaluation) -> dict[str, Any]:
        """Promote T1_VERIFIED -> T2_REUSABLE strictly when Anti-Bloat Utility Gate passes."""
        art = self.artifacts[artifact_id]
        if art.trust_tier != "T1_VERIFIED":
            raise PermissionError(
                f"Artifact {artifact_id!r} must be T1_VERIFIED before T2 promotion (current={art.trust_tier})."
            )
        ok, reasons = evaluation.passed()
        art.utility_eval = evaluation.to_dict()
        if ok:
            art.trust_tier = "T2_REUSABLE"
        event_kind = "artifact_promoted_t2" if ok else "artifact_promotion_rejected"
        if self.journal is not None:
            self.journal.append(
                event_kind,
                {
                    "artifact_id": art.artifact_id,
                    "promoted": ok,
                    "new_tier": art.trust_tier,
                    "utility_eval": art.utility_eval,
                },
            )
        return {"artifact_id": art.artifact_id, "promoted": ok, "trust_tier": art.trust_tier, "reasons": reasons}

    def query_reusable(
        self,
        *,
        kind: str | None = None,
        current_context: dict[str, Any] | None = None,
        record_reuse: bool = True,
    ) -> list[ScientificArtifact]:
        """Retrieve strictly T2_REUSABLE artifacts whose context_contract matches current_context."""
        ctx = dict(current_context or {})
        matched: list[ScientificArtifact] = []
        for art in self.artifacts.values():
            if art.trust_tier != "T2_REUSABLE":
                continue
            if kind is not None and art.kind != kind:
                continue
            ok, _ = _context_matches(art.context_contract, ctx)
            if not ok:
                continue
            if record_reuse:
                art.reuse_count += 1
                if self.journal is not None:
                    self.journal.append(
                        "artifact_reused",
                        {
                            "artifact_id": art.artifact_id,
                            "kind": art.kind,
                            "payload_sha256": art.payload_sha256,
                            "reuse_count": art.reuse_count,
                        },
                    )
            matched.append(art)
        return matched

    def quarantine_by_assumption(self, assumption_id: str, *, reason: str) -> list[str]:
        """ATMS cascade: demote every artifact depending directly or transitively on assumption_id to T3."""
        quarantined: set[str] = set()
        changed = True
        while changed:
            changed = False
            for aid, art in self.artifacts.items():
                if aid in quarantined:
                    continue
                if assumption_id in art.assumptions or any(p in quarantined for p in art.parent_artifact_ids):
                    art.trust_tier = "T3_QUARANTINED"
                    art.quarantine_reason = f"ATMS retracted assumption {assumption_id!r}: {reason}"
                    quarantined.add(aid)
                    changed = True
        if quarantined and self.journal is not None:
            self.journal.append(
                "artifacts_quarantined_t3",
                {
                    "assumption_id": assumption_id,
                    "reason": reason,
                    "quarantined_artifact_ids": sorted(quarantined),
                },
            )
        return sorted(quarantined)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "schema": "peppilot-artifact-store-v1",
            "artifacts": [a.to_dict() for a in self.artifacts.values()],
        }
        p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def load(self, path: str | Path) -> None:
        """Restore persisted artifact store state without re-emitting historical journal events."""
        p = Path(path)
        if not p.is_file():
            return
        raw = json.loads(p.read_text(encoding="utf-8"))
        self.artifacts = {}
        for item in raw.get("artifacts", []):
            ver_raw = item.get("verification")
            ver = VerificationReceipt(**ver_raw) if isinstance(ver_raw, dict) else None
            art = ScientificArtifact(
                artifact_id=item["artifact_id"],
                kind=item["kind"],
                producer=item["producer"],
                payload=dict(item.get("payload") or {}),
                context_contract=dict(item.get("context_contract") or {}),
                assumptions=set(item.get("assumptions") or ()),
                parent_artifact_ids=list(item.get("parent_artifact_ids") or ()),
                trust_tier=str(item.get("trust_tier", "T0_CANDIDATE")),
                payload_sha256=str(item.get("payload_sha256") or ""),
                verification=ver,
                utility_eval=item.get("utility_eval"),
                quarantine_reason=item.get("quarantine_reason"),
                reuse_count=int(item.get("reuse_count", 0)),
            )
            self.artifacts[art.artifact_id] = art

    def summary(self) -> dict[str, Any]:
        by_tier: dict[str, int] = {}
        for art in self.artifacts.values():
            by_tier[art.trust_tier] = by_tier.get(art.trust_tier, 0) + 1
        return {
            "total_artifacts": len(self.artifacts),
            "counts_by_tier": by_tier,
            "reusable_ids": [a.artifact_id for a in self.artifacts.values() if a.trust_tier == "T2_REUSABLE"],
            "quarantined_ids": [a.artifact_id for a in self.artifacts.values() if a.trust_tier == "T3_QUARANTINED"],
        }
