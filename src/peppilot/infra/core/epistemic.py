"""Epistemic Claim Graph, 4-Way Attribution, Anytime-Valid Tobit e-Values & ATMS Rollback.

Formally solves the Producer–Reuser boundary for autonomous scientific discovery:
1. Testable Claim Contracts (`ClaimContract`): Every scientific hypothesis is expressed
   with an explicit scope, quantitative predicate, null threshold, alternative effect size,
   Type-I error budget alpha, and physical preconditions.
2. Exact Anytime-Valid Sequential Tobit e-Values:
   For any independent, deconvolved observation (y_i, sigma_i, censor_i), the exact Tobit
   likelihood ratio e_i = p(y_i | H_1, Phi) / p(y_i | H_0, Phi) satisfies E_{H_0}[e_i] <= 1
   over the entire composite null (by Monotone Likelihood Ratio of Gaussian/Tobit families),
   so M_t = prod_{k<=t} e_k is a non-negative supermartingale obeying Ville's inequality
   P_{H_0}(exists t: M_t >= 1/alpha) <= alpha under arbitrary adaptive closed-loop stopping.
3. Deterministic 4-Way Evidence Attribution (+ Anti-Circularity Guard):
   - CIRCULAR_NO_WEIGHT: self-referential / non-independent artifact (e = 1.0)
   - IRRELEVANT: zero overlap with claim scope (e = 1.0)
   - CONFOUNDED: violated physical preconditions or non-discriminative censoring (e = 1.0)
   - SUPPORTS / REFUTES / INCONCLUSIVE: exact Tobit e-value update
4. Structured Claim Revision (`revise_claim`) & ATMS Truth Maintenance (`invalidate_assumption`):
   - Revising a refuted or overly broad claim spawns a child claim node (REVISES edge) and
     automatically re-attributes all historical evidence as SUPPORTS/REFUTES/IRRELEVANT/CONFOUNDED
     under the revised scope.
   - Invalidating an upstream physical assumption (e.g., blank contamination) cascades in O(|E|),
     quarantining poisoned packets and deterministically recomputing affected claim martingales.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any

from ..world_model.tobit_math import tobit_log_likelihood_derivatives
from .journal import ScientificJournal, digest as canonical_digest
from .lineage import LineageGraph


# ---------------------------------------------------------------------------
# Data Contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClaimContract:
    """Falsifiable, scope-bounded scientific claim contract."""

    claim_id: str
    statement: str
    metric: str
    direction: str = "greater_than"  # greater_than | less_than
    null_threshold: float = 0.0
    alt_effect_size: float = 0.5  # positive magnitude Delta > 0
    default_obs_std: float = 0.5
    alpha: float = 0.05
    scope: dict[str, Any] = field(default_factory=dict)
    required_preconditions: tuple[str, ...] = ("blank_ok", "no_fork_conflict")
    parent_claim_id: str | None = None
    revision_reason: str | None = None

    def __post_init__(self) -> None:
        if self.direction not in {"greater_than", "less_than"}:
            raise ValueError(f"Unsupported claim direction: {self.direction}")
        if self.alt_effect_size <= 0:
            raise ValueError("alt_effect_size must be strictly positive")
        if not (0.0 < self.alpha < 1.0):
            raise ValueError("alpha must lie in (0, 1)")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvidenceObservation:
    """Single deconvolved measurement item inside an EvidencePacket."""

    candidate_id: str
    metric: str
    value: float
    obs_std: float | None = None
    censor_flag: str | None = None  # None | right | left
    sequence: str | None = None
    parameters: dict[str, Any] = field(default_factory=dict)
    context: dict[str, Any] = field(default_factory=dict)
    qc_passed: bool = True


@dataclass
class EvidencePacket:
    """Cryptographically receipted batch of observations or computational artifacts."""

    evidence_id: str
    source_receipt_sha256: str
    observations: list[EvidenceObservation]
    assumptions: set[str] = field(default_factory=set)
    preconditions_met: dict[str, bool] = field(default_factory=lambda: {"blank_ok": True, "no_fork_conflict": True})
    is_independent_observation: bool = True
    ancestor_receipt_shas: set[str] = field(default_factory=set)
    parent_evidence_ids: list[str] = field(default_factory=list)
    quarantined: bool = False
    quarantine_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AttributionRecord:
    """Immutable attribution verdict connecting one EvidencePacket to one ClaimNode."""

    evidence_id: str
    claim_id: str
    verdict: str  # SUPPORTS | REFUTES | INCONCLUSIVE | IRRELEVANT | CONFOUNDED | CIRCULAR_NO_WEIGHT | QUARANTINED
    in_scope_count: int
    total_count: int
    e_support: float
    e_refute: float
    cumulative_m_support: float
    cumulative_m_refute: float
    reason: str
    source_receipt_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ClaimNode:
    contract: ClaimContract
    status: str = "OPEN"  # OPEN | SUPPORTED | REFUTED | REVISED
    m_support: float = 1.0
    m_refute: float = 1.0
    _sr_refute_sum: float = 0.0  # Shiryaev-Roberts mixture-start falsification sum S_t = (S_{t-1} + 1) * e_ref
    _valid_steps: int = 0
    attributions: list[AttributionRecord] = field(default_factory=list)
    consumed_receipt_shas: set[str] = field(default_factory=set)
    child_claim_ids: list[str] = field(default_factory=list)

    def uncertainty_score(self) -> float:
        """Normalized epistemic uncertainty in [0, 1] for VoI falsification allocation."""
        if self.status in {"SUPPORTED", "REFUTED", "REVISED"}:
            return 0.0
        target = math.log(1.0 / self.contract.alpha)
        progress = max(math.log(max(self.m_support, 1e-12)), math.log(max(self.m_refute, 1e-12)), 0.0)
        return max(0.0, min(1.0, 1.0 - progress / max(target, 1e-6)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract": self.contract.to_dict(),
            "status": self.status,
            "m_support": round(self.m_support, 6),
            "m_refute": round(self.m_refute, 6),
            "threshold_1_over_alpha": round(1.0 / self.contract.alpha, 3),
            "uncertainty_score": round(self.uncertainty_score(), 4),
            "child_claim_ids": list(self.child_claim_ids),
            "attributions": [a.to_dict() for a in self.attributions],
        }


# ---------------------------------------------------------------------------
# Scope Matching & Exact Tobit Sequential e-Value Computation
# ---------------------------------------------------------------------------


def observation_matches_scope(obs: EvidenceObservation, contract: ClaimContract) -> bool:
    """Deterministically test whether an observation falls inside a ClaimContract's scope."""
    if not obs.qc_passed or obs.metric != contract.metric:
        return False
    scope = contract.scope or {}

    # 1. Exact context key-value matches (supports both nested `context_equals` and flat context keys)
    reserved_scope_keys = {
        "context_equals",
        "min_length",
        "max_length",
        "required_residues",
        "required_components",
        "mixture_param",
        "param_ranges",
    }
    ctx_eq = dict(scope.get("context_equals") or {})
    for k, v in scope.items():
        if k not in reserved_scope_keys and k not in ctx_eq:
            ctx_eq[k] = v
    for k, expected in ctx_eq.items():
        actual = obs.context.get(k)
        if isinstance(expected, (list, tuple, set)):
            if actual not in expected:
                return False
        elif actual != expected:
            return False

    # 2. Peptide/protein length bounds
    seq = (obs.sequence or "").strip().upper()
    if "min_length" in scope and len(seq) < int(scope["min_length"]):
        return False
    if "max_length" in scope and len(seq) > int(scope["max_length"]):
        return False

    # 3. Sequence residue motif constraints {1-based_pos: [allowed_AAs]}
    req_res = scope.get("required_residues") or {}
    for pos_key, allowed in req_res.items():
        pos = int(pos_key)
        if not (1 <= pos <= len(seq)):
            return False
        allowed_set = {str(a).upper() for a in allowed}
        if seq[pos - 1] not in allowed_set:
            return False

    # 4. Sparse-mixture active component requirements (e.g., synergy pair ["AMP_03", "ABX_03"])
    req_comps = scope.get("required_components") or []
    if req_comps:
        mix_param = scope.get("mixture_param")
        mix = obs.parameters.get(mix_param) if mix_param else None
        if not isinstance(mix, dict):
            # Auto-detect dict parameter if mixture_param omitted
            mix = next((v for v in obs.parameters.values() if isinstance(v, dict)), {})
        for comp in req_comps:
            if float((mix or {}).get(comp, 0.0)) <= 0.0:
                return False

    # 5. Numeric parameter range constraints {"param_name": [lo, hi]}
    param_ranges = scope.get("param_ranges") or {}
    for pname, bounds in param_ranges.items():
        if pname not in obs.parameters:
            return False
        val = float(obs.parameters[pname])
        lo, hi = bounds[0], bounds[1]
        if lo is not None and val < float(lo):
            return False
        if hi is not None and val > float(hi):
            return False

    return True


def tobit_sequential_e_values(
    in_scope: list[EvidenceObservation],
    contract: ClaimContract,
    *,
    max_log_e: float = 12.0,
) -> tuple[float, float]:
    """Compute exact anytime-valid Tobit likelihood-ratio e-values (e_support, e_refute).

    By Monotone Likelihood Ratio of Gaussian/Tobit families:
    - Under composite null H_0 (mu <= delta_0 for 'greater_than', or mu >= delta_0 for 'less_than'),
      E_{H_0}[e_support] <= 1 holds identically for uncensored, right-censored, and left-censored observations.
    - Symmetric property holds for e_refute under the opposite composite null.
    """
    if not in_scope:
        return 1.0, 1.0
    sign = 1.0 if contract.direction == "greater_than" else -1.0
    mu_0 = float(contract.null_threshold)
    mu_sup = mu_0 + sign * float(contract.alt_effect_size)
    mu_ref = mu_0 - sign * float(contract.alt_effect_size)

    log_e_sup = 0.0
    log_e_ref = 0.0
    for obs in in_scope:
        sig = max(float(obs.obs_std if obs.obs_std is not None else contract.default_obs_std), 1e-4)
        ll_0, _, _ = tobit_log_likelihood_derivatives(mu_0, float(obs.value), sig, obs.censor_flag)
        ll_sup, _, _ = tobit_log_likelihood_derivatives(mu_sup, float(obs.value), sig, obs.censor_flag)
        ll_ref, _, _ = tobit_log_likelihood_derivatives(mu_ref, float(obs.value), sig, obs.censor_flag)
        log_e_sup += ll_sup - ll_0
        log_e_ref += ll_ref - ll_0

    # Clamp exponent only against IEEE-754 overflow while preserving e-value validity (concave down-cap if needed)
    log_e_sup = max(-max_log_e, min(max_log_e, log_e_sup))
    log_e_ref = max(-max_log_e, min(max_log_e, log_e_ref))
    return math.exp(log_e_sup), math.exp(log_e_ref)


# ---------------------------------------------------------------------------
# Epistemic Engine with Versioned Claim Revision & ATMS Truth Maintenance
# ---------------------------------------------------------------------------


class EpistemicEngine:
    """Manages falsifiable claims, 4-way evidence attribution, claim revision, and ATMS rollback."""

    def __init__(
        self,
        *,
        journal: ScientificJournal | None = None,
        lineage: LineageGraph | None = None,
        support_step_ratio: float = 1.5,
    ) -> None:
        self.journal = journal
        self.lineage = lineage
        self.support_step_ratio = max(1.05, float(support_step_ratio))

        self.claims: dict[str, ClaimNode] = {}
        self.evidence_packets: dict[str, EvidencePacket] = {}
        self.evidence_order: list[str] = []
        self.invalidated_assumptions: dict[str, str] = {}

    def register_claim(self, contract: ClaimContract) -> ClaimNode:
        if contract.claim_id in self.claims:
            raise ValueError(f"Duplicate claim_id: {contract.claim_id}")
        node = ClaimNode(contract=contract)
        self.claims[contract.claim_id] = node
        if self.journal is not None:
            self.journal.append("claim_registered", contract.to_dict())
        if self.lineage is not None:
            parents = [f"claim:{contract.parent_claim_id}"] if contract.parent_claim_id else []
            self.lineage.record(
                f"claim:{contract.claim_id}",
                kind="hypothesis",
                sha256=canonical_digest(contract.to_dict()),
                parents=parents,
                metadata={"statement": contract.statement, "revision_reason": contract.revision_reason},
            )
        return node

    def _attribute_packet_to_claim(self, packet: EvidencePacket, node: ClaimNode) -> AttributionRecord:
        contract = node.contract
        if packet.quarantined:
            return AttributionRecord(
                evidence_id=packet.evidence_id,
                claim_id=contract.claim_id,
                verdict="QUARANTINED",
                in_scope_count=0,
                total_count=len(packet.observations),
                e_support=1.0,
                e_refute=1.0,
                cumulative_m_support=node.m_support,
                cumulative_m_refute=node.m_refute,
                reason=f"Packet quarantined: {packet.quarantine_reason}",
                source_receipt_sha256=packet.source_receipt_sha256,
            )

        # 0. Anti-Circularity Guard: forbid self-generated restatements or reused ancestor receipts from adding e-value weight
        lineage_shas = {packet.source_receipt_sha256} | set(packet.ancestor_receipt_shas)
        if (not packet.is_independent_observation) or bool(lineage_shas & node.consumed_receipt_shas):
            return AttributionRecord(
                evidence_id=packet.evidence_id,
                claim_id=contract.claim_id,
                verdict="CIRCULAR_NO_WEIGHT",
                in_scope_count=0,
                total_count=len(packet.observations),
                e_support=1.0,
                e_refute=1.0,
                cumulative_m_support=node.m_support,
                cumulative_m_refute=node.m_refute,
                reason="Non-independent or already-consumed receipt lineage; assigned zero evidentiary weight (e=1.0).",
                source_receipt_sha256=packet.source_receipt_sha256,
            )

        # 1. Scope Relevance Gate -> IRRELEVANT
        in_scope = [obs for obs in packet.observations if observation_matches_scope(obs, contract)]
        if not in_scope:
            return AttributionRecord(
                evidence_id=packet.evidence_id,
                claim_id=contract.claim_id,
                verdict="IRRELEVANT",
                in_scope_count=0,
                total_count=len(packet.observations),
                e_support=1.0,
                e_refute=1.0,
                cumulative_m_support=node.m_support,
                cumulative_m_refute=node.m_refute,
                reason="Zero QC-valid observations matched claim scope/metric.",
                source_receipt_sha256=packet.source_receipt_sha256,
            )

        # 2. Physical Precondition & Confounder Gate -> CONFOUNDED
        failed_pre = [p for p in contract.required_preconditions if not packet.preconditions_met.get(p, False)]
        broken_assump = [a for a in packet.assumptions if a in self.invalidated_assumptions]
        if failed_pre or broken_assump:
            return AttributionRecord(
                evidence_id=packet.evidence_id,
                claim_id=contract.claim_id,
                verdict="CONFOUNDED",
                in_scope_count=len(in_scope),
                total_count=len(packet.observations),
                e_support=1.0,
                e_refute=1.0,
                cumulative_m_support=node.m_support,
                cumulative_m_refute=node.m_refute,
                reason=f"Physical/epistemic preconditions violated (pre={failed_pre}, invalidated={broken_assump}).",
                source_receipt_sha256=packet.source_receipt_sha256,
            )

        # Check non-discriminative censoring (e.g., all right-censored well below threshold for greater_than)
        if all(o.censor_flag is not None for o in in_scope):
            if contract.direction == "greater_than" and all(
                o.censor_flag == "right" and o.value < contract.null_threshold - 2.0 * (o.obs_std or contract.default_obs_std)
                for o in in_scope
            ):
                return AttributionRecord(
                    evidence_id=packet.evidence_id,
                    claim_id=contract.claim_id,
                    verdict="CONFOUNDED",
                    in_scope_count=len(in_scope),
                    total_count=len(packet.observations),
                    e_support=1.0,
                    e_refute=1.0,
                    cumulative_m_support=node.m_support,
                    cumulative_m_refute=node.m_refute,
                    reason="All in-scope observations are right-censored strictly below null_threshold (unidentifiable).",
                    source_receipt_sha256=packet.source_receipt_sha256,
                )

        # 3. Exact Anytime-Valid Tobit Sequential e-Value Attribution -> SUPPORTS / REFUTES / INCONCLUSIVE
        e_sup, e_ref = tobit_sequential_e_values(in_scope, contract)
        node._valid_steps += 1
        node.m_support *= e_sup
        # Mixture-start (Shiryaev-Roberts) falsification e-value: E_t = (1/t) * sum_{j=1}^t prod_{k=j}^t e_k^ref
        # Preserves exact E_{H_0}[E_t] <= 1 while preventing an earlier positive regime from masking a refuting regime!
        node._sr_refute_sum = (node._sr_refute_sum + 1.0) * e_ref
        node.m_refute = node._sr_refute_sum / node._valid_steps
        node.consumed_receipt_shas.update(lineage_shas)

        thresh = 1.0 / contract.alpha
        if node.status != "REVISED":
            # Popperian asymmetry: even a previously SUPPORTED broad claim transitions to REFUTED
            # when an independent valid in-scope regime decisively falsifies it (m_refute >= 1/alpha).
            if node.m_refute >= thresh:
                node.status = "REFUTED"
            elif node.status == "OPEN" and node.m_support >= thresh:
                node.status = "SUPPORTED"

        if e_sup >= self.support_step_ratio and e_sup > e_ref:
            verdict = "SUPPORTS"
            reason = f"Exact Tobit e_support={e_sup:.3f} (cumulative M_sup={node.m_support:.3f} vs 1/alpha={thresh:.1f})."
        elif e_ref >= self.support_step_ratio and e_ref > e_sup:
            verdict = "REFUTES"
            reason = f"Exact Tobit e_refute={e_ref:.3f} (cumulative M_ref={node.m_refute:.3f} vs 1/alpha={thresh:.1f})."
        else:
            verdict = "INCONCLUSIVE"
            reason = f"Weak directional evidence (e_sup={e_sup:.3f}, e_ref={e_ref:.3f}); further targeted testing needed."

        return AttributionRecord(
            evidence_id=packet.evidence_id,
            claim_id=contract.claim_id,
            verdict=verdict,
            in_scope_count=len(in_scope),
            total_count=len(packet.observations),
            e_support=round(e_sup, 6),
            e_refute=round(e_ref, 6),
            cumulative_m_support=round(node.m_support, 6),
            cumulative_m_refute=round(node.m_refute, 6),
            reason=reason,
            source_receipt_sha256=packet.source_receipt_sha256,
        )

    def ingest_evidence(
        self,
        packet: EvidencePacket,
        *,
        claim_ids: list[str] | None = None,
    ) -> dict[str, AttributionRecord]:
        """Store an EvidencePacket and attribute it across active claims."""
        if packet.evidence_id not in self.evidence_packets:
            self.evidence_packets[packet.evidence_id] = packet
            self.evidence_order.append(packet.evidence_id)
        if any(a in self.invalidated_assumptions for a in packet.assumptions):
            packet.quarantined = True
            packet.quarantine_reason = "Inherits previously invalidated assumption."

        target_ids = list(claim_ids) if claim_ids is not None else [
            cid for cid, cn in self.claims.items() if cn.status != "REVISED"
        ]
        results: dict[str, AttributionRecord] = {}
        for cid in target_ids:
            node = self.claims[cid]
            rec = self._attribute_packet_to_claim(packet, node)
            node.attributions.append(rec)
            results[cid] = rec
            if self.journal is not None:
                self.journal.append("claim_attributed", rec.to_dict())
        return results

    def revise_claim(
        self,
        *,
        parent_claim_id: str,
        new_contract: ClaimContract,
        trigger_evidence_id: str | None = None,
        reason: str = "Scope narrowed following falsification/regime split.",
    ) -> ClaimNode:
        """Spawn a revised child claim (REVISES edge) and re-attribute all historical evidence cleanly."""
        if parent_claim_id not in self.claims:
            raise KeyError(f"Unknown parent claim: {parent_claim_id}")
        parent = self.claims[parent_claim_id]
        parent.status = "REVISED"
        parent.child_claim_ids.append(new_contract.claim_id)

        linked_contract = ClaimContract(
            claim_id=new_contract.claim_id,
            statement=new_contract.statement,
            metric=new_contract.metric,
            direction=new_contract.direction,
            null_threshold=new_contract.null_threshold,
            alt_effect_size=new_contract.alt_effect_size,
            default_obs_std=new_contract.default_obs_std,
            alpha=new_contract.alpha,
            scope=dict(new_contract.scope),
            required_preconditions=new_contract.required_preconditions,
            parent_claim_id=parent_claim_id,
            revision_reason=reason,
        )
        child = self.register_claim(linked_contract)
        if self.journal is not None:
            self.journal.append(
                "claim_revised",
                {
                    "parent_claim_id": parent_claim_id,
                    "child_claim_id": child.contract.claim_id,
                    "trigger_evidence_id": trigger_evidence_id,
                    "reason": reason,
                },
            )
        # Re-evaluate all historical packets deterministically under the revised scope!
        for eid in self.evidence_order:
            pkt = self.evidence_packets[eid]
            rec = self._attribute_packet_to_claim(pkt, child)
            child.attributions.append(rec)
            if self.journal is not None:
                self.journal.append("claim_attributed", rec.to_dict())
        return child

    def invalidate_assumption(self, assumption_id: str, *, reason: str) -> dict[str, Any]:
        """ATMS dependency-directed retraction: quarantine poisoned packets & recompute all claims cleanly."""
        self.invalidated_assumptions[assumption_id] = reason
        # 1. Propagate quarantine across direct & descendant evidence packets in O(|E|)
        poisoned: set[str] = set()
        for eid in self.evidence_order:
            pkt = self.evidence_packets[eid]
            if assumption_id in pkt.assumptions or any(p in poisoned for p in pkt.parent_evidence_ids):
                pkt.quarantined = True
                pkt.quarantine_reason = f"ATMS retracted assumption {assumption_id!r}: {reason}"
                poisoned.add(eid)

        # 2. Deterministically recompute every claim's martingale from surviving valid evidence
        recomputed: dict[str, dict[str, Any]] = {}
        for cid, node in self.claims.items():
            was_revised = node.status == "REVISED"
            old_status = node.status
            old_m_sup, old_m_ref = node.m_support, node.m_refute

            node.status = "OPEN"
            node.m_support = 1.0
            node.m_refute = 1.0
            node._sr_refute_sum = 0.0
            node._valid_steps = 0
            node.consumed_receipt_shas.clear()
            prev_eids = [a.evidence_id for a in node.attributions]
            node.attributions.clear()

            for eid in prev_eids:
                pkt = self.evidence_packets[eid]
                rec = self._attribute_packet_to_claim(pkt, node)
                node.attributions.append(rec)
            if was_revised:
                node.status = "REVISED"

            recomputed[cid] = {
                "old_status": old_status,
                "new_status": node.status,
                "old_m_support": round(old_m_sup, 6),
                "new_m_support": round(node.m_support, 6),
                "old_m_refute": round(old_m_ref, 6),
                "new_m_refute": round(node.m_refute, 6),
            }

        summary = {
            "assumption_id": assumption_id,
            "reason": reason,
            "quarantined_evidence_ids": sorted(poisoned),
            "recomputed_claims": recomputed,
        }
        if self.journal is not None:
            self.journal.append("atms_assumption_invalidated", summary)
        return summary

    def summary(self) -> dict[str, Any]:
        return {
            "claims": {cid: node.to_dict() for cid, node in self.claims.items()},
            "total_evidence_packets": len(self.evidence_packets),
            "quarantined_packets": [eid for eid, p in self.evidence_packets.items() if p.quarantined],
            "invalidated_assumptions": dict(self.invalidated_assumptions),
        }

    def to_state_dict(self) -> dict[str, Any]:
        """Serialize full epistemic state (claims, packets, ATMS invalidations) for cross-day resume."""
        return {
            "schema": "peppilot-epistemic-state-v1",
            "support_step_ratio": self.support_step_ratio,
            "invalidated_assumptions": dict(self.invalidated_assumptions),
            "evidence_order": list(self.evidence_order),
            "evidence_packets": {
                eid: {
                    "evidence_id": pkt.evidence_id,
                    "source_receipt_sha256": pkt.source_receipt_sha256,
                    "observations": [asdict(o) for o in pkt.observations],
                    "assumptions": sorted(pkt.assumptions),
                    "preconditions_met": dict(pkt.preconditions_met),
                    "is_independent_observation": pkt.is_independent_observation,
                    "ancestor_receipt_shas": sorted(pkt.ancestor_receipt_shas),
                    "parent_evidence_ids": list(pkt.parent_evidence_ids),
                    "quarantined": pkt.quarantined,
                    "quarantine_reason": pkt.quarantine_reason,
                    "metadata": dict(pkt.metadata),
                }
                for eid, pkt in self.evidence_packets.items()
            },
            "claims": {
                cid: {
                    "contract": node.contract.to_dict(),
                    "status": node.status,
                    "m_support": node.m_support,
                    "m_refute": node.m_refute,
                    "_sr_refute_sum": node._sr_refute_sum,
                    "_valid_steps": node._valid_steps,
                    "attributions": [a.to_dict() for a in node.attributions],
                    "consumed_receipt_shas": sorted(node.consumed_receipt_shas),
                    "child_claim_ids": list(node.child_claim_ids),
                }
                for cid, node in self.claims.items()
            },
        }

    def load_state_dict(self, data: dict[str, Any]) -> None:
        """Restore serialized epistemic state without re-emitting historical journal events."""
        self.support_step_ratio = float(data.get("support_step_ratio", self.support_step_ratio))
        self.invalidated_assumptions = dict(data.get("invalidated_assumptions") or {})
        self.evidence_order = list(data.get("evidence_order") or [])
        self.evidence_packets = {}
        for eid, raw_p in (data.get("evidence_packets") or {}).items():
            obs_list = [EvidenceObservation(**o) for o in raw_p.get("observations", [])]
            self.evidence_packets[eid] = EvidencePacket(
                evidence_id=raw_p["evidence_id"],
                source_receipt_sha256=raw_p["source_receipt_sha256"],
                observations=obs_list,
                assumptions=set(raw_p.get("assumptions") or ()),
                preconditions_met=dict(raw_p.get("preconditions_met") or {}),
                is_independent_observation=bool(raw_p.get("is_independent_observation", True)),
                ancestor_receipt_shas=set(raw_p.get("ancestor_receipt_shas") or ()),
                parent_evidence_ids=list(raw_p.get("parent_evidence_ids") or ()),
                quarantined=bool(raw_p.get("quarantined", False)),
                quarantine_reason=raw_p.get("quarantine_reason"),
                metadata=dict(raw_p.get("metadata") or {}),
            )
        self.claims = {}
        for cid, raw_c in (data.get("claims") or {}).items():
            c_dict = dict(raw_c["contract"])
            c_dict["required_preconditions"] = tuple(c_dict.get("required_preconditions") or ())
            contract = ClaimContract(**c_dict)
            self.claims[cid] = ClaimNode(
                contract=contract,
                status=str(raw_c.get("status", "OPEN")),
                m_support=float(raw_c.get("m_support", 1.0)),
                m_refute=float(raw_c.get("m_refute", 1.0)),
                _sr_refute_sum=float(raw_c.get("_sr_refute_sum", 0.0)),
                _valid_steps=int(raw_c.get("_valid_steps", 0)),
                attributions=[AttributionRecord(**a) for a in raw_c.get("attributions", [])],
                consumed_receipt_shas=set(raw_c.get("consumed_receipt_shas") or ()),
                child_claim_ids=list(raw_c.get("child_claim_ids") or ()),
            )

    def save(self, path: str | Any) -> None:
        from pathlib import Path
        import json

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_state_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(p)

    def load(self, path: str | Any) -> None:
        from pathlib import Path
        import json

        p = Path(path)
        if p.is_file():
            self.load_state_dict(json.loads(p.read_text(encoding="utf-8")))
