"""Causal Four-Layer Scientific Memory & Doubly Robust Experience Reuse Engine.

Unifies an explicit Four-Layer Scientific Memory architecture with sequential causal
inference for multi-round evolutionary experience accumulation and context-safe reuse:

- Layer 1 (Working Memory):
    Per-round transient scratchpad (candidate shortlist, skill execution receipts,
    active candidate notes). Explicitly flushed at round end; NEVER auto-reused across
    rounds as verified truth (eliminates circular self-citation).
- Layer 2 (Episodic Memory):
    Immutable append-only SHA-256 `ScientificJournal` + `LineageGraph` + structured
    causal observation tuples `(X_t, Z_t, A_t, e_t, Y_t, c_t, assumptions)`.
- Layer 3 (Semantic Memory):
    Versioned scientific hypotheses (`EpistemicEngine`) unified with Doubly Robust
    Causal Effect & Context Transportability Maps `(ATE_AIPW, CATE(context),
    M_t^causal, E_t^harm)`.
- Layer 4 (Procedural Memory):
    Executable reusable rules, calibration priors, filter strategies, and skill patches
    (`ArtifactStore`) whose promotion requires BOTH independent non-LLM verification
    AND sequential causal evidence (`tau_AIPW > 0` and anytime-valid Catoni-AIPW
    e-value >= 1/alpha), with automatic context scoping on negative causal transfer
    and ATMS counterfactual rollback when upstream assumptions are invalidated.

Mathematical Guarantees (pure Python stdlib — zero mandatory NumPy dependency):
1. Tobit-Imputed Cross-Fitted Doubly Robust AIPW (Robins-Rotnitzky-Zhao / Chernozhukov
   DML): nuisance outcome models `mu_0^(<t), mu_1^(<t)` and propensity `e^(<t)` are
   strictly fit on past rounds `< t`, preserving predictability and double robustness
   under batch/plate/selection confounding and detection-limit censoring.
2. Predictable Catoni-Style Anytime-Valid Causal Supermartingale (Wang & Ramdas 2023;
   Waudby-Smith & Ramdas 2024): controls false promotion of confounded placebo
   experiences at level <= alpha under arbitrary adaptive stopping without Gaussianity.
3. Context Transportability & Negative-Transfer Guard (Pearl/Bareinboim CATE scoping +
   Shiryaev-Roberts Causal Harm e-Process): detects tau(r | context_new) < 0 and
   automatically restricts procedural reuse to proven beneficial contexts.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import statistics
from typing import Any, Callable

def _mills_ratio(z: float) -> float:
    """Inverse Mills ratio r(z) = phi(z) / Phi(z) > 0, numerically stable across all real z."""
    if z >= -6.0:
        cdf = 0.5 * math.erfc(-z / math.sqrt(2.0))
        pdf = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
        return pdf / max(cdf, 1e-300)
    neg_z = -z
    inv = 1.0 / neg_z
    inv2 = inv * inv
    return neg_z / (1.0 - inv2 / (1.0 + 2.0 * inv2 / (1.0 + 3.0 * inv2)))
from .artifact_store import ArtifactStore, ScientificArtifact, UtilityGateEvaluation, VerificationReceipt
from .epistemic import EpistemicEngine
from .journal import ScientificJournal, digest as canonical_digest
from .lineage import LineageGraph


# ---------------------------------------------------------------------------
# Pure-Python Linear Algebra & Nuisance Models (Zero Mandatory NumPy)
# ---------------------------------------------------------------------------
def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve A x = b via Gaussian elimination with partial pivoting (pure Python)."""
    n = len(b)
    if n == 0:
        return []
    aug = [list(a[i]) + [float(b[i])] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            aug[col][col] = 1e-12
        elif pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        diag = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= diag
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if abs(factor) < 1e-15:
                continue
            for j in range(col, n + 1):
                aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def _fit_ridge(features: list[list[float]], targets: list[float], ridge: float = 1.0) -> list[float]:
    """Fit intercept + linear weights via L2-regularized least squares."""
    if not features or not targets:
        return [0.0]
    dim = len(features[0])
    p = dim + 1  # bias term at index 0
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for row, y in zip(features, targets):
        vec = [1.0] + [float(v) for v in row]
        for i in range(p):
            vi = vec[i]
            xty[i] += vi * float(y)
            for j in range(i, p):
                xtx[i][j] += vi * vec[j]
    for i in range(p):
        for j in range(i):
            xtx[i][j] = xtx[j][i]
        # Regularize feature weights (tiny ridge on intercept for numerical safety)
        xtx[i][i] += (1e-6 if i == 0 else float(ridge))
    return _solve_linear_system(xtx, xty)


def _predict_linear(weights: list[float], feat: list[float]) -> float:
    if not weights:
        return 0.0
    total = float(weights[0])
    for w, v in zip(weights[1:], feat):
        total += float(w) * float(v)
    return total


def _sigmoid(z: float) -> float:
    if z >= 30.0:
        return 1.0 - 1e-13
    if z <= -30.0:
        return 1e-13
    return 1.0 / (1.0 + math.exp(-z))


def _fit_logistic_propensity(
    features: list[list[float]],
    treatments: list[int],
    ridge: float = 1.5,
    max_iter: int = 18,
) -> list[float]:
    """Fit L2-regularized logistic regression P(A=1 | X, Z) via damped Newton-IRLS."""
    n = len(treatments)
    if n == 0:
        return [0.0]
    dim = len(features[0]) if features else 0
    p = dim + 1
    p_bar = max(0.05, min(0.95, sum(int(a) for a in treatments) / float(n)))
    weights = [math.log(p_bar / (1.0 - p_bar))] + [0.0] * dim
    if dim == 0 or sum(treatments) == 0 or sum(treatments) == n:
        return weights

    for _ in range(max_iter):
        h = [[0.0] * p for _ in range(p)]
        g = [0.0] * p
        for row, a in zip(features, treatments):
            vec = [1.0] + [float(v) for v in row]
            prob = _sigmoid(sum(w * v for w, v in zip(weights, vec)))
            w_ii = max(1e-6, prob * (1.0 - prob))
            err = float(a) - prob
            for i in range(p):
                g[i] += err * vec[i]
                for j in range(i, p):
                    h[i][j] += w_ii * vec[i] * vec[j]
        for i in range(p):
            for j in range(i):
                h[i][j] = h[j][i]
            reg = 1e-4 if i == 0 else float(ridge)
            h[i][i] += reg
            g[i] -= reg * weights[i]
        step = _solve_linear_system(h, g)
        max_delta = max((abs(s) for s in step), default=0.0)
        scale = 1.0 if max_delta <= 2.0 else (2.0 / max_delta)
        for i in range(p):
            weights[i] += scale * step[i]
        if max_delta < 1e-5:
            break
    return weights


def _tobit_impute_outcome(
    *,
    outcome: float,
    censor_flag: str | None,
    censor_bound: float | None,
    pred_mean: float,
    pred_std: float,
) -> float:
    """Replace right/left-censored outcomes with exact Tobit conditional expectation E[Y* | Y_obs, c, X, Z]."""
    if censor_flag not in {"right", "left"}:
        return float(outcome)
    sigma = max(1e-3, float(pred_std))
    bound = float(outcome if censor_bound is None else censor_bound)
    z = (bound - float(pred_mean)) / sigma
    if censor_flag == "right":
        # E[Y* | Y* >= bound] = mu + sigma * phi(z) / (1 - Phi(z)) = mu + sigma * mills_ratio(-z)
        return float(pred_mean) + sigma * _mills_ratio(-z)
    # Left-censored: E[Y* | Y* <= bound] = mu - sigma * phi(z) / Phi(z) = mu - sigma * mills_ratio(z)
    return float(pred_mean) - sigma * _mills_ratio(z)


def _catoni_phi(u: float) -> float:
    """Wang & Ramdas (2023) exact Catoni influence function satisfying exp(phi(u)) <= 1 + u + u^2/2 for all u in R."""
    if u >= 0.0:
        return math.log1p(u + 0.5 * u * u)
    return -math.log1p(-u + 0.5 * u * u)


def _canonical_context_key(context: dict[str, Any]) -> str:
    if not context:
        return "default"
    parts = [f"{k}={context[k]}" for k in sorted(context.keys())]
    return "|".join(parts)


# ---------------------------------------------------------------------------
# Layer 1 (Working) & Layer 2 (Episodic Causal Tuple) Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class WorkingMemoryState:
    """Layer 1: Transient per-round scratchpad. Flushed at round end; NEVER directly reused as truth."""

    iteration: int = 0
    goal: str = ""
    shortlist_ids: list[str] = field(default_factory=list)
    tool_receipts: list[dict[str, Any]] = field(default_factory=list)
    active_experience_ids: list[str] = field(default_factory=list)
    scratch_notes: list[str] = field(default_factory=list)
    active_context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "WorkingMemoryState":
        return cls(
            iteration=int(raw.get("iteration", 0)),
            goal=str(raw.get("goal", "")),
            shortlist_ids=[str(x) for x in (raw.get("shortlist_ids") or [])],
            tool_receipts=list(raw.get("tool_receipts") or []),
            active_experience_ids=[str(x) for x in (raw.get("active_experience_ids") or [])],
            scratch_notes=[str(x) for x in (raw.get("scratch_notes") or [])],
            active_context=dict(raw.get("active_context") or {}),
        )


@dataclass
class CausalObservationTuple:
    """Layer 2: Immutable episodic causal tuple for doubly robust experience evaluation."""

    tuple_id: str
    round_index: int
    experience_id: str
    treatment: int  # 1 = experience applied, 0 = control / baseline
    outcome: float
    censor_flag: str | None = None  # None | "right" | "left"
    censor_bound: float | None = None
    covariates: list[float] = field(default_factory=list)
    confounders: list[float] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)
    logged_propensity: float | None = None
    assumptions: set[str] = field(default_factory=set)
    source_receipt_sha256: str = ""
    active: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.treatment = 1 if int(self.treatment) != 0 else 0
        if self.censor_flag not in {None, "right", "left"}:
            raise ValueError(f"Unsupported censor_flag: {self.censor_flag!r}")
        if not self.source_receipt_sha256:
            self.source_receipt_sha256 = canonical_digest(
                {
                    "tuple_id": self.tuple_id,
                    "round_index": self.round_index,
                    "experience_id": self.experience_id,
                    "treatment": self.treatment,
                    "outcome": self.outcome,
                }
            )

    def combined_features(self) -> list[float]:
        return [float(x) for x in self.covariates] + [float(z) for z in self.confounders]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tuple_id": self.tuple_id,
            "round_index": self.round_index,
            "experience_id": self.experience_id,
            "treatment": self.treatment,
            "outcome": self.outcome,
            "censor_flag": self.censor_flag,
            "censor_bound": self.censor_bound,
            "covariates": list(self.covariates),
            "confounders": list(self.confounders),
            "context": dict(self.context),
            "logged_propensity": self.logged_propensity,
            "assumptions": sorted(self.assumptions),
            "source_receipt_sha256": self.source_receipt_sha256,
            "active": self.active,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CausalObservationTuple":
        return cls(
            tuple_id=str(raw["tuple_id"]),
            round_index=int(raw["round_index"]),
            experience_id=str(raw["experience_id"]),
            treatment=int(raw["treatment"]),
            outcome=float(raw["outcome"]),
            censor_flag=raw.get("censor_flag"),
            censor_bound=None if raw.get("censor_bound") is None else float(raw["censor_bound"]),
            covariates=[float(v) for v in (raw.get("covariates") or [])],
            confounders=[float(v) for v in (raw.get("confounders") or [])],
            context=dict(raw.get("context") or {}),
            logged_propensity=None if raw.get("logged_propensity") is None else float(raw["logged_propensity"]),
            assumptions=set(raw.get("assumptions") or []),
            source_receipt_sha256=str(raw.get("source_receipt_sha256") or ""),
            active=bool(raw.get("active", True)),
            metadata=dict(raw.get("metadata") or {}),
        )


@dataclass
class CausalEffectEstimate:
    """Layer 3: Doubly Robust Sequential Causal Effect & Context Transportability Assessment."""

    experience_id: str
    n_total: int
    n_treated: int
    n_control: int
    naive_diff: float
    ipw_ate: float
    aipw_ate: float
    aipw_se: float
    causal_e_value: float
    harm_sr_e_value: float
    alpha: float
    decision: str  # CAUSALLY_SUPPORTED | NEGATIVE_TRANSFER_HARMFUL | CONFOUNDED_OR_INCONCLUSIVE
    context_cates: dict[str, dict[str, Any]] = field(default_factory=dict)
    beneficial_contexts: list[str] = field(default_factory=list)
    harmful_contexts: list[str] = field(default_factory=list)
    confounding_gap: float = 0.0  # |naive_diff - aipw_ate|

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Three-Class Typed Scientific Artifact Schemas (Layer 3/4 Persistent Truth)
# ---------------------------------------------------------------------------
# Scientific discoveries are NEVER transferred as free-form LLM prose and NEVER
# baked into un-retractable neural network weights. Every reusable discovery is
# stored in `ArtifactStore` as one of three SHA-256 content-addressed,
# ATMS-revocable typed artifacts:
#   1. QuantitativePriorArtifact  -> pluggable WorldModel residual prior & calibration
#   2. CausalClaimArtifact        -> structured AIPW/CATE causal mechanism + scope map
#   3. HeavyCLISkillArtifact      -> verified deterministic executable verification skill


def _average_ranks_py(values: list[float]) -> list[float]:
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(values[order[j + 1]] - values[order[i]]) <= 1e-12:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def _pearson_py(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 1e-12 or vy <= 1e-12:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(vx * vy)


def _spearman_py(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 3:
        return 0.0
    return _pearson_py(_average_ranks_py(xs), _average_ranks_py(ys))


def _cosine_py(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    na = math.sqrt(sum(v * v for v in a))
    nb = math.sqrt(sum(v * v for v in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def _feature_distribution_summary(vectors: list[list[float]]) -> tuple[list[float], list[float]]:
    """Compute diagonal feature-space centroid and per-dimension standard deviation (unlabeled)."""
    if not vectors:
        return [], []
    dim = len(vectors[0])
    n = float(len(vectors))
    centroid = [sum(float(v[d]) for v in vectors) / n for d in range(dim)]
    scales: list[float] = []
    for d in range(dim):
        var = sum((float(v[d]) - centroid[d]) ** 2 for v in vectors) / n
        scales.append(max(0.25, math.sqrt(max(0.0, var))))
    return centroid, scales


def _diagonal_bhattacharyya_overlap(
    mu_a: list[float],
    sd_a: list[float],
    mu_b: list[float],
    sd_b: list[float],
) -> float:
    """Continuous feature-manifold overlap in (0, 1] via average per-dim Bhattacharyya coefficient.

    Dimension-normalized so similarity remains well-calibrated across 5D–50D feature spaces
    without requiring manual task/context labels.
    """
    if not mu_a or len(mu_a) != len(mu_b):
        return 0.0
    dim = len(mu_a)
    bc_log_sum = 0.0
    for d in range(dim):
        va = max(0.0625, float(sd_a[d]) ** 2) if d < len(sd_a) else 1.0
        vb = max(0.0625, float(sd_b[d]) ** 2) if d < len(sd_b) else 1.0
        v_avg = 0.5 * (va + vb)
        diff2 = (float(mu_a[d]) - float(mu_b[d])) ** 2
        bd_d = 0.25 * (diff2 / max(1e-8, va + vb)) + 0.5 * math.log(max(1e-8, v_avg / math.sqrt(va * vb)))
        bc_log_sum -= bd_d
    return math.exp(max(-10.0, bc_log_sum / float(dim)))


@dataclass
class QuantitativePriorArtifact:
    """Artifact Class 1: Certified quantitative residual prior / calibration object for WorldModels."""

    prior_id: str
    source_task_id: str
    feature_schema_sha256: str
    weights: list[float]
    intercept: float = 0.0
    feature_centroid: list[float] = field(default_factory=list)
    feature_scales: list[float] = field(default_factory=list)
    cv_spearman: float = 0.0
    causal_e_value: float = 1.0
    n_observations: int = 0
    domain_signature: dict[str, Any] = field(default_factory=dict)
    excluded_centroids: list[list[float]] = field(default_factory=list)
    excluded_contexts: list[str] = field(default_factory=list)
    artifact_kind: str = "quantitative_prior"

    def predict(self, x_vec: list[float]) -> float:
        if len(x_vec) != len(self.weights):
            return 0.0
        return float(self.intercept) + sum(float(w) * float(x) for w, x in zip(self.weights, x_vec))

    def feature_overlap_similarity(self, target_centroid: list[float], target_scales: list[float]) -> float:
        if not self.feature_centroid or not target_centroid or len(self.feature_centroid) != len(target_centroid):
            return 0.5
        base_sim = _diagonal_bhattacharyya_overlap(
            self.feature_centroid,
            self.feature_scales or [1.0] * len(self.feature_centroid),
            target_centroid,
            target_scales or [1.0] * len(target_centroid),
        )
        # Continuous repulsion from any previously observed negative-transfer centroids
        if self.excluded_centroids:
            max_excl_sim = max(
                _diagonal_bhattacharyya_overlap(
                    ec,
                    self.feature_scales or [1.0] * len(ec),
                    target_centroid,
                    target_scales or [1.0] * len(target_centroid),
                )
                for ec in self.excluded_centroids
                if len(ec) == len(target_centroid)
            )
            if max_excl_sim >= 0.80:
                base_sim *= max(0.0, 1.0 - (max_excl_sim - 0.75) / 0.25)
        return max(0.0, min(1.0, base_sim))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "QuantitativePriorArtifact":
        return cls(
            prior_id=str(raw["prior_id"]),
            source_task_id=str(raw["source_task_id"]),
            feature_schema_sha256=str(raw["feature_schema_sha256"]),
            weights=[float(v) for v in (raw.get("weights") or [])],
            intercept=float(raw.get("intercept", 0.0)),
            feature_centroid=[float(v) for v in (raw.get("feature_centroid") or [])],
            feature_scales=[float(v) for v in (raw.get("feature_scales") or [])],
            cv_spearman=float(raw.get("cv_spearman", 0.0)),
            causal_e_value=float(raw.get("causal_e_value", 1.0)),
            n_observations=int(raw.get("n_observations", 0)),
            domain_signature=dict(raw.get("domain_signature") or {}),
            excluded_centroids=[[float(v) for v in c] for c in (raw.get("excluded_centroids") or [])],
            excluded_contexts=[str(s) for s in (raw.get("excluded_contexts") or [])],
            artifact_kind=str(raw.get("artifact_kind", "quantitative_prior")),
        )


@dataclass
class CausalClaimArtifact:
    """Artifact Class 2: Structured causal mechanism claim with AIPW certificate & CATE scope map."""

    claim_id: str
    experience_id: str
    predicate_description: str
    metric: str
    direction: str
    aipw_ate: float
    aipw_se: float
    causal_e_value: float
    beneficial_contexts: list[str] = field(default_factory=list)
    harmful_contexts: list[str] = field(default_factory=list)
    context_cates: dict[str, Any] = field(default_factory=dict)
    artifact_kind: str = "causal_claim"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HeavyCLISkillArtifact:
    """Artifact Class 3: Verified deterministic Heavy-CLI executable skill contract."""

    skill_id: str
    entrypoint: str
    describe_sha256: str
    domain: str
    verification_tier: str = "verified_cli"
    passed_cases: int = 0
    total_cases: int = 0
    applicable_modalities: list[str] = field(default_factory=list)
    artifact_kind: str = "heavy_cli_skill"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fit_quantitative_prior_pure_stdlib(
    *,
    prior_id: str,
    source_task_id: str,
    feature_schema_sha256: str,
    features: list[list[float]],
    outcomes: list[float],
    ridge: float = 4.0,
    domain_signature: dict[str, Any] | None = None,
) -> QuantitativePriorArtifact:
    """Fit a standardized linear quantitative prior & 4-fold OOF Spearman strictly in pure Python stdlib."""
    n = len(outcomes)
    dim = len(features[0]) if features else 0
    centroid, scales = _feature_distribution_summary(features)
    if n < 6 or dim == 0:
        return QuantitativePriorArtifact(
            prior_id=prior_id,
            source_task_id=source_task_id,
            feature_schema_sha256=feature_schema_sha256,
            weights=[0.0] * dim,
            intercept=0.0,
            feature_centroid=centroid,
            feature_scales=scales,
            cv_spearman=0.0,
            causal_e_value=1.0,
            n_observations=n,
            domain_signature=dict(domain_signature or {}),
        )

    y_mean = sum(outcomes) / float(n)
    y_sd = statistics.pstdev(outcomes) if n >= 2 else 1.0
    if y_sd <= 1e-8:
        y_sd = 1.0
    y_z = [(y - y_mean) / y_sd for y in outcomes]

    coef = _fit_ridge(features, y_z, ridge=ridge)
    intercept = float(coef[0])
    weights = [float(v) for v in coef[1:]]
    preds = [intercept + sum(w * x for w, x in zip(weights, row)) for row in features]
    p_sd = statistics.pstdev(preds) if len(preds) >= 2 else 1.0
    if p_sd > 1e-8:
        intercept /= p_sd
        weights = [w / p_sd for w in weights]

    k_folds = min(4, max(2, n // 3))
    oof_preds = [0.0] * n
    for fold in range(k_folds):
        tr_x = [features[i] for i in range(n) if i % k_folds != fold]
        tr_y = [y_z[i] for i in range(n) if i % k_folds != fold]
        if len(tr_x) < 3:
            continue
        cf = _fit_ridge(tr_x, tr_y, ridge=ridge)
        for i in range(n):
            if i % k_folds == fold:
                oof_preds[i] = float(cf[0]) + sum(float(w) * float(x) for w, x in zip(cf[1:], features[i]))
    cv_rho = _spearman_py(oof_preds, y_z)

    return QuantitativePriorArtifact(
        prior_id=prior_id,
        source_task_id=source_task_id,
        feature_schema_sha256=feature_schema_sha256,
        weights=weights,
        intercept=intercept,
        feature_centroid=centroid,
        feature_scales=scales,
        cv_spearman=round(cv_rho, 4),
        causal_e_value=1.0,
        n_observations=n,
        domain_signature=dict(domain_signature or {}),
    )


# ---------------------------------------------------------------------------
# Causal Experience Inference Engine (Cross-Fitted Tobit-AIPW + Catoni e-Value)
# ---------------------------------------------------------------------------
class CausalExperienceEngine:
    """Sequential Doubly Robust Causal Inference for Experience Accumulation & Reuse.

    Evaluates whether applying a reusable experience/rule/skill `r` genuinely causes
    scientific improvement (`tau(r) > 0`), or whether observed gains were induced by
    batch/database/selection confounding (`Z_t`), and tracks context-specific CATE
    transportability to block cross-species/cross-instrument negative transfer.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        propensity_clip: float = 0.08,
        ridge_outcome: float = 0.20,
        ridge_propensity: float = 0.25,
        min_warmup_samples: int = 6,
    ) -> None:
        self.alpha = max(1e-4, min(0.25, float(alpha)))
        self.propensity_clip = max(0.02, min(0.25, float(propensity_clip)))
        self.ridge_outcome = max(1e-3, float(ridge_outcome))
        self.ridge_propensity = max(1e-3, float(ridge_propensity))
        self.min_warmup_samples = max(2, int(min_warmup_samples))
        self.tuples: list[CausalObservationTuple] = []

    def add_tuple(self, obs: CausalObservationTuple) -> None:
        self.tuples.append(obs)

    def _sequential_influence_scores(
        self,
        rows: list[CausalObservationTuple],
    ) -> tuple[list[float], list[float], list[int], dict[str, float]]:
        """Compute strictly past-fitted Tobit-AIPW and IPW scores in chronological round order.

        Returns `(aipw_scores, ipw_scores, round_indices, warmup_prior)` aligned per scored tuple,
        where `warmup_prior` contains strictly F_0-measurable `(init_mean, init_var)` estimated
        solely from the unscored warmup prefix (never peeking at scored observations).
        """
        if not rows:
            return [], [], [], {"init_mean": 0.0, "init_var": 1.0}
        ordered = sorted(rows, key=lambda r: (int(r.round_index), r.tuple_id))
        rounds_sorted = sorted({int(r.round_index) for r in ordered})
        # Check if multiple distinct rounds exist; if all in 1 round, use sequential online prefix cross-fitting
        use_round_blocks = len(rounds_sorted) >= 2

        aipw_scores: list[float] = []
        ipw_scores: list[float] = []
        scored_rounds: list[int] = []
        warmup_prior: dict[str, float] = {"init_mean": 0.0, "init_var": 1.0}
        warmup_captured = False

        # Standardize feature dimension safely across heterogeneous rows
        max_dim = max((len(r.combined_features()) for r in ordered), default=0)

        def _pad(r: CausalObservationTuple) -> list[float]:
            v = r.combined_features()
            if len(v) < max_dim:
                return v + [0.0] * (max_dim - len(v))
            return v[:max_dim]

        def _fit_nuisances(past: list[CausalObservationTuple]):
            past_t = [r for r in past if r.treatment == 1]
            past_c = [r for r in past if r.treatment == 0]
            all_y = [float(r.outcome) for r in past]
            global_mean = statistics.fmean(all_y) if all_y else 0.0
            global_sd = statistics.pstdev(all_y) if len(all_y) >= 2 else 1.0
            global_sd = max(0.25, global_sd)

            if len(past_t) >= 2:
                w1 = _fit_ridge([_pad(r) for r in past_t], [float(r.outcome) for r in past_t], ridge=self.ridge_outcome)
                res1 = [float(r.outcome) - _predict_linear(w1, _pad(r)) for r in past_t]
                sd1 = max(0.15, statistics.pstdev(res1) if len(res1) >= 2 else global_sd)
            else:
                m1 = statistics.fmean([float(r.outcome) for r in past_t]) if past_t else global_mean
                w1, sd1 = [m1] + [0.0] * max_dim, global_sd

            if len(past_c) >= 2:
                w0 = _fit_ridge([_pad(r) for r in past_c], [float(r.outcome) for r in past_c], ridge=self.ridge_outcome)
                res0 = [float(r.outcome) - _predict_linear(w0, _pad(r)) for r in past_c]
                sd0 = max(0.15, statistics.pstdev(res0) if len(res0) >= 2 else global_sd)
            else:
                m0 = statistics.fmean([float(r.outcome) for r in past_c]) if past_c else global_mean
                w0, sd0 = [m0] + [0.0] * max_dim, global_sd

            w_prop = _fit_logistic_propensity(
                [_pad(r) for r in past],
                [int(r.treatment) for r in past],
                ridge=self.ridge_propensity,
            )
            return w1, sd1, w0, sd0, w_prop

        def _estimate_warmup_prior(past: list[CausalObservationTuple], nuis) -> dict[str, float]:
            w1, sd1, w0, sd0, w_prop = nuis
            # Strictly F_0-measurable preliminary ATE & unbiased AIPW influence variance from warmup rows only
            n_t_w = sum(1 for r in past if r.treatment == 1)
            n_c_w = sum(1 for r in past if r.treatment == 0)
            p_dim = max_dim + 1
            dof1 = float(n_t_w) / float(max(1, n_t_w - p_dim)) if n_t_w > 1 else 1.5
            dof0 = float(n_c_w) / float(max(1, n_c_w - p_dim)) if n_c_w > 1 else 1.5
            var1 = (sd1 * sd1) * min(3.0, max(1.0, dof1))
            var0 = (sd0 * sd0) * min(3.0, max(1.0, dof0))
            e_vals: list[float] = []
            tau_hats: list[float] = []
            any_unlogged = False
            for r in past:
                feat = _pad(r)
                tau_hats.append(_predict_linear(w1, feat) - _predict_linear(w0, feat))
                if r.logged_propensity is not None:
                    e_i = float(r.logged_propensity)
                else:
                    any_unlogged = True
                    e_i = _sigmoid(_predict_linear(w_prop, feat))
                e_vals.append(max(self.propensity_clip, min(1.0 - self.propensity_clip, e_i)))
            mean_inv_e = statistics.fmean([1.0 / e for e in e_vals]) if e_vals else 2.0
            mean_inv_1me = statistics.fmean([1.0 / (1.0 - e) for e in e_vals]) if e_vals else 2.0
            prop_guard = (1.0 + 6.0 / float(max(1, len(past)))) if any_unlogged else 1.0
            est_var = max(0.25, ((var1 * mean_inv_e) + (var0 * mean_inv_1me)) * prop_guard)
            est_mean = statistics.fmean(tau_hats) if tau_hats else 0.0
            return {"init_mean": float(est_mean), "init_var": float(est_var)}

        def _score_row(r: CausalObservationTuple, nuis) -> tuple[float, float]:
            w1, sd1, w0, sd0, w_prop = nuis
            feat = _pad(r)
            mu1 = _predict_linear(w1, feat)
            mu0 = _predict_linear(w0, feat)
            if r.logged_propensity is not None:
                e_hat = float(r.logged_propensity)
            else:
                e_hat = _sigmoid(_predict_linear(w_prop, feat))
            e_hat = max(self.propensity_clip, min(1.0 - self.propensity_clip, e_hat))

            y_eff = _tobit_impute_outcome(
                outcome=r.outcome,
                censor_flag=r.censor_flag,
                censor_bound=r.censor_bound,
                pred_mean=mu1 if r.treatment == 1 else mu0,
                pred_std=sd1 if r.treatment == 1 else sd0,
            )
            if r.treatment == 1:
                psi = (mu1 - mu0) + (y_eff - mu1) / e_hat
                ipw = y_eff / e_hat
            else:
                psi = (mu1 - mu0) - (y_eff - mu0) / (1.0 - e_hat)
                ipw = -y_eff / (1.0 - e_hat)
            return float(psi), float(ipw)

        if use_round_blocks:
            past_rows: list[CausalObservationTuple] = []
            # Observational confounding needs slightly more warmup samples before betting than logged randomization
            all_logged = all(r.logged_propensity is not None for r in ordered)
            eff_warmup = self.min_warmup_samples if all_logged else max(10, self.min_warmup_samples)
            for rd in rounds_sorted:
                curr = [r for r in ordered if int(r.round_index) == rd]
                if len(past_rows) >= eff_warmup and any(r.treatment == 1 for r in past_rows) and any(
                    r.treatment == 0 for r in past_rows
                ):
                    nuis = _fit_nuisances(past_rows)
                    if not warmup_captured:
                        warmup_prior = _estimate_warmup_prior(past_rows, nuis)
                        warmup_captured = True
                    for r in curr:
                        psi, ipw = _score_row(r, nuis)
                        aipw_scores.append(psi)
                        ipw_scores.append(ipw)
                        scored_rounds.append(rd)
                past_rows.extend(curr)
        else:
            # Single-round fallback: strict leave-future-out online prefix cross-fitting
            for idx, r in enumerate(ordered):
                past_rows = ordered[:idx]
                if len(past_rows) >= self.min_warmup_samples and any(x.treatment == 1 for x in past_rows) and any(
                    x.treatment == 0 for x in past_rows
                ):
                    nuis = _fit_nuisances(past_rows)
                    if not warmup_captured:
                        warmup_prior = _estimate_warmup_prior(past_rows, nuis)
                        warmup_captured = True
                    psi, ipw = _score_row(r, nuis)
                    aipw_scores.append(psi)
                    ipw_scores.append(ipw)
                    scored_rounds.append(int(r.round_index))

        return aipw_scores, ipw_scores, scored_rounds, warmup_prior

    @staticmethod
    def _sequential_catoni_e_values(
        scores: list[float],
        rounds: list[int],
        *,
        alpha: float = 0.05,
        init_mean: float = 0.0,
        init_var: float | None = None,
    ) -> tuple[float, float]:
        """Compute anytime-valid ONS-Catoni support e-value and harm e-value.

        Implements a strictly F_{t-1}-predictable convex mixture of an Online Newton Step
        (ONS; Cutkosky & Orabona 2018; Waudby-Smith & Ramdas 2024, JRSS-B) adaptive Catoni
        betting martingale and a 4-point scale-invariant predictable Catoni grid:
            e_t(lambda_t) = exp(phi_Catoni(lambda_t * X_t)) / (1 + 0.5 * lambda_t^2 * v_pred_t)
        where v_pred_t is an F_{t-1}-measurable second-moment upper guard initialized strictly
        from the unscored warmup prefix (never peeking at scored samples).

        By Doob's Optional Stopping Theorem and Ville's inequality, stopping the martingale at
        the first threshold crossing tau = inf{t: M_t >= 1/alpha} preserves E_{H0}[M_{tau^T}] <= 1
        and P_{H0}(exists t <= T: M_t >= 1/alpha) <= alpha while eliminating first-round waste
        and fixed-lambda power loss on moderate 0.19-0.35 SD biological effects.
        """
        if not scores:
            return 1.0, 1.0

        thresh = 1.0 / max(1e-4, float(alpha))
        v0 = max(0.25, float(init_var) if (init_var is not None and math.isfinite(init_var) and init_var > 0.0) else 1.0)
        sd0 = math.sqrt(v0)
        grid_c = (0.06, 0.13, 0.22, 0.34)
        weights = (0.40, 0.15, 0.15, 0.15, 0.15)  # 40% ONS adaptive + 60% predictable scale-invariant grid
        ons_step = 2.0 / (2.0 - math.log(3.0))

        def _run_ons_catoni_stream(signed_scores: list[float], prior_m: float) -> tuple[float, list[float]]:
            """Run ONS + predictable Catoni mixture on signed_scores; returns (stopped_e, per_step_mix_ratios)."""
            log_m = [0.0] * 5
            eta_ons = max(0.0, min(0.28, 0.40 * prior_m / max(sd0, 1e-6))) if prior_m > 0.0 else 0.0
            a_ons = 1.0
            # Running Welford moments initialized with weak strictly F_0-measurable prior (n0=6)
            n_eff = 6.0
            mean_run = 0.0
            m2_run = 6.0 * v0
            stopped_val: float | None = None
            prev_mix = 1.0
            step_ratios: list[float] = []

            for x_i in signed_scores:
                # Strictly F_{t-1}-measurable second-moment upper guard (chi-square small-sample inflation)
                var_hat = m2_run / max(n_eff - 1.0, 1.0)
                v_pred = max(0.20, var_hat * (1.0 + 5.0 / max(n_eff, 1.0)))
                sd_pred = math.sqrt(v_pred)

                lams = (
                    eta_ons / sd_pred,
                    grid_c[0] / sd_pred,
                    grid_c[1] / sd_pred,
                    grid_c[2] / sd_pred,
                    grid_c[3] / sd_pred,
                )
                for k, lam in enumerate(lams):
                    if lam > 1e-9:
                        inc = _catoni_phi(lam * x_i) - math.log1p(0.5 * lam * lam * v_pred)
                        log_m[k] = max(-35.0, min(45.0, log_m[k] + inc))

                cur_mix = sum(w * math.exp(min(40.0, lm)) for w, lm in zip(weights, log_m))
                step_ratios.append(cur_mix / max(prev_mix, 1e-12))
                prev_mix = cur_mix
                if stopped_val is None and cur_mix >= thresh:
                    stopped_val = cur_mix

                # Update ONS bet & running variance STRICTLY AFTER scoring x_i (F_t-measurable for t+1)
                z_i = max(-3.0, min(3.0, x_i / sd_pred))
                denom = max(0.25, 1.0 + eta_ons * z_i)
                grad = z_i / denom
                a_ons += grad * grad
                eta_ons = max(0.0, min(0.40, eta_ons + ons_step * (grad / a_ons)))

                n_eff += 1.0
                delta = x_i - mean_run
                mean_run += delta / n_eff
                delta2 = x_i - mean_run
                m2_run += delta * delta2

            final_mix = sum(w * math.exp(min(40.0, lm)) for w, lm in zip(weights, log_m))
            return float(stopped_val if stopped_val is not None else final_mix), step_ratios

        # 1. Support anytime-valid stopped ONS-Catoni e-value (H0: tau <= 0 vs H1: tau > 0)
        m_sup, _ = _run_ons_catoni_stream([float(s) for s in scores], init_mean)

        # 2. Negative-transfer harm e-value: valid 50/50 convex blend of
        #    (a) ONS-Catoni mixture on -scores (optimal for persistent harm in a new context), and
        #    (b) round-grouped Shiryaev-Roberts changepoint mixture (optimal for mid-campaign harm onset).
        neg_scores = [-float(s) for s in scores]
        m_neg_ons, _ = _run_ons_catoni_stream(neg_scores, -init_mean)

        unique_rounds = sorted(set(rounds))
        round_groups: list[list[float]] = []
        if len(unique_rounds) >= 2:
            for rd in unique_rounds:
                vals = [-float(s) for s, r in zip(scores, rounds) if r == rd]
                if vals:
                    round_groups.append(vals)
        else:
            chunk = max(1, min(4, len(scores) // 3 or 1))
            for i in range(0, len(scores), chunk):
                vals = [-float(s) for s in scores[i : i + chunk]]
                if vals:
                    round_groups.append(vals)

        sr_harm_sum = 0.0
        past_neg: list[float] = []
        for grp in round_groups:
            n_past = len(past_neg)
            if n_past >= 3:
                prev_mean = statistics.fmean(past_neg)
                prev_var = statistics.variance(past_neg)
                v_pred = max(0.15, prev_var * (1.0 + 3.5 / float(n_past)))
            else:
                prev_mean = -init_mean
                v_pred = v0
            sd_pred = math.sqrt(v_pred)
            shrink = float(n_past + 4) / float(n_past + 10)
            lam_neg = (
                max(0.08 / sd_pred, min(0.50 / sd_pred, shrink * prev_mean / v_pred))
                if prev_mean > 0.0
                else (0.14 / sd_pred)
            )
            log_round_neg = 0.0
            for x_i in grp:
                log_round_neg += _catoni_phi(lam_neg * x_i) - math.log1p(0.5 * lam_neg * lam_neg * v_pred)
            e_round_neg = math.exp(max(-25.0, min(25.0, log_round_neg)))
            sr_harm_sum = min(1e12, (sr_harm_sum + 1.0) * e_round_neg)
            past_neg.extend(grp)

        e_harm_sr = sr_harm_sum / float(max(1, len(round_groups)))
        e_harm = 0.5 * m_neg_ons + 0.5 * e_harm_sr
        return float(m_sup), float(e_harm)

    def evaluate_experience(
        self,
        experience_id: str,
        *,
        context_filter: dict[str, Any] | None = None,
    ) -> CausalEffectEstimate:
        """Compute Doubly Robust AIPW ATE, anytime-valid causal e-value, and context CATE map."""
        rows = [
            r
            for r in self.tuples
            if r.active
            and r.experience_id == experience_id
            and (
                not context_filter
                or all(r.context.get(k) == v for k, v in context_filter.items())
            )
        ]
        treated = [r for r in rows if r.treatment == 1]
        control = [r for r in rows if r.treatment == 0]
        n_total = len(rows)
        n_t = len(treated)
        n_c = len(control)

        naive_diff = (
            (statistics.fmean([r.outcome for r in treated]) - statistics.fmean([r.outcome for r in control]))
            if (treated and control)
            else 0.0
        )

        aipw_scores, ipw_scores, scored_rounds, warmup_prior = self._sequential_influence_scores(rows)
        if aipw_scores:
            aipw_ate = statistics.fmean(aipw_scores)
            aipw_sd = statistics.pstdev(aipw_scores) if len(aipw_scores) >= 2 else abs(aipw_ate)
            aipw_se = aipw_sd / math.sqrt(len(aipw_scores))
            ipw_ate = statistics.fmean(ipw_scores)
            m_sup, e_harm = self._sequential_catoni_e_values(
                aipw_scores,
                scored_rounds,
                alpha=self.alpha,
                init_mean=warmup_prior["init_mean"],
                init_var=warmup_prior["init_var"],
            )
        else:
            aipw_ate = 0.0
            aipw_se = float("inf")
            ipw_ate = 0.0
            m_sup, e_harm = 1.0, 1.0

        thresh = 1.0 / self.alpha
        if e_harm >= thresh and aipw_ate < 0.0:
            decision = "NEGATIVE_TRANSFER_HARMFUL"
        elif m_sup >= thresh and aipw_ate > 0.0:
            decision = "CAUSALLY_SUPPORTED"
        else:
            decision = "CONFOUNDED_OR_INCONCLUSIVE"

        # Context-stratified CATE & transportability analysis (only at top level, non-recursive)
        context_cates: dict[str, dict[str, Any]] = {}
        beneficial_contexts: list[str] = []
        harmful_contexts: list[str] = []
        if context_filter is None and rows:
            by_ctx: dict[str, list[CausalObservationTuple]] = {}
            for r in rows:
                ck = _canonical_context_key(r.context)
                by_ctx.setdefault(ck, []).append(r)
            for ck, c_rows in sorted(by_ctx.items()):
                c_t = [r for r in c_rows if r.treatment == 1]
                c_c = [r for r in c_rows if r.treatment == 0]
                c_naive = (
                    statistics.fmean([r.outcome for r in c_t]) - statistics.fmean([r.outcome for r in c_c])
                    if (c_t and c_c)
                    else 0.0
                )
                c_aipw, _, c_rds, c_wp = self._sequential_influence_scores(c_rows)
                if c_aipw:
                    c_ate = statistics.fmean(c_aipw)
                    c_se = (statistics.pstdev(c_aipw) / math.sqrt(len(c_aipw))) if len(c_aipw) >= 2 else 0.0
                    c_msup, c_eharm = self._sequential_catoni_e_values(
                        c_aipw,
                        c_rds,
                        alpha=self.alpha,
                        init_mean=c_wp["init_mean"],
                        init_var=c_wp["init_var"],
                    )
                else:
                    c_ate, c_se, c_msup, c_eharm = 0.0, 0.0, 1.0, 1.0
                if c_eharm >= thresh and c_ate < 0.0:
                    c_status = "NEGATIVE_TRANSFER_HARMFUL"
                    harmful_contexts.append(ck)
                elif c_msup >= thresh and c_ate > 0.0:
                    c_status = "CAUSALLY_SUPPORTED"
                    beneficial_contexts.append(ck)
                else:
                    c_status = "CONFOUNDED_OR_INCONCLUSIVE"
                context_cates[ck] = {
                    "n_total": len(c_rows),
                    "n_treated": len(c_t),
                    "n_control": len(c_c),
                    "naive_diff": round(c_naive, 5),
                    "aipw_cate": round(c_ate, 5),
                    "aipw_se": round(c_se, 5),
                    "causal_e_value": round(c_msup, 4),
                    "harm_sr_e_value": round(c_eharm, 4),
                    "status": c_status,
                    "context": dict(c_rows[0].context),
                }

        return CausalEffectEstimate(
            experience_id=experience_id,
            n_total=n_total,
            n_treated=n_t,
            n_control=n_c,
            naive_diff=round(naive_diff, 5),
            ipw_ate=round(ipw_ate, 5),
            aipw_ate=round(aipw_ate, 5),
            aipw_se=round(aipw_se, 5) if math.isfinite(aipw_se) else 999.0,
            causal_e_value=round(m_sup, 4),
            harm_sr_e_value=round(e_harm, 4),
            alpha=self.alpha,
            decision=decision,
            context_cates=context_cates,
            beneficial_contexts=beneficial_contexts,
            harmful_contexts=harmful_contexts,
            confounding_gap=round(abs(naive_diff - aipw_ate), 5),
        )

    def invalidate_assumption(self, assumption_id: str) -> list[str]:
        """ATMS counterfactual rollback: deactivate all causal tuples relying on an invalidated assumption."""
        deactivated: list[str] = []
        for r in self.tuples:
            if r.active and assumption_id in r.assumptions:
                r.active = False
                deactivated.append(r.tuple_id)
        return deactivated


# ---------------------------------------------------------------------------
# Unified Four-Layer Scientific Memory Controller
# ---------------------------------------------------------------------------
class CausalFourLayerMemory:
    """Explicit 4-Layer Scientific Memory with Doubly Robust Causal Promotion & Rollback.

    Layer 1 · Working Memory    : Transient round state (flushed each round, never directly reused).
    Layer 2 · Episodic Memory   : SHA-256 `ScientificJournal` + `LineageGraph` + causal tuples.
    Layer 3 · Semantic Memory   : `EpistemicEngine` claims + `CausalExperienceEngine` CATE maps.
    Layer 4 · Procedural Memory : `ArtifactStore` reusable skills/priors/rules gated by AIPW causality.
    """

    def __init__(
        self,
        *,
        journal: ScientificJournal | None = None,
        lineage: LineageGraph | None = None,
        epistemic: EpistemicEngine | None = None,
        artifact_store: ArtifactStore | None = None,
        alpha: float = 0.05,
    ) -> None:
        self.journal = journal
        self.lineage = lineage
        self.epistemic = epistemic
        self.artifact_store = artifact_store or ArtifactStore(journal=journal, lineage=lineage)
        self.working = WorkingMemoryState()
        self.causal_engine = CausalExperienceEngine(alpha=alpha)
        self.experience_artifact_map: dict[str, str] = {}  # experience_id -> artifact_id
        self.promotion_log: list[dict[str, Any]] = []

    # --- Layer 1: Working Memory ---
    def begin_round_working(
        self,
        *,
        iteration: int,
        goal: str,
        shortlist_ids: list[str],
        active_context: dict[str, Any] | None = None,
        active_experience_ids: list[str] | None = None,
    ) -> WorkingMemoryState:
        self.working = WorkingMemoryState(
            iteration=int(iteration),
            goal=str(goal),
            shortlist_ids=list(shortlist_ids),
            tool_receipts=[],
            active_experience_ids=list(active_experience_ids or []),
            scratch_notes=[],
            active_context=dict(active_context or {}),
        )
        return self.working

    def record_working_tool_receipt(self, receipt: dict[str, Any]) -> None:
        self.working.tool_receipts.append(dict(receipt))

    def record_working_note(self, note: str) -> None:
        if note.strip():
            self.working.scratch_notes.append(note.strip())

    def flush_working_to_episodic(self) -> dict[str, Any]:
        """Distill and flush volatile Working Memory into immutable Episodic Journal, clearing scratchpad."""
        snapshot = self.working.to_dict()
        if self.journal is not None:
            self.journal.append("working_memory_flushed", snapshot)
        self.working = WorkingMemoryState(iteration=snapshot["iteration"], goal=snapshot["goal"])
        return snapshot

    # --- Layer 2: Episodic Causal Recording ---
    def record_causal_episode(self, obs: CausalObservationTuple) -> None:
        self.causal_engine.add_tuple(obs)
        if self.journal is not None:
            self.journal.append("episodic_causal_tuple", obs.to_dict())

    # --- Layer 3: Semantic Causal Evaluation & Transportability ---
    def evaluate_experience_causality(
        self,
        experience_id: str,
        *,
        context_filter: dict[str, Any] | None = None,
    ) -> CausalEffectEstimate:
        return self.causal_engine.evaluate_experience(experience_id, context_filter=context_filter)

    # --- Layer 4: Procedural Memory Causal Promotion & Negative-Transfer Guard ---
    def promote_experience_with_causal_gate(
        self,
        *,
        artifact_id: str,
        experience_id: str,
        verification: VerificationReceipt | None = None,
        complexity_delta: float = 0.05,
        max_complexity_delta: float = 0.25,
        regression_failures: int = 0,
        require_anytime_evalue: bool = True,
    ) -> dict[str, Any]:
        """Promote a Procedural Memory artifact ONLY if independent QC + Doubly Robust AIPW causality pass.

        Automatically enforces Bareinboim-style Context Transportability:
        - If an experience has positive causal effect in context A (`E. coli`) but negative causal
          transfer in context B (`S. aureus`), narrows `context_contract` strictly to beneficial
          contexts so negative transfer is mathematically blocked.
        - If causal evidence fails (confounded placebo or negative transfer everywhere), keeps
          the artifact out of reusable Procedural Memory and logs the causal rejection reason.
        """
        if artifact_id not in self.artifact_store.artifacts:
            raise KeyError(f"Unknown artifact_id in Procedural Memory: {artifact_id}")
        art = self.artifact_store.artifacts[artifact_id]
        self.experience_artifact_map[experience_id] = artifact_id

        # Step 1: Independent non-LLM verification (hard-rejects llm_self_review!)
        if art.trust_tier == "T0_CANDIDATE":
            if verification is None:
                raise PermissionError(
                    "Causal promotion requires an independent non-LLM VerificationReceipt before causal gating."
                )
            self.artifact_store.verify_candidate(artifact_id, verification)

        # Step 2: Doubly Robust Sequential Causal Evaluation (Layer 3)
        est = self.causal_engine.evaluate_experience(experience_id)
        thresh = 1.0 / est.alpha

        # Check transportability: does experience have a beneficial subset even if mixed globally?
        scoped_contexts: list[dict[str, Any]] = []
        blocked_contexts: list[str] = list(est.harmful_contexts)
        non_transportable_contexts: list[str] = list(est.harmful_contexts)
        best_causal_ate = est.aipw_ate
        best_causal_e = est.causal_e_value
        best_beneficial_ck: str | None = None

        if est.beneficial_contexts:
            scoped_contexts = [est.context_cates[ck]["context"] for ck in est.beneficial_contexts]
            # Use strongest beneficial context effect when safely scoped
            best_beneficial_ck = max(est.beneficial_contexts, key=lambda ck: est.context_cates[ck]["causal_e_value"])
            best_causal_ate = max(best_causal_ate, float(est.context_cates[best_beneficial_ck]["aipw_cate"]))
            best_causal_e = max(best_causal_e, float(est.context_cates[best_beneficial_ck]["causal_e_value"]))

            # Bareinboim Transportability Guard: if a tested target context shows negative CATE AND
            # statistically significant negative divergence from the verified source context (z_het >= 1.96),
            # never leak an unscoped global artifact into that non-transportable target context.
            b_info = est.context_cates[best_beneficial_ck]
            b_ate = float(b_info["aipw_cate"])
            b_se = max(1e-6, float(b_info["aipw_se"]))
            for ck, c_info in est.context_cates.items():
                if ck in est.beneficial_contexts or ck in non_transportable_contexts:
                    continue
                c_ate = float(c_info["aipw_cate"])
                c_se = max(1e-6, float(c_info["aipw_se"]))
                c_n = int(c_info.get("n_total", 0))
                z_het = (b_ate - c_ate) / math.sqrt(b_se * b_se + c_se * c_se)
                if c_n >= 16 and c_ate <= 0.0 and z_het >= 1.96:
                    non_transportable_contexts.append(ck)

        passed_causal = (
            (best_causal_ate > 0.0)
            and ((best_causal_e >= thresh) if require_anytime_evalue else (best_causal_ate > 1.96 * est.aipw_se))
            and (not (est.decision == "NEGATIVE_TRANSFER_HARMFUL" and not scoped_contexts))
        )

        # Auto-scope context_contract to prevent negative causal transfer across species/instruments
        should_scope = bool(scoped_contexts and non_transportable_contexts)
        if should_scope:
            # Narrow contract keys that distinguish beneficial vs non-transportable contexts
            merged_allowed: dict[str, list[Any]] = {}
            for ctx_dict in scoped_contexts:
                for k, v in ctx_dict.items():
                    merged_allowed.setdefault(k, [])
                    if v not in merged_allowed[k]:
                        merged_allowed[k].append(v)
            for k, vals in merged_allowed.items():
                art.context_contract[k] = vals[0] if len(vals) == 1 else vals

        if passed_causal:
            self.artifact_store.promote_reusable(
                artifact_id,
                UtilityGateEvaluation(
                    baseline_utility=0.0,
                    candidate_utility=round(max(1e-5, best_causal_ate), 6),
                    regression_failures=int(regression_failures),
                    complexity_delta=float(complexity_delta),
                    max_complexity_delta=float(max_complexity_delta),
                    replay_cases_tested=max(1, est.n_total),
                ),
            )
            promoted_art = self.artifact_store.artifacts[artifact_id]
            outcome = {
                "experience_id": experience_id,
                "artifact_id": artifact_id,
                "promoted": promoted_art.trust_tier == "T2_REUSABLE",
                "trust_tier": promoted_art.trust_tier,
                "context_scoped": should_scope,
                "context_contract": dict(promoted_art.context_contract),
                "blocked_negative_transfer_contexts": blocked_contexts,
                "non_transportable_contexts": non_transportable_contexts,
                "causal_estimate": est.to_dict(),
                "reason": (
                    "promoted_with_causal_context_scoping"
                    if should_scope
                    else "promoted_globally_causally_supported"
                ),
            }
        else:
            outcome = {
                "experience_id": experience_id,
                "artifact_id": artifact_id,
                "promoted": False,
                "trust_tier": art.trust_tier,
                "context_scoped": False,
                "context_contract": dict(art.context_contract),
                "blocked_negative_transfer_contexts": blocked_contexts,
                "non_transportable_contexts": non_transportable_contexts,
                "causal_estimate": est.to_dict(),
                "reason": (
                    "rejected_negative_causal_transfer"
                    if est.decision == "NEGATIVE_TRANSFER_HARMFUL"
                    else "rejected_confounded_or_insufficient_causal_evalue"
                ),
            }

        self.promotion_log.append(outcome)
        if self.journal is not None:
            self.journal.append("causal_procedural_gate", outcome)
        return outcome

    def query_reusable_procedural(
        self,
        *,
        current_context: dict[str, Any],
        kind: str | None = None,
        record_reuse: bool = True,
    ) -> list[ScientificArtifact]:
        """Layer 4 retrieval strictly respecting trust tier + causal context transportability."""
        return self.artifact_store.query_reusable(
            current_context=current_context,
            kind=kind,
            record_reuse=record_reuse,
        )

    # --- Three-Class Typed Scientific Artifact Registration (T0 -> T1 -> T2) ---
    def register_quantitative_prior(
        self,
        prior: QuantitativePriorArtifact,
        *,
        verification: VerificationReceipt,
        producer: str = "causal_memory:prior_distiller",
        experience_id: str | None = None,
        assumptions: set[str] | None = None,
        min_cv_spearman: float = 0.12,
        min_causal_e_value: float = 2.0,
        require_anytime_evalue: bool = False,
    ) -> dict[str, Any]:
        """Register & causally gate a Class-1 QuantitativePriorArtifact into Procedural Memory.

        Enforces independent non-LLM verification (`llm_self_review` refused), checks
        out-of-sample predictive skill + causal AIPW evidence, and binds upstream ATMS
        assumptions for zero-retrain cross-campaign rollback.
        """
        eff_e = float(prior.causal_e_value)
        ate_pos = True
        if experience_id is not None:
            est = self.causal_engine.evaluate_experience(experience_id)
            eff_e = max(eff_e, float(est.causal_e_value))
            ate_pos = est.aipw_ate > 0.0 and est.decision != "NEGATIVE_TRANSFER_HARMFUL"
            self.experience_artifact_map[experience_id] = prior.prior_id
            prior.causal_e_value = round(eff_e, 4)

        self.artifact_store.register_candidate(
            artifact_id=prior.prior_id,
            kind="quantitative_prior",
            producer=producer,
            payload=prior.to_dict(),
            context_contract={"feature_schema_sha256": prior.feature_schema_sha256},
            assumptions=set(assumptions or set()),
        )
        # Mandatory independent non-LLM verification (rejects llm_self_review!)
        self.artifact_store.verify_candidate(prior.prior_id, verification)

        thresh = 1.0 / self.causal_engine.alpha
        passed = (
            (prior.cv_spearman >= min_cv_spearman)
            and ate_pos
            and ((eff_e >= thresh) if require_anytime_evalue else (eff_e >= min_causal_e_value or prior.cv_spearman >= 0.25))
        )
        if passed:
            self.artifact_store.promote_reusable(
                prior.prior_id,
                UtilityGateEvaluation(
                    baseline_utility=0.0,
                    candidate_utility=round(max(1e-4, prior.cv_spearman), 5),
                    regression_failures=0,
                    complexity_delta=0.04,
                    replay_cases_tested=max(1, prior.n_observations),
                ),
            )
        art = self.artifact_store.artifacts[prior.prior_id]
        rec = {
            "artifact_id": prior.prior_id,
            "artifact_kind": "quantitative_prior",
            "promoted": art.trust_tier == "T2_REUSABLE",
            "trust_tier": art.trust_tier,
            "cv_spearman": prior.cv_spearman,
            "causal_e_value": prior.causal_e_value,
            "assumptions": sorted(art.assumptions),
        }
        self.promotion_log.append(rec)
        if self.journal is not None:
            self.journal.append("typed_artifact_registered", rec)
        return rec

    def register_causal_claim_artifact(
        self,
        claim_artifact: CausalClaimArtifact,
        *,
        verification: VerificationReceipt,
        producer: str = "causal_memory:semantic_gate",
        assumptions: set[str] | None = None,
        context_contract: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Register & promote a Class-2 CausalClaimArtifact (structured CATE scope contract)."""
        self.experience_artifact_map[claim_artifact.experience_id] = claim_artifact.claim_id
        self.artifact_store.register_candidate(
            artifact_id=claim_artifact.claim_id,
            kind="causal_claim",
            producer=producer,
            payload=claim_artifact.to_dict(),
            context_contract=dict(context_contract or {}),
            assumptions=set(assumptions or set()),
        )
        self.artifact_store.verify_candidate(claim_artifact.claim_id, verification)
        thresh = 1.0 / self.causal_engine.alpha
        if claim_artifact.aipw_ate > 0.0 and claim_artifact.causal_e_value >= thresh:
            self.artifact_store.promote_reusable(
                claim_artifact.claim_id,
                UtilityGateEvaluation(
                    baseline_utility=0.0,
                    candidate_utility=round(max(1e-4, claim_artifact.aipw_ate), 5),
                    regression_failures=0,
                    complexity_delta=0.03,
                    replay_cases_tested=max(1, len(claim_artifact.context_cates) or 1),
                ),
            )
        art = self.artifact_store.artifacts[claim_artifact.claim_id]
        rec = {
            "artifact_id": claim_artifact.claim_id,
            "artifact_kind": "causal_claim",
            "promoted": art.trust_tier == "T2_REUSABLE",
            "trust_tier": art.trust_tier,
            "causal_e_value": claim_artifact.causal_e_value,
        }
        self.promotion_log.append(rec)
        if self.journal is not None:
            self.journal.append("typed_artifact_registered", rec)
        return rec

    def register_heavy_cli_skill_artifact(
        self,
        skill_artifact: HeavyCLISkillArtifact,
        *,
        verification: VerificationReceipt,
        producer: str = "skill_runtime:verifier",
        assumptions: set[str] | None = None,
        context_contract: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Register & promote a Class-3 HeavyCLISkillArtifact into Procedural Memory."""
        art_id = f"skill:{skill_artifact.skill_id}"
        self.artifact_store.register_candidate(
            artifact_id=art_id,
            kind="heavy_cli_skill",
            producer=producer,
            payload=skill_artifact.to_dict(),
            context_contract=dict(context_contract or {}),
            assumptions=set(assumptions or set()),
        )
        self.artifact_store.verify_candidate(art_id, verification)
        pass_rate = (
            float(skill_artifact.passed_cases) / float(max(1, skill_artifact.total_cases))
            if skill_artifact.total_cases > 0
            else (1.0 if verification.passed else 0.0)
        )
        if verification.passed and pass_rate >= 0.80:
            self.artifact_store.promote_reusable(
                art_id,
                UtilityGateEvaluation(
                    baseline_utility=0.0,
                    candidate_utility=round(pass_rate, 5),
                    regression_failures=max(0, skill_artifact.total_cases - skill_artifact.passed_cases),
                    complexity_delta=0.02,
                    replay_cases_tested=max(1, skill_artifact.total_cases),
                ),
            )
        art = self.artifact_store.artifacts[art_id]
        rec = {
            "artifact_id": art_id,
            "artifact_kind": "heavy_cli_skill",
            "promoted": art.trust_tier == "T2_REUSABLE",
            "trust_tier": art.trust_tier,
            "pass_rate": round(pass_rate, 4),
        }
        self.promotion_log.append(rec)
        if self.journal is not None:
            self.journal.append("typed_artifact_registered", rec)
        return rec

    # --- Continuous Adaptive Transportability (Task-Agnostic, Zero Hard Context Labels Required) ---
    def build_adaptive_prior_provider(
        self,
        *,
        feature_schema_sha256: str,
        feature_extractor: Callable[[dict[str, Any]], list[float]],
        target_pool_features: list[list[float]] | None = None,
        target_context: dict[str, Any] | None = None,
        min_online_obs: int = 6,
        min_overlap_cold_start: float = 0.28,
        max_cold_start_weight: float = 0.48,
        min_online_spearman: float = 0.10,
        negative_transfer_spearman: float = -0.15,
    ) -> Callable[[list[Any], str], tuple[Callable[[list[float]], float] | None, float]]:
        """Build a task-agnostic continuous adaptive prior_provider for TobitDeconvolvedWorldModel.

        Solves the Safety-Conservatism Frontier WITHOUT requiring manual hard `context_family` gates:
        - Strictly retrieves live `T2_REUSABLE` `quantitative_prior` artifacts matching
          `feature_schema_sha256` (so ATMS-quarantined `T3` priors vanish immediately!).
        - Cold start (Round 1): weights priors by continuous unlabeled feature-manifold
          Bhattacharyya overlap, automatically abstains when priors disagree (cosine conflict)
          or overlap is low (orthogonal unseen task -> safe Tabula Rasa fallback!), and
          repels from continuously learned `excluded_centroids`.
        - Online (Round 2+): scores each prior via Spearman correlation against clean target
          observations collected so far; immediately zeroes orthogonal/opposing priors
          (`rho <= 0.10`) and permanently records `excluded_centroids` when sign reversal
          (`rho < -0.15`) is detected.
        """
        t_ctx = dict(target_context or {})
        t_ctx_key = _canonical_context_key(t_ctx) if t_ctx else ""
        t_cent, t_scales = _feature_distribution_summary(target_pool_features or [])

        def _provider(valid_obs: list[Any], metric: str) -> tuple[Callable[[list[float]], float] | None, float]:
            # Query live T2_REUSABLE quantitative_prior artifacts (respects ATMS T3 quarantines dynamically!)
            reusable = self.artifact_store.query_reusable(
                current_context={"feature_schema_sha256": feature_schema_sha256},
                kind="quantitative_prior",
                record_reuse=False,
            )
            if not reusable:
                return None, 0.0

            priors: list[tuple[ScientificArtifact, QuantitativePriorArtifact]] = []
            for art in reusable:
                try:
                    qp = QuantitativePriorArtifact.from_dict(art.payload)
                except Exception:
                    continue
                if qp.feature_schema_sha256 != feature_schema_sha256:
                    continue
                if t_ctx_key and t_ctx_key in qp.excluded_contexts:
                    continue
                priors.append((art, qp))
            if not priors:
                return None, 0.0

            # --- Phase 1: Cold-start continuous manifold-overlap warm-start with conflict abstention ---
            if len(valid_obs) < min_online_obs:
                scored: list[tuple[QuantitativePriorArtifact, float]] = []
                for _art, qp in priors:
                    sim = qp.feature_overlap_similarity(t_cent, t_scales) if t_cent else 0.5
                    if sim < min_overlap_cold_start:
                        continue
                    # Soft contextual tilt (NOT a hard 0/1 barrier, avoiding over-conservatism!)
                    soft_ctx = 1.0
                    if t_ctx and qp.domain_signature:
                        shared_keys = [k for k in t_ctx if k in qp.domain_signature]
                        if shared_keys:
                            matches = sum(1 for k in shared_keys if t_ctx[k] == qp.domain_signature[k])
                            soft_ctx = 0.80 + 0.35 * (matches / float(len(shared_keys)))
                    w_raw = sim * max(0.10, qp.cv_spearman) * soft_ctx
                    scored.append((qp, w_raw))

                if not scored:
                    return None, 0.0

                # Conflict-aware abstention: if certified priors strongly oppose each other
                # (e.g., library already holds both LogD and reversed Solubility), abstain on Round 1
                # and wait for Round-1 target measurements rather than guessing a sign!
                if len(scored) >= 2:
                    min_cos = min(
                        _cosine_py(scored[i][0].weights, scored[j][0].weights)
                        for i in range(len(scored))
                        for j in range(i + 1, len(scored))
                    )
                    if min_cos < -0.15:
                        return None, 0.0

                w_sum = sum(w for _, w in scored)
                if w_sum <= 1e-12:
                    return None, 0.0
                dim = len(scored[0][0].weights)
                w_blend = [0.0] * dim
                b_blend = 0.0
                avg_sim = 0.0
                for qp, w in scored:
                    wn = w / w_sum
                    b_blend += wn * qp.intercept
                    avg_sim += wn * (qp.feature_overlap_similarity(t_cent, t_scales) if t_cent else 0.5)
                    for d in range(dim):
                        w_blend[d] += wn * qp.weights[d]
                gamma_cold = min(max_cold_start_weight, max(0.12, max_cold_start_weight * avg_sim))
                return (
                    lambda x_vec, wb=w_blend, bb=b_blend: bb + sum(wi * float(xi) for wi, xi in zip(wb, x_vec))
                ), float(gamma_cold)

            # --- Phase 2: Online Empirical-Bayes Transportability Adaptation & Sign-Reversal Guard ---
            obs_vecs: list[list[float]] = []
            obs_ys: list[float] = []
            for o in valid_obs:
                if not getattr(o, "qc_passed", True):
                    continue
                metrics_map = getattr(o, "metrics", {}) or {}
                if metric not in metrics_map:
                    continue
                obs_vecs.append(feature_extractor(getattr(o, "parameters", {}) or {}))
                obs_ys.append(float(metrics_map[metric]))

            n_cur = len(obs_ys)
            if n_cur < min_online_obs:
                return None, 0.0
            cur_cent, cur_scales = _feature_distribution_summary(obs_vecs)
            eff_cent = t_cent or cur_cent
            eff_scales = t_scales or cur_scales

            aligned: list[tuple[ScientificArtifact, QuantitativePriorArtifact, float, float]] = []
            best_rho = 0.0
            for art, qp in priors:
                preds = [qp.predict(v) for v in obs_vecs]
                rho = _spearman_py(preds, obs_ys)
                if rho < negative_transfer_spearman and n_cur >= 10:
                    # Continuous Bareinboim negative-transfer guard: carve out exclusion zone!
                    changed = False
                    if eff_cent and eff_cent not in qp.excluded_centroids:
                        qp.excluded_centroids.append([round(v, 5) for v in eff_cent])
                        art.payload["excluded_centroids"] = qp.excluded_centroids
                        changed = True
                    if t_ctx_key and t_ctx_key not in qp.excluded_contexts:
                        qp.excluded_contexts.append(t_ctx_key)
                        art.payload["excluded_contexts"] = qp.excluded_contexts
                        changed = True
                    if changed and self.journal is not None:
                        self.journal.append(
                            "continuous_scope_narrowed",
                            {
                                "artifact_id": art.artifact_id,
                                "spearman_rho": round(rho, 4),
                                "n_obs": n_cur,
                                "excluded_context": t_ctx_key or None,
                            },
                        )
                    continue
                if rho <= min_online_spearman:
                    continue
                sim = qp.feature_overlap_similarity(eff_cent, eff_scales) if eff_cent else 0.5
                w_eb = (rho - min_online_spearman) * (max(0.15, sim) ** 0.25) * math.sqrt(n_cur / (n_cur + 10.0))
                aligned.append((art, qp, w_eb, rho))
                if rho > best_rho:
                    best_rho = rho

            if not aligned:
                return None, 0.0

            w_tot = sum(x[2] for x in aligned)
            dim = len(aligned[0][1].weights)
            w_blend = [0.0] * dim
            b_blend = 0.0
            for art, qp, w_eb, _rho in aligned:
                wn = w_eb / w_tot
                b_blend += wn * qp.intercept
                for d in range(dim):
                    w_blend[d] += wn * qp.weights[d]
                art.reuse_count += 1
            gamma_eb = min(0.72, max(0.15, 0.85 * best_rho * math.sqrt(n_cur / (n_cur + 8.0))))
            return (
                lambda x_vec, wb=w_blend, bb=b_blend: bb + sum(wi * float(xi) for wi, xi in zip(wb, x_vec))
            ), float(gamma_eb)

        return _provider

    def invalidate_assumption(self, assumption_id: str, *, reason: str = "assumption_invalidated") -> dict[str, Any]:
        """Cross-layer ATMS counterfactual rollback: purge Episodic tuples, re-verify Semantic causality, quarantine Procedural memory."""
        deactivated_tuples = self.causal_engine.invalidate_assumption(assumption_id)
        quarantined_direct = self.artifact_store.quarantine_by_assumption(assumption_id, reason=reason)
        recomputed: dict[str, dict[str, Any]] = {}
        causal_collapse_quarantined: list[str] = []

        for exp_id, art_id in list(self.experience_artifact_map.items()):
            est = self.causal_engine.evaluate_experience(exp_id)
            recomputed[exp_id] = est.to_dict()
            art = self.artifact_store.artifacts.get(art_id)
            if art is not None and art.trust_tier == "T2_REUSABLE":
                if est.decision != "CAUSALLY_SUPPORTED" and not est.beneficial_contexts:
                    art.trust_tier = "T3_QUARANTINED"
                    art.quarantine_reason = f"causal_support_collapsed_after:{assumption_id}"
                    causal_collapse_quarantined.append(art_id)

        result = {
            "assumption_id": assumption_id,
            "reason": reason,
            "deactivated_episodic_tuples": deactivated_tuples,
            "quarantined_direct_artifacts": quarantined_direct,
            "quarantined_causal_collapse_artifacts": causal_collapse_quarantined,
            "recomputed_causal_estimates": recomputed,
        }
        if self.journal is not None:
            self.journal.append("causal_memory_atms_rollback", result)
        return result

    def summary(self) -> dict[str, Any]:
        exp_ids = sorted({t.experience_id for t in self.causal_engine.tuples})
        semantic_causal = {eid: self.causal_engine.evaluate_experience(eid).to_dict() for eid in exp_ids}
        return {
            "layer1_working": self.working.to_dict(),
            "layer2_episodic": {
                "total_causal_tuples": len(self.causal_engine.tuples),
                "active_causal_tuples": sum(1 for t in self.causal_engine.tuples if t.active),
                "experience_ids": exp_ids,
            },
            "layer3_semantic": {
                "epistemic_claims": self.epistemic.summary() if self.epistemic is not None else {},
                "causal_experience_maps": semantic_causal,
            },
            "layer4_procedural": self.artifact_store.summary(),
            "promotion_decisions": len(self.promotion_log),
        }

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "peppilot-causal-four-layer-memory-v1",
            "alpha": self.causal_engine.alpha,
            "working": self.working.to_dict(),
            "episodic_causal_tuples": [t.to_dict() for t in self.causal_engine.tuples],
            "experience_artifact_map": dict(self.experience_artifact_map),
            "promotion_log": list(self.promotion_log),
        }
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return out

    def load(self, path: str | Path) -> None:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        self.causal_engine.alpha = float(raw.get("alpha", self.causal_engine.alpha))
        self.working = WorkingMemoryState.from_dict(raw.get("working") or {})
        self.causal_engine.tuples = [
            CausalObservationTuple.from_dict(item) for item in (raw.get("episodic_causal_tuples") or [])
        ]
        self.experience_artifact_map = {str(k): str(v) for k, v in (raw.get("experience_artifact_map") or {}).items()}
        self.promotion_log = list(raw.get("promotion_log") or [])
