"""Domain-agnostic World Model contracts and runtime-hardened external plugin adapters.

Enforces PepPilot North Star Law #2 (Model-Agnostic OS) and Law #5 (Bounded Runtime):
- Supports continuous, discrete, categorical, sequence_mutation, and sparse_mixture search spaces.
- Hot-plugs external predictors/generators (ProTEUS, ESM-2, AMP generators, BoTorch) over JSON stdio
  with ProcessScope descendant reaping, bounded output windows, strict JSON/finite-value checks,
  and SHA-256 I/O provenance receipts.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import time
from typing import Any, Protocol

from ..sandbox.process_scope import ProcessScope


def _canonical_digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class ParameterSpec:
    """One searchable dimension: continuous, discrete, categorical, sequence_mutation, or sparse_mixture."""

    name: str
    kind: str  # continuous | discrete | categorical | sequence_mutation | sparse_mixture
    low: float | None = None
    high: float | None = None
    step: float | None = None  # e.g., 25.0 nL for Echo 525 quantization
    choices: list[Any] = field(default_factory=list)
    backbone: str | None = None  # for sequence_mutation (protein/peptide backbone)
    mutable_positions: list[int] = field(default_factory=list)  # 1-based positions
    alphabet: str = "ACDEFGHIKLMNPQRSTVWY"
    max_mutations: int = 3
    # Sparse k-of-N combinatorial mixture controls (e.g. Echo 525 multi-component cocktails)
    min_active: int = 1
    max_active: int = 3
    max_total: float | None = None
    # Hard domain constraints (harvested from PepPilot r7_selection lessons)
    forbidden_pairs: list[list[str]] = field(default_factory=list)
    blocked_values: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ObjectiveSpec:
    """One scalar objective with optional instrument censoring bounds."""

    metric: str
    direction: str = "maximize"  # maximize | minimize
    weight: float = 1.0
    upper_censor_limit: float | None = None  # e.g. 98.75 C for LightCycler 480 ceiling
    lower_censor_limit: float | None = None  # e.g. LOD for MIC/IC50

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ObservationRecord:
    """Standardized experimental datum ingested into any WorldModel."""

    candidate_id: str
    parameters: dict[str, Any]
    metrics: dict[str, float]
    sequence: str | None = None
    qc_passed: bool = True
    censored: dict[str, str] = field(default_factory=dict)  # metric -> "right" | "left"
    round_index: int = 1
    arm: str = "autonomous"  # autonomous | ablation_random | anchor_repeat
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Proposal:
    """One proposed experiment candidate returned by a WorldModel."""

    candidate_id: str
    parameters: dict[str, Any]
    sequence: str | None = None
    predicted_means: dict[str, float] = field(default_factory=dict)
    predicted_stds: dict[str, float] = field(default_factory=dict)
    acquisition_score: float = 0.0
    rationale: str = ""
    arm: str = "autonomous"  # autonomous | ablation_random | anchor_repeat

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class WorldModel(Protocol):
    """Minimal contract shared by built-in GP-BO and external models (ProTEUS, ESM, BoTorch)."""

    name: str

    def fit(self, observations: list[ObservationRecord], objectives: list[ObjectiveSpec]) -> dict[str, Any]:
        """Update posterior/state from historical observations and return diagnostic metrics."""
        ...

    def propose(
        self,
        *,
        search_space: list[ParameterSpec],
        objectives: list[ObjectiveSpec],
        batch_size: int,
        history: list[ObservationRecord],
        iteration: int = 1,
        constraints: dict[str, Any] | None = None,
    ) -> list[Proposal]:
        """Propose a diverse batch of next-round candidates."""
        ...


def quantize_value(val: float, spec: ParameterSpec) -> float:
    if spec.low is not None:
        val = max(spec.low, val)
    if spec.high is not None:
        val = min(spec.high, val)
    if spec.step and spec.step > 0:
        base = spec.low if spec.low is not None else 0.0
        val = base + round((val - base) / spec.step) * spec.step
        if spec.high is not None:
            val = min(spec.high, val)
        if spec.low is not None:
            val = max(spec.low, val)
    return round(val, 6)


def extract_mutations_vs_backbone(seq: str, backbone: str | None) -> list[str]:
    if not backbone or len(seq) != len(backbone):
        return []
    return [f"{b}{idx}{a}" for idx, (b, a) in enumerate(zip(backbone, seq), start=1) if a != b]


def violates_spec_constraints(cand: dict[str, Any], search_space: list[ParameterSpec]) -> bool:
    """Check forbidden pairs, blocked values/mutations, and sparse mixture bounds."""
    for spec in search_space:
        val = cand.get(spec.name)
        blocked = set(spec.blocked_values or [])
        forbidden = [tuple(p) for p in (spec.forbidden_pairs or []) if len(p) == 2]
        if spec.kind == "sparse_mixture":
            if not isinstance(val, dict):
                return True
            active = {k: float(v) for k, v in val.items() if float(v) > 0}
            if len(active) < spec.min_active or len(active) > spec.max_active:
                return True
            if any(k in blocked for k in active):
                return True
            if spec.max_total is not None and sum(active.values()) > float(spec.max_total) + 1e-9:
                return True
            for a, b in forbidden:
                if a in active and b in active:
                    return True
        elif spec.kind == "sequence_mutation":
            seq = str(val or "")
            muts = set(extract_mutations_vs_backbone(seq, spec.backbone))
            if any(m in blocked for m in muts):
                return True
            for a, b in forbidden:
                if a in muts and b in muts:
                    return True
        elif spec.kind == "categorical":
            if str(val) in blocked:
                return True
    return False


def sample_random_parameter(spec: ParameterSpec, rng: random.Random) -> Any:
    """Sample one constraint-respecting value for a single ParameterSpec."""
    if spec.kind == "continuous":
        lo, hi = float(spec.low or 0.0), float(spec.high or 1.0)
        return quantize_value(rng.uniform(lo, hi), spec)
    if spec.kind == "discrete":
        if spec.choices:
            allowed = [c for c in spec.choices if str(c) not in set(spec.blocked_values)] or list(spec.choices)
            return rng.choice(allowed)
        lo, hi = float(spec.low or 0.0), float(spec.high or 1.0)
        return quantize_value(rng.uniform(lo, hi), spec)
    if spec.kind == "categorical":
        allowed = [c for c in spec.choices if str(c) not in set(spec.blocked_values)] or list(spec.choices)
        return rng.choice(allowed)
    if spec.kind == "sparse_mixture":
        blocked = set(spec.blocked_values or [])
        components = [str(c) for c in spec.choices if str(c) not in blocked]
        if not components:
            raise ValueError(f"sparse_mixture parameter {spec.name!r} has no allowed choices")
        k_lo = max(1, min(int(spec.min_active), len(components)))
        k_hi = max(k_lo, min(int(spec.max_active), len(components)))
        forbidden = {tuple(sorted((str(p[0]), str(p[1])))) for p in (spec.forbidden_pairs or []) if len(p) == 2}
        lo = float(spec.low if spec.low is not None else (spec.step or 25.0))
        hi = float(spec.high if spec.high is not None else lo * 4.0)
        step = float(spec.step or 0.0)
        for _ in range(32):
            k = rng.randint(k_lo, k_hi)
            picked = rng.sample(components, k)
            if any(
                tuple(sorted((picked[i], picked[j]))) in forbidden
                for i in range(len(picked))
                for j in range(i + 1, len(picked))
            ):
                continue
            mix: dict[str, float] = {}
            for comp in picked:
                mix[comp] = quantize_value(rng.uniform(lo, hi), spec)
            if spec.max_total is not None and sum(mix.values()) > float(spec.max_total):
                scale = (float(spec.max_total) * 0.95) / sum(mix.values())
                for comp in list(mix.keys()):
                    scaled = max(lo, mix[comp] * scale)
                    if step > 0:
                        scaled = max(lo, math.floor(scaled / step) * step)
                    mix[comp] = round(scaled, 6)
                # Drop components if total still slightly exceeds cap due to minimum floor
                while len(mix) > k_lo and sum(mix.values()) > float(spec.max_total) + 1e-9:
                    drop_key = rng.choice(list(mix.keys()))
                    del mix[drop_key]
            if not violates_spec_constraints({spec.name: mix}, [spec]):
                return mix
        # Deterministic fallback: pick k_lo valid components at minimum low
        fallback = {c: quantize_value(lo, spec) for c in components[:k_lo]}
        return fallback
    if spec.kind == "sequence_mutation":
        base = spec.backbone or ""
        chars = list(base)
        positions = spec.mutable_positions or list(range(1, len(chars) + 1))
        blocked = set(spec.blocked_values or [])
        forbidden = {tuple(sorted((str(p[0]), str(p[1])))) for p in (spec.forbidden_pairs or []) if len(p) == 2}
        for _ in range(32):
            trial = list(chars)
            n_mut = rng.randint(1, max(1, min(spec.max_mutations, len(positions))))
            chosen_muts: list[str] = []
            for pos in rng.sample(positions, n_mut):
                if 1 <= pos <= len(trial):
                    wt = chars[pos - 1]
                    choices = [
                        aa for aa in spec.alphabet
                        if aa != trial[pos - 1] and f"{wt}{pos}{aa}" not in blocked
                    ]
                    if choices:
                        new_aa = rng.choice(choices)
                        trial[pos - 1] = new_aa
                        chosen_muts.append(f"{wt}{pos}{new_aa}")
            if any(
                tuple(sorted((chosen_muts[i], chosen_muts[j]))) in forbidden
                for i in range(len(chosen_muts))
                for j in range(i + 1, len(chosen_muts))
            ):
                continue
            return "".join(trial)
        return base
    return None


def sample_random_proposals(
    *,
    search_space: list[ParameterSpec],
    batch_size: int,
    iteration: int,
    seed: int = 101,
    seen_keys: set[tuple[tuple[str, str], ...]] | None = None,
    arm: str = "ablation_random",
    constraints: dict[str, Any] | None = None,
) -> list[Proposal]:
    """Generate fair, constraint-respecting random control candidates for on-plate online ablations."""
    rng = random.Random(seed + iteration * 13007)
    used = set(seen_keys or set())
    max_sum = (constraints or {}).get("max_parameter_sum")
    proposals: list[Proposal] = []
    attempts = 0
    while len(proposals) < batch_size and attempts < batch_size * 40:
        attempts += 1
        cand = {spec.name: sample_random_parameter(spec, rng) for spec in search_space}
        if violates_spec_constraints(cand, search_space):
            continue
        if max_sum is not None:
            num_sum = sum(float(v) for v in cand.values() if isinstance(v, (int, float)))
            if num_sum > float(max_sum):
                continue
        key = tuple(sorted((k, repr(v)) for k, v in cand.items()))
        if key in used:
            continue
        used.add(key)
        seq = None
        for spec in search_space:
            if spec.kind == "sequence_mutation" and spec.name in cand:
                seq = str(cand[spec.name])
                break
        rank = len(proposals) + 1
        proposals.append(
            Proposal(
                candidate_id=f"r{iteration:02d}_rand{rank:02d}",
                parameters=cand,
                sequence=seq,
                acquisition_score=0.0,
                rationale="On-plate random ablation control drawn from identical feasible search space.",
                arm=arm,
            )
        )
    return proposals


def compute_pareto_front(
    observations: list[ObservationRecord],
    objectives: list[ObjectiveSpec],
) -> list[ObservationRecord]:
    """Return non-dominated QC-passing observations across all specified objectives."""
    valid = [
        obs
        for obs in observations
        if obs.qc_passed and all(obj.metric in obs.metrics for obj in objectives)
    ]
    if not valid or not objectives:
        return []

    def oriented(obs: ObservationRecord) -> list[float]:
        return [
            float(obs.metrics[o.metric]) if o.direction == "maximize" else -float(obs.metrics[o.metric])
            for o in objectives
        ]

    scores = [oriented(obs) for obs in valid]
    front: list[ObservationRecord] = []
    for i, si in enumerate(scores):
        dominated = False
        for j, sj in enumerate(scores):
            if i == j:
                continue
            if all(b >= a for a, b in zip(si, sj)) and any(b > a for a, b in zip(si, sj)):
                dominated = True
                break
        if not dominated:
            front.append(valid[i])
    return front


class SubprocessWorldModelAdapter:
    """Hot-plug any external model/skill (ProTEUS, ESM-2, AMP generator, BoTorch) over JSON stdio.

    Runtime-hardened (North Star Law #5):
    - Executes inside ProcessScope to reap orphaned descendants on Linux.
    - Enforces strict timeout, bounded stdout/stderr windows, finite numeric validation,
      and SHA-256 input/output provenance receipts.
    """

    def __init__(
        self,
        *,
        name: str,
        command: list[str],
        cwd: str | Path | None = None,
        timeout_s: float = 300.0,
        max_output_bytes: int = 2_000_000,
    ) -> None:
        self.name = name
        self.command = list(command)
        self.cwd = str(cwd) if cwd else None
        self.timeout_s = timeout_s
        self.max_output_bytes = max(4096, int(max_output_bytes))
        self.last_diagnostics: dict[str, Any] = {}

    def fit(self, observations: list[ObservationRecord], objectives: list[ObjectiveSpec]) -> dict[str, Any]:
        return {
            "model": self.name,
            "mode": "external_subprocess",
            "valid_observations": sum(1 for o in observations if o.qc_passed),
            "objectives": [o.metric for o in objectives],
            "last_receipt": self.last_diagnostics.get("receipt"),
        }

    def propose(
        self,
        *,
        search_space: list[ParameterSpec],
        objectives: list[ObjectiveSpec],
        batch_size: int,
        history: list[ObservationRecord],
        iteration: int = 1,
        constraints: dict[str, Any] | None = None,
    ) -> list[Proposal]:
        payload = {
            "action": "propose",
            "iteration": iteration,
            "batch_size": batch_size,
            "search_space": [p.to_dict() for p in search_space],
            "objectives": [o.to_dict() for o in objectives],
            "history": [h.to_dict() for h in history],
            "constraints": constraints or {},
        }
        raw_in = json.dumps(payload, ensure_ascii=False)
        input_sha = _canonical_digest(payload)
        t0 = time.monotonic()

        with ProcessScope():
            proc = subprocess.run(
                self.command,
                input=raw_in,
                capture_output=True,
                text=True,
                cwd=self.cwd,
                timeout=self.timeout_s,
                check=False,
            )

        elapsed = round(time.monotonic() - t0, 4)
        stdout_raw = proc.stdout or ""
        stderr_bounded = (proc.stderr or "")[-4096:]

        if len(stdout_raw.encode("utf-8")) > self.max_output_bytes:
            raise RuntimeError(
                f"External world model {self.name!r} stdout exceeded {self.max_output_bytes} byte safety bound"
            )
        if proc.returncode != 0:
            raise RuntimeError(
                f"External world model {self.name!r} exited with code {proc.returncode} "
                f"after {elapsed}s: {stderr_bounded.strip()}"
            )

        result = json.loads(stdout_raw)
        if not isinstance(result, dict) or not isinstance(result.get("proposals"), list):
            raise ValueError(f"External world model {self.name!r} returned invalid proposal payload")

        receipt = {
            "adapter": self.name,
            "command": self.command,
            "input_sha256": input_sha,
            "output_sha256": _canonical_digest(result),
            "duration_s": elapsed,
            "returncode": proc.returncode,
            "stderr_tail": stderr_bounded.strip(),
        }
        self.last_diagnostics = {**dict(result.get("diagnostics") or {}), "receipt": receipt}

        proposals: list[Proposal] = []
        for idx, item in enumerate(result.get("proposals", []), start=1):
            p_means = {k: float(v) for k, v in (item.get("predicted_means") or {}).items()}
            p_stds = {k: float(v) for k, v in (item.get("predicted_stds") or {}).items()}
            acq = float(item.get("acquisition_score", 0.0))
            if not math.isfinite(acq) or any(not math.isfinite(v) for v in (*p_means.values(), *p_stds.values())):
                raise ValueError(f"External world model {self.name!r} emitted non-finite prediction values")
            proposals.append(
                Proposal(
                    candidate_id=str(item.get("candidate_id") or f"r{iteration:02d}_c{idx:02d}"),
                    parameters=dict(item.get("parameters") or {}),
                    sequence=item.get("sequence"),
                    predicted_means=p_means,
                    predicted_stds=p_stds,
                    acquisition_score=acq,
                    rationale=str(item.get("rationale", f"Proposed by external model {self.name}")),
                    arm=str(item.get("arm", "autonomous")),
                )
            )
        return proposals[:batch_size]
