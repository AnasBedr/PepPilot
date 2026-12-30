"""Zero-dependency Multi-Objective Censored-Aware Gaussian Process (GP-EI) World Model.

Designed for sparse, real wet-lab budgets (24-300 observations across 3-10 DBTL rounds):
- Supports continuous, step-quantized (e.g. Echo 25 nL), categorical, sequence_mutation, and
  sparse_mixture (k-of-N combinatorial cocktails with total-volume conservation) spaces.
- Enforces domain constraints (forbidden pairs, blocked mutations/components, volume sums).
- Automatically excludes QC-failed wells (empty/dead wells, bubble artifacts, contaminated rounds).
- Handles instrument right/left-censored readouts (e.g. LightCycler 480 99 C Tm ceiling) via
  upward-shifted pseudo-targets and inflated censoring uncertainty so exploration pushes past limits.
- Uses Kriging-Believer sequential hallucination for diverse multi-candidate batch proposals.
"""
from __future__ import annotations

import math
import random
from typing import Any

from .base import (
    ObjectiveSpec,
    ObservationRecord,
    ParameterSpec,
    Proposal,
    compute_pareto_front,
    extract_mutations_vs_backbone,
    quantize_value,
    sample_random_parameter,
    violates_spec_constraints,
)

# Compact normalized amino-acid physicochemical descriptors: (hydrophobicity, charge, volume)
_AA_PROPS: dict[str, tuple[float, float, float]] = {
    "A": (0.40, 0.0, 0.20), "C": (0.56, 0.0, 0.35), "D": (-0.78, -1.0, 0.40), "E": (-0.78, -1.0, 0.55),
    "F": (0.62, 0.0, 0.85), "G": (-0.09, 0.0, 0.05), "H": (-0.71, 0.5, 0.65), "I": (1.00, 0.0, 0.70),
    "K": (-0.87, 1.0, 0.75), "L": (0.84, 0.0, 0.70), "M": (0.42, 0.0, 0.70), "N": (-0.78, 0.0, 0.45),
    "P": (-0.36, 0.0, 0.45), "Q": (-0.78, 0.0, 0.60), "R": (-1.00, 1.0, 0.85), "S": (-0.18, 0.0, 0.25),
    "T": (-0.16, 0.0, 0.40), "V": (0.93, 0.0, 0.55), "W": (-0.20, 0.0, 1.00), "Y": (-0.29, 0.0, 0.88),
}
_AROMATIC_AAS = {"F", "W", "Y"}


def _norm_pdf(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _expected_improvement(mu: float, sigma: float, best_y: float, xi: float = 0.01) -> float:
    if sigma <= 1e-9:
        return max(0.0, mu - best_y - xi)
    imp = mu - best_y - xi
    z = imp / sigma
    return max(0.0, imp * _norm_cdf(z) + sigma * _norm_pdf(z))


def _cholesky(matrix: list[list[float]]) -> list[list[float]]:
    n = len(matrix)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            total = sum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                val = matrix[i][i] - total
                lower[i][j] = math.sqrt(max(val, 1e-10))
            else:
                lower[i][j] = (matrix[i][j] - total) / lower[j][j]
    return lower


def _solve_lower(lower: list[list[float]], rhs: list[float]) -> list[float]:
    n = len(lower)
    x = [0.0] * n
    for i in range(n):
        total = sum(lower[i][k] * x[k] for k in range(i))
        x[i] = (rhs[i] - total) / lower[i][i]
    return x


def _solve_upper_from_lower(lower: list[list[float]], rhs: list[float]) -> list[float]:
    n = len(lower)
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        total = sum(lower[k][i] * x[k] for k in range(i + 1, n))
        x[i] = (rhs[i] - total) / lower[i][i]
    return x


class _ScalarGP:
    """Exact pure-Python RBF Gaussian Process supporting heteroscedastic censoring noise."""

    def __init__(self, *, lengthscale: float = 0.45, noise: float = 0.04) -> None:
        self.lengthscale = lengthscale
        self.noise = noise
        self.x_train: list[list[float]] = []
        self.y_mean: float = 0.0
        self.y_std: float = 1.0
        self.lower: list[list[float]] = []
        self.alpha: list[float] = []

    def _kernel(self, a: list[float], b: list[float]) -> float:
        # Strictly positive-semi-definite (PSD) isotropic RBF kernel with fixed lengthscale
        sq = sum((u - v) ** 2 for u, v in zip(a, b))
        return math.exp(-0.5 * sq / (self.lengthscale * self.lengthscale))

    def fit(
        self, xs: list[list[float]], ys: list[float], extra_vars: list[float] | None = None,
        *, use_numpy: bool = False,
    ) -> None:
        self.x_train = [list(x) for x in xs]
        if not ys:
            self.lower = []
            self.alpha = []
            return
        self.y_mean = sum(ys) / len(ys)
        var = sum((y - self.y_mean) ** 2 for y in ys) / max(1, len(ys))
        self.y_std = math.sqrt(var) if var > 1e-12 else 1.0
        y_norm = [(y - self.y_mean) / self.y_std for y in ys]

        n = len(xs)
        if use_numpy:
            # The peptide extra includes NumPy. Keep the core model dependency-free.
            import numpy as np

            x = np.asarray(xs, dtype=float)
            norms = np.einsum("ij,ij->i", x, x)
            d2 = np.maximum(0.0, norms[:, None] + norms[None, :] - 2.0 * (x @ x.T))
            gram = np.exp(-0.5 * d2 / self.lengthscale**2)
            extra = np.asarray(extra_vars) if extra_vars is not None else 0.0
            np.fill_diagonal(gram, 1.0 + np.maximum(self.noise + extra, 1e-5))
            self.lower = np.linalg.cholesky(gram).tolist()
            tmp = _solve_lower(self.lower, y_norm)
            self.alpha = _solve_upper_from_lower(self.lower, tmp)
            return
        k_mat = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i, n):
                val = self._kernel(xs[i], xs[j])
                k_mat[i][j] = val
                k_mat[j][i] = val
            diag_noise = self.noise + (extra_vars[i] if extra_vars else 0.0)
            k_mat[i][i] += max(diag_noise, 1e-5)

        self.lower = _cholesky(k_mat)
        tmp = _solve_lower(self.lower, y_norm)
        self.alpha = _solve_upper_from_lower(self.lower, tmp)

    def predict(self, x: list[float]) -> tuple[float, float]:
        if not self.x_train:
            return 0.0, 1.0
        k_star = [self._kernel(x, xt) for xt in self.x_train]
        mu_norm = sum(k * a for k, a in zip(k_star, self.alpha))
        v = _solve_lower(self.lower, k_star)
        var_norm = max(1e-6, 1.0 - sum(vi * vi for vi in v))
        return self.y_mean + mu_norm * self.y_std, math.sqrt(var_norm) * self.y_std


def _hydrophobic_moment(seq: str, angle_deg: float = 100.0) -> float:
    """Alpha-helical Eisenberg hydrophobic moment proxy (key AMP/membrane-interaction descriptor)."""
    if not seq:
        return 0.0
    rad = math.radians(angle_deg)
    sx = 0.0
    sy = 0.0
    for idx, aa in enumerate(seq.upper()):
        h = _AA_PROPS.get(aa, (0.0, 0.0, 0.5))[0]
        sx += h * math.sin(idx * rad)
        sy += h * math.cos(idx * rad)
    return math.hypot(sx, sy) / len(seq)


def _encode_candidate(params: dict[str, Any], space: list[ParameterSpec]) -> list[float]:
    vec: list[float] = []
    for spec in space:
        val = params.get(spec.name)
        if spec.kind in {"continuous", "discrete"}:
            lo = float(spec.low if spec.low is not None else 0.0)
            hi = float(spec.high if spec.high is not None else lo + 1.0)
            span = hi - lo if hi > lo else 1.0
            fval = float(val) if val is not None else lo
            vec.append((fval - lo) / span)
        elif spec.kind == "categorical":
            choices = spec.choices or [val]
            for ch in choices:
                vec.append(1.0 if val == ch else 0.0)
        elif spec.kind == "sparse_mixture":
            mix = val if isinstance(val, dict) else {}
            hi = float(spec.high if spec.high is not None else (spec.max_total or 100.0))
            denom = hi if hi > 0 else 1.0
            active_count = 0
            total_amt = 0.0
            for comp in spec.choices:
                amt = float(mix.get(str(comp), 0.0))
                if amt > 0:
                    active_count += 1
                    total_amt += amt
                # Encode both continuous dose and soft presence indicator for synergy learning
                vec.append(amt / denom)
                vec.append(0.35 if amt > 0 else 0.0)
            vec.append(active_count / max(1.0, float(spec.max_active)))
            vec.append(total_amt / max(denom, float(spec.max_total or denom)))
        elif spec.kind == "sequence_mutation":
            seq = str(val or spec.backbone or "").upper()
            n_res = max(1, len(seq))
            aa_order = "ACDEFGHIKLMNPQRSTVWY"
            if spec.mutable_positions:
                positions = list(spec.mutable_positions)
                include_onehot = len(positions) <= 12
                for pos in positions:
                    aa = seq[pos - 1] if 1 <= pos <= len(seq) else "A"
                    h, c, v = _AA_PROPS.get(aa, (0.0, 0.0, 0.5))
                    vec.extend([h, c, v])
                    if include_onehot:
                        vec.extend(0.5 if aa == ref_aa else 0.0 for ref_aa in aa_order)
            else:
                # Strictly fixed-dimension 20-AA composition + terminal charge encoding for variable-length peptides
                counts = {aa: 0 for aa in aa_order}
                for ch in seq:
                    if ch in counts:
                        counts[ch] += 1
                vec.extend(counts[aa] / n_res for aa in aa_order)
                vec.append(min(len(seq), 80) / 40.0)
                n_term_c = sum(_AA_PROPS.get(aa, (0.0, 0.0, 0.5))[1] for aa in seq[:4]) / max(1, min(4, len(seq)))
                c_term_c = sum(_AA_PROPS.get(aa, (0.0, 0.0, 0.5))[1] for aa in seq[-4:]) / max(1, min(4, len(seq)))
                vec.extend([n_term_c, c_term_c])
            # Global peptide/protein biophysical descriptors (charge, hydrophobicity, amphipathicity, load)
            props = [_AA_PROPS.get(aa, (0.0, 0.0, 0.5)) for aa in seq]
            mean_h = sum(p[0] for p in props) / n_res
            mean_c = sum(p[1] for p in props) / n_res
            arom_frac = sum(1 for aa in seq if aa in _AROMATIC_AAS) / n_res
            trypsin_sites = sum(
                1 for i, aa in enumerate(seq) if aa in {"K", "R"} and (i + 1 >= len(seq) or seq[i + 1] != "P")
            ) / n_res
            mut_load = len(extract_mutations_vs_backbone(seq, spec.backbone)) / max(1, spec.max_mutations)
            vec.extend([mean_h, mean_c, _hydrophobic_moment(seq), arom_frac, trypsin_sites, mut_load])
        else:
            vec.append(0.0)
    return vec or [0.0]


def _mutate_sequence(spec: ParameterSpec, base_seq: str, rng: random.Random) -> str:
    chars = list(base_seq)
    positions = spec.mutable_positions or list(range(1, len(chars) + 1))
    blocked = set(spec.blocked_values or [])
    wt_seq = spec.backbone or base_seq
    for _ in range(16):
        trial = list(chars)
        n_mut = rng.randint(1, max(1, min(spec.max_mutations, len(positions))))
        for pos in rng.sample(positions, n_mut):
            if 1 <= pos <= len(trial):
                wt = wt_seq[pos - 1] if 1 <= pos <= len(wt_seq) else trial[pos - 1]
                choices = [
                    aa for aa in spec.alphabet
                    if aa != trial[pos - 1] and f"{wt}{pos}{aa}" not in blocked
                ] or list(spec.alphabet)
                trial[pos - 1] = rng.choice(choices)
        candidate_seq = "".join(trial)
        if not violates_spec_constraints({spec.name: candidate_seq}, [spec]):
            return candidate_seq
    return base_seq


def _perturb_sparse_mixture(spec: ParameterSpec, base_mix: dict[str, float], rng: random.Random) -> dict[str, float]:
    """Local Pareto-anchored perturbation: tweak dose, swap one component, or add/drop one component."""
    blocked = set(spec.blocked_values or [])
    components = [str(c) for c in spec.choices if str(c) not in blocked]
    lo = float(spec.low if spec.low is not None else (spec.step or 25.0))
    hi = float(spec.high if spec.high is not None else lo * 4.0)
    span = max(hi - lo, spec.step or 1.0)
    step = float(spec.step or 0.0)

    for _ in range(24):
        mix = {k: float(v) for k, v in base_mix.items() if float(v) > 0 and k not in blocked}
        if not mix:
            return sample_random_parameter(spec, rng)

        move = rng.random()
        if move < 0.45:
            # Dosage perturbation on 1-2 active components
            for comp in rng.sample(list(mix.keys()), rng.randint(1, len(mix))):
                mix[comp] = quantize_value(mix[comp] + rng.gauss(0.0, 0.25 * span), spec)
        elif move < 0.78:
            # Swap one active component for an inactive one
            inactive = [c for c in components if c not in mix]
            if inactive:
                drop_c = rng.choice(list(mix.keys()))
                add_c = rng.choice(inactive)
                old_v = mix.pop(drop_c)
                mix[add_c] = quantize_value(old_v + rng.gauss(0.0, 0.15 * span), spec)
        else:
            # Add or drop a component within [min_active, max_active]
            inactive = [c for c in components if c not in mix]
            if len(mix) < spec.max_active and inactive and (len(mix) == spec.min_active or rng.random() < 0.6):
                add_c = rng.choice(inactive)
                mix[add_c] = quantize_value(rng.uniform(lo, hi), spec)
            elif len(mix) > spec.min_active:
                del mix[rng.choice(list(mix.keys()))]

        if spec.max_total is not None and sum(mix.values()) > float(spec.max_total):
            scale = (float(spec.max_total) * 0.95) / sum(mix.values())
            for comp in list(mix.keys()):
                scaled = max(lo, mix[comp] * scale)
                if step > 0:
                    scaled = max(lo, math.floor(scaled / step) * step)
                mix[comp] = round(scaled, 6)
            while len(mix) > spec.min_active and sum(mix.values()) > float(spec.max_total) + 1e-9:
                del mix[rng.choice(list(mix.keys()))]

        if not violates_spec_constraints({spec.name: mix}, [spec]):
            return mix
    return sample_random_parameter(spec, rng)


class CensoredMultiObjectiveGP:
    """Zero-dependency Bayesian Optimization world model for autonomous DBTL evolution."""

    def __init__(
        self,
        *,
        name: str = "peppilot_censored_mo_gp",
        seed: int = 42,
        pool_size: int = 384,
        censor_shift_std: float = 0.65,
        lengthscale: float = 0.45,
        noise: float = 0.04,
    ) -> None:
        self.name = name
        self.seed = seed
        self.pool_size = pool_size
        self.censor_shift_std = censor_shift_std
        self.lengthscale = lengthscale
        self.noise = noise
        self._models: dict[str, _ScalarGP] = {}
        self._best_scalar: float = float("-inf")
        self._last_diagnostics: dict[str, Any] = {}

    def _scalarize(
        self,
        metrics: dict[str, float],
        objectives: list[ObjectiveSpec],
        scales: dict[str, tuple[float, float]],
    ) -> float:
        total_w = sum(max(o.weight, 1e-6) for o in objectives) or 1.0
        score = 0.0
        for obj in objectives:
            raw = float(metrics[obj.metric])
            oriented = raw if obj.direction == "maximize" else -raw
            mean, std = scales[obj.metric]
            score += (obj.weight / total_w) * ((oriented - mean) / std)
        return score

    def _compute_scales(
        self, valid: list[ObservationRecord], objectives: list[ObjectiveSpec]
    ) -> dict[str, tuple[float, float]]:
        scales: dict[str, tuple[float, float]] = {}
        for obj in objectives:
            vals = [
                float(o.metrics[obj.metric]) if obj.direction == "maximize" else -float(o.metrics[obj.metric])
                for o in valid
                if obj.metric in o.metrics
            ]
            if not vals:
                scales[obj.metric] = (0.0, 1.0)
            else:
                m = sum(vals) / len(vals)
                v = sum((x - m) ** 2 for x in vals) / len(vals)
                scales[obj.metric] = (m, math.sqrt(v) if v > 1e-12 else 1.0)
        return scales

    def fit(self, observations: list[ObservationRecord], objectives: list[ObjectiveSpec]) -> dict[str, Any]:
        valid = [
            o for o in observations if o.qc_passed and all(obj.metric in o.metrics for obj in objectives)
        ]
        censored_count = sum(1 for o in valid if o.censored)
        pareto = compute_pareto_front(valid, objectives)
        diag = {
            "model": self.name,
            "total_observations": len(observations),
            "qc_valid_observations": len(valid),
            "qc_rejected_observations": len(observations) - len(valid),
            "censored_observations": censored_count,
            "pareto_front_size": len(pareto),
            "censoring_detected": censored_count > 0,
        }
        self._last_diagnostics = diag
        return diag

    def _sample_candidate_pool(
        self,
        search_space: list[ParameterSpec],
        history: list[ObservationRecord],
        objectives: list[ObjectiveSpec],
        rng: random.Random,
    ) -> list[dict[str, Any]]:
        pool: list[dict[str, Any]] = []
        pareto = compute_pareto_front(history, objectives)
        valid_hist = [h for h in history if h.qc_passed and all(o.metric in h.metrics for o in objectives)]
        scales = self._compute_scales(valid_hist, objectives) if valid_hist else {}
        top_ranked = (
            sorted(valid_hist, key=lambda h: self._scalarize(h.metrics, objectives, scales), reverse=True)[:4]
            if valid_hist
            else []
        )
        anchors = pareto or valid_hist

        # Systematic 1-step combinatorial expansion around top scalarized hits for sparse mixtures
        # (ensures higher-order synergistic combinations like (A,B)->(A,B,C) are always in the pool)
        for anchor in top_ranked[:2]:
            for spec in search_space:
                if spec.kind == "sparse_mixture":
                    cur_mix = anchor.parameters.get(spec.name)
                    if not isinstance(cur_mix, dict):
                        continue
                    blocked = set(spec.blocked_values or [])
                    lo = float(spec.low if spec.low is not None else (spec.step or 25.0))
                    step = float(spec.step or 0.0)
                    inactive = [str(c) for c in spec.choices if str(c) not in cur_mix and str(c) not in blocked]
                    if len(cur_mix) < spec.max_active:
                        for add_c in inactive:
                            trial_mix = {k: float(v) for k, v in cur_mix.items()}
                            trial_mix[add_c] = quantize_value(lo, spec)
                            if spec.max_total is not None and sum(trial_mix.values()) > float(spec.max_total):
                                scale = (float(spec.max_total) * 0.95) / sum(trial_mix.values())
                                for k in list(trial_mix.keys()):
                                    sv = max(lo, trial_mix[k] * scale)
                                    trial_mix[k] = round(max(lo, math.floor(sv / step) * step) if step > 0 else sv, 6)
                            cand = dict(anchor.parameters)
                            cand[spec.name] = trial_mix
                            if not violates_spec_constraints(cand, search_space):
                                pool.append(cand)
                    # Also swap each active component once
                    for drop_c in list(cur_mix.keys()):
                        for add_c in inactive[:6]:
                            trial_mix = {k: float(v) for k, v in cur_mix.items() if k != drop_c}
                            trial_mix[add_c] = float(cur_mix[drop_c])
                            cand = dict(anchor.parameters)
                            cand[spec.name] = trial_mix
                            if not violates_spec_constraints(cand, search_space):
                                pool.append(cand)

        remaining = max(32, self.pool_size - len(pool))
        n_local = remaining // 2 if anchors else 0
        n_global = remaining - n_local

        for _ in range(n_global):
            cand = {spec.name: sample_random_parameter(spec, rng) for spec in search_space}
            pool.append(cand)

        for _ in range(n_local):
            anchor = rng.choice(top_ranked if (top_ranked and rng.random() < 0.65) else anchors)
            cand = dict(anchor.parameters)
            for spec in search_space:
                if spec.kind == "continuous":
                    lo, hi = float(spec.low or 0.0), float(spec.high or 1.0)
                    span = hi - lo
                    cur = float(cand.get(spec.name, (lo + hi) / 2.0))
                    cand[spec.name] = quantize_value(cur + rng.gauss(0.0, 0.15 * span), spec)
                elif spec.kind == "discrete":
                    if spec.choices:
                        cand[spec.name] = sample_random_parameter(spec, rng)
                    else:
                        lo, hi = float(spec.low or 0.0), float(spec.high or 1.0)
                        span = hi - lo
                        cur = float(cand.get(spec.name, (lo + hi) / 2.0))
                        cand[spec.name] = quantize_value(cur + rng.gauss(0.0, 0.18 * span), spec)
                elif spec.kind == "categorical":
                    if rng.random() < 0.35:
                        cand[spec.name] = sample_random_parameter(spec, rng)
                elif spec.kind == "sparse_mixture":
                    cur_mix = cand.get(spec.name)
                    if isinstance(cur_mix, dict):
                        cand[spec.name] = _perturb_sparse_mixture(spec, cur_mix, rng)
                    else:
                        cand[spec.name] = sample_random_parameter(spec, rng)
                elif spec.kind == "sequence_mutation":
                    base = str(cand.get(spec.name) or anchor.sequence or spec.backbone or "")
                    cand[spec.name] = _mutate_sequence(spec, base, rng)
            pool.append(cand)

        return pool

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
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        rng = random.Random(self.seed + iteration * 9973)
        self.fit(history, objectives)
        valid = [
            o for o in history if o.qc_passed and all(obj.metric in o.metrics for obj in objectives)
        ]
        seen_keys = {tuple(sorted((k, repr(v)) for k, v in o.parameters.items())) for o in history}

        pool = self._sample_candidate_pool(search_space, valid, objectives, rng)
        max_sum = (constraints or {}).get("max_parameter_sum")
        exploration_boost = float((constraints or {}).get("exploration_boost", 1.0))
        filtered: list[dict[str, Any]] = []
        pool_seen = set(seen_keys)
        for cand in pool:
            if violates_spec_constraints(cand, search_space):
                continue
            key = tuple(sorted((k, repr(v)) for k, v in cand.items()))
            if key in pool_seen:
                continue
            if max_sum is not None:
                num_sum = sum(float(v) for v in cand.values() if isinstance(v, (int, float)))
                if num_sum > float(max_sum):
                    continue
            pool_seen.add(key)
            filtered.append(cand)
        if len(filtered) < batch_size:
            for cand in pool:
                if not violates_spec_constraints(cand, search_space):
                    filtered.append(cand)
                if len(filtered) >= batch_size:
                    break

        if len(valid) < 2:
            vecs = [_encode_candidate(c, search_space) for c in filtered]
            chosen_idx: list[int] = [0]
            while len(chosen_idx) < min(batch_size, len(filtered)):
                best_i = max(
                    (i for i in range(len(filtered)) if i not in chosen_idx),
                    key=lambda i: min(
                        sum((a - b) ** 2 for a, b in zip(vecs[i], vecs[j])) for j in chosen_idx
                    ),
                )
                chosen_idx.append(best_i)
            return [
                Proposal(
                    candidate_id=f"r{iteration:02d}_c{rank:02d}",
                    parameters=filtered[idx],
                    sequence=self._extract_sequence(filtered[idx], search_space),
                    acquisition_score=1.0,
                    rationale="Cold-start space-filling exploration across feasible search bounds.",
                )
                for rank, idx in enumerate(chosen_idx, start=1)
            ]

        scales = self._compute_scales(valid, objectives)
        x_obs = [_encode_candidate(o.parameters, search_space) for o in valid]
        # Choose a strictly constant (PSD-safe) effective lengthscale from fixed space structure
        has_sparse = any(s.kind == "sparse_mixture" for s in search_space)
        has_seq = any(s.kind == "sequence_mutation" for s in search_space)
        if has_sparse:
            eff_ls = max(self.lengthscale, 0.85)
        elif has_seq:
            eff_ls = max(self.lengthscale, math.sqrt(max(1.0, len(x_obs[0]) / 6.0)) * self.lengthscale)
        else:
            eff_ls = self.lengthscale

        obj_gps: dict[str, _ScalarGP] = {}
        for obj in objectives:
            ys: list[float] = []
            extra_vars: list[float] = []
            _, std_o = scales[obj.metric]
            for obs in valid:
                val = float(obs.metrics[obj.metric])
                c_flag = obs.censored.get(obj.metric)
                if c_flag == "right":
                    val += self.censor_shift_std * std_o
                    extra_vars.append(0.35)
                elif c_flag == "left":
                    val -= self.censor_shift_std * std_o
                    extra_vars.append(0.35)
                else:
                    extra_vars.append(0.0)
                ys.append(val)
            gp = _ScalarGP(lengthscale=eff_ls, noise=self.noise)
            gp.fit(x_obs, ys, extra_vars=extra_vars)
            obj_gps[obj.metric] = gp

        y_scalar = [self._scalarize(o.metrics, objectives, scales) for o in valid]
        scalar_extra = [0.35 if o.censored else 0.0 for o in valid]
        for idx, obs in enumerate(valid):
            for obj in objectives:
                c_flag = obs.censored.get(obj.metric)
                if (c_flag == "right" and obj.direction == "maximize") or (
                    c_flag == "left" and obj.direction == "minimize"
                ):
                    y_scalar[idx] += self.censor_shift_std

        best_scalar = max(y_scalar)
        self._best_scalar = best_scalar
        self._models = obj_gps

        dim_count = len(x_obs[0]) if x_obs else 0
        # Only flag under-explored scalar dimensions (skip sparse mixture/sequence high-dim vectors)
        has_sparse_or_seq = any(s.kind in {"sparse_mixture", "sequence_mutation"} for s in search_space)
        under_explored_dims = (
            []
            if has_sparse_or_seq
            else [d for d in range(dim_count) if len({round(row[d], 4) for row in x_obs}) <= 1]
        )
        adaptive_xi = (0.25 if len(valid) < 12 else 0.05) * exploration_boost
        ucb_beta = (2.5 if under_explored_dims else 1.5) * exploration_boost

        hallucinated_x = list(x_obs)
        hallucinated_y = list(y_scalar)
        hallucinated_var = list(scalar_extra)

        pool_vecs = [_encode_candidate(c, search_space) for c in filtered]
        chosen: list[Proposal] = []
        used: set[int] = set()

        for rank in range(1, min(batch_size, len(filtered)) + 1):
            sgp = _ScalarGP(lengthscale=eff_ls, noise=self.noise)
            sgp.fit(hallucinated_x, hallucinated_y, extra_vars=hallucinated_var)

            use_ucb = bool(under_explored_dims) and rank == 1
            best_i = -1
            best_score = float("-inf")
            best_mu = 0.0
            for i, vec in enumerate(pool_vecs):
                if i in used:
                    continue
                mu, sigma = sgp.predict(vec)
                if use_ucb:
                    dim_dist = sum(abs(vec[d] - x_obs[0][d]) for d in under_explored_dims) / len(under_explored_dims)
                    score = mu + ucb_beta * sigma + 1.5 * dim_dist
                else:
                    score = _expected_improvement(mu, sigma, best_scalar, xi=adaptive_xi) + (0.15 * exploration_boost) * sigma
                if score > best_score:
                    best_score = score
                    best_i = i
                    best_mu = mu
            if best_i < 0:
                break
            used.add(best_i)
            cand = filtered[best_i]
            vec = pool_vecs[best_i]
            pred_means: dict[str, float] = {}
            pred_stds: dict[str, float] = {}
            for obj in objectives:
                m_o, s_o = obj_gps[obj.metric].predict(vec)
                pred_means[obj.metric] = round(m_o, 4)
                pred_stds[obj.metric] = round(s_o, 4)

            chosen.append(
                Proposal(
                    candidate_id=f"r{iteration:02d}_c{rank:02d}",
                    parameters=cand,
                    sequence=self._extract_sequence(cand, search_space),
                    predicted_means=pred_means,
                    predicted_stds=pred_stds,
                    acquisition_score=round(best_score, 5),
                    rationale=(
                        f"{'UCB-explore' if use_ucb else 'GP-EI'} batch selection "
                        f"(score={best_score:.4f}, pred={pred_means}, "
                        f"censored_history={self._last_diagnostics.get('censored_observations', 0)})"
                    ),
                )
            )
            hallucinated_x.append(vec)
            hallucinated_y.append(best_mu)
            hallucinated_var.append(0.05)

        return chosen

    @staticmethod
    def _extract_sequence(params: dict[str, Any], search_space: list[ParameterSpec]) -> str | None:
        for spec in search_space:
            if spec.kind == "sequence_mutation" and spec.name in params:
                return str(params[spec.name])
        return None
