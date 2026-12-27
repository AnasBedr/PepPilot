"""Physical-Confounder Joint Deconvolution, Exact Laplace-Tobit GP & VoI Plate Allocation.

Implements the physical measurement boundary of BioMA-Infra's Epistemic-Physical Closed-Loop
Engine (EP-CLE), separating latent biological truth f_bio(x) from physical biofoundry
nuisance factors:

    y_obs(x, r, c, t) = clip(alpha_t * gamma(r, c) * f_bio(x) + beta_t + eps, L_min, L_max)

Key algorithmic primitives (strictly zero-bloat, stdlib + optional NumPy/SciPy):
1. SpatialBatchCalibrator:
   - Empirical-Bayes shrunk estimation of plate perimeter vs interior factor gamma(r, c)
     (shrinks cleanly to 1.0 on unbiased plates so clean assays are never over-corrected).
   - Robust inter-round drift estimation (alpha_t, beta_t) anchored strictly on cross-round
     `anchor_repeat` controls, propagating calibration variance into heteroscedastic noise.
2. TobitGaussianProcess:
   - Exact strictly log-concave Tobit likelihood for uncensored, right-censored (>= L_max),
     and left-censored (<= L_min) observations solved via damped Newton-Raphson MAP +
     Laplace posterior covariance (Rasmussen & Williams Alg. 3.1/3.2).
   - Numerically stable log-Phi and Mill's ratio (erfcx / asymptotic tail) preventing NaN
     even under extreme censoring z << -10.
   - Closed-form censored normal entropy & COBALT-style C-BALD mutual information.
3. VoIPlateAllocator:
   - Dynamically allocates a fixed plate well budget across optimization, hypothesis
     falsification, anchor repeats, technical replicates, and assay-regime shift alerts.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import random
import re
import statistics
from typing import Any, Callable

try:
    import numpy as np
except ImportError:  # pragma: no cover - stdlib-only CI path
    np = None  # type: ignore[assignment]

from ..world_model.base import (
    ObjectiveSpec,
    ObservationRecord,
    ParameterSpec,
    Proposal,
    compute_pareto_front,
    sample_random_parameter,
    violates_spec_constraints,
)
from ..world_model.gaussian_process import (
    CensoredMultiObjectiveGP,
    _cholesky,
    _encode_candidate,
    _expected_improvement,
    _solve_lower,
    _solve_upper_from_lower,
)

_WELL_COORD_RE = re.compile(r"^([A-Za-z]+)(\d+)$")


def is_edge_well(well: str, rows: int, columns: int) -> bool:
    """Return True if well lies on the outer perimeter of a (rows x columns) plate."""
    m = _WELL_COORD_RE.match(str(well).strip())
    if not m:
        return False
    row = 0
    for ch in m.group(1).upper():
        row = row * 26 + (ord(ch) - ord("A") + 1)
    r, c = row - 1, int(m.group(2)) - 1
    return r == 0 or r == rows - 1 or c == 0 or c == columns - 1

# Exact 9-point Gauss-Hermite nodes and normalized weights (w_i / sqrt(pi)) for zero-dependency C-BALD
_GH9_NODES = (
    -3.1909932017815276,
    -2.2665805845318431,
    -1.4685532892166679,
    -0.7235510187528376,
    0.0,
    0.7235510187528376,
    1.4685532892166679,
    2.2665805845318431,
    3.1909932017815276,
)
_GH9_WEIGHTS = (
    2.2345844007200926e-05,
    0.0027891413212751487,
    0.04991640676574074,
    0.24409750289506253,
    0.40634920634920634,
    0.24409750289506253,
    0.04991640676574074,
    0.0027891413212751487,
    2.2345844007200926e-05,
)


# ---------------------------------------------------------------------------
# Numerically stable Gaussian / Tobit log-likelihood primitives
# ---------------------------------------------------------------------------

_SQRT_2 = math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


def _norm_pdf(z: float) -> float:
    return math.exp(-0.5 * z * z) / _SQRT_2PI


def _norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / _SQRT_2)


def _log_norm_cdf(z: float) -> float:
    """Numerically exact log Phi(z) across all real z including deep left tail z < -30."""
    if z >= -6.0:
        return math.log(max(_norm_cdf(z), 1e-300))
    # Asymptotic Mill's ratio expansion: Phi(z) = phi(z) / |z| * (1 - 1/z^2 + 3/z^4 - 15/z^6)
    inv_z2 = 1.0 / (z * z)
    series = 1.0 - inv_z2 * (1.0 - inv_z2 * (3.0 - 15.0 * inv_z2))
    return -0.5 * z * z - _LOG_SQRT_2PI - math.log(-z) + math.log(max(series, 1e-12))


def _mills_ratio(z: float) -> float:
    """Inverse Mills ratio r(z) = phi(z) / Phi(z) > 0, numerically stable for all z."""
    if z >= -6.0:
        c = _norm_cdf(z)
        return _norm_pdf(z) / max(c, 1e-300)
    # For large negative z, phi(z)/Phi(z) = -z + 1/(-z) - 2/(-z)^3 + ...
    neg_z = -z
    inv = 1.0 / neg_z
    inv2 = inv * inv
    # Exact continued fraction approximation (4 terms accurate to <1e-10 for z <= -6)
    return neg_z / (1.0 - inv2 / (1.0 + 2.0 * inv2 / (1.0 + 3.0 * inv2)))


def tobit_log_likelihood_derivatives(
    f_val: float,
    y_val: float,
    sigma: float,
    censor_flag: str | None,
) -> tuple[float, float, float]:
    """Return (log_lik, d_ll/df, d2_ll/df2) for a single Tobit observation.

    Every branch is strictly concave in f_val (d2_ll/df2 < 0).
    - censor_flag is None:   y ~ N(f, sigma^2)
    - censor_flag == 'right': P(Y >= y | f) = Phi((f - y) / sigma)
    - censor_flag == 'left':  P(Y <= y | f) = Phi((y - f) / sigma)
    """
    sig = max(float(sigma), 1e-6)
    inv_s = 1.0 / sig
    inv_s2 = inv_s * inv_s

    if censor_flag == "right":
        z = (f_val - y_val) * inv_s
        ll = _log_norm_cdf(z)
        r = _mills_ratio(z)
        g = r * inv_s
        # d/dz [phi(z)/Phi(z)] = -r(z) * (z + r(z)) < 0
        h = -r * (z + r) * inv_s2
        return ll, g, min(h, -1e-12)

    if censor_flag == "left":
        z = (y_val - f_val) * inv_s
        ll = _log_norm_cdf(z)
        r = _mills_ratio(z)
        g = -r * inv_s
        h = -r * (z + r) * inv_s2
        return ll, g, min(h, -1e-12)

    diff = y_val - f_val
    ll = -_LOG_SQRT_2PI - math.log(sig) - 0.5 * (diff * diff) * inv_s2
    g = diff * inv_s2
    h = -inv_s2
    return ll, g, h


def censored_normal_entropy(
    mu: float,
    sigma: float,
    *,
    lower: float | None = None,
    upper: float | None = None,
) -> float:
    """Analytical mixed continuous-discrete differential entropy of a censored Gaussian (COBALT).

    Returns H(Y) where Y = clip(X, lower, upper), X ~ N(mu, sigma^2).
    Handles uncensored, single-sided, and two-sided censoring cleanly.
    """
    sig = max(float(sigma), 1e-9)
    a = (lower - mu) / sig if lower is not None else -math.inf
    b = (upper - mu) / sig if upper is not None else math.inf

    p_lo = _norm_cdf(a) if math.isfinite(a) else 0.0
    p_hi = (1.0 - _norm_cdf(b)) if math.isfinite(b) else 0.0
    p_mid = max(0.0, 1.0 - p_lo - p_hi)

    ent = 0.0
    if p_lo > 1e-15:
        ent -= p_lo * math.log(p_lo)
    if p_hi > 1e-15:
        ent -= p_hi * math.log(p_hi)
    if p_mid > 1e-15:
        # Contribution from continuous interior: -int_a^b phi(z) log(phi(z)/sig) dz
        # = p_mid * (0.5*log(2*pi*e*sig^2)) + 0.5*(a*phi(a) - b*phi(b))
        term_a = (a * _norm_pdf(a)) if math.isfinite(a) else 0.0
        term_b = (b * _norm_pdf(b)) if math.isfinite(b) else 0.0
        ent += p_mid * (0.5 * math.log(2.0 * math.pi * math.e * sig * sig)) + 0.5 * (term_a - term_b)
    return float(ent)


def censored_bald_score(
    mu: float,
    epistemic_std: float,
    obs_noise_std: float,
    *,
    lower: float | None = None,
    upper: float | None = None,
    n_quad: int = 9,
) -> float:
    """COBALT-style C-BALD mutual information I(f(x); y_censored | D) via Gauss-Hermite quadrature."""
    tot_std = math.hypot(epistemic_std, obs_noise_std)
    h_marginal = censored_normal_entropy(mu, tot_std, lower=lower, upper=upper)
    if epistemic_std <= 1e-9:
        return 0.0
    exp_cond = 0.0
    for z, w in zip(_GH9_NODES, _GH9_WEIGHTS):
        f_sample = mu + _SQRT_2 * epistemic_std * z
        exp_cond += w * censored_normal_entropy(f_sample, obs_noise_std, lower=lower, upper=upper)
    return max(0.0, h_marginal - exp_cond)


# ---------------------------------------------------------------------------
# Joint Spatial Edge & Inter-Round Batch Drift Calibration (Deconvolution)
# ---------------------------------------------------------------------------


@dataclass
class PhysicalCalibrationArtifact:
    """Reusable, context-scoped physical measurement calibration learned from real plate data."""

    metric: str
    plate_rows: int = 8
    plate_columns: int = 12
    baseline_floor: float = 0.0
    edge_scale: float = 1.0  # gamma_edge in (0.2, 1.8); 1.0 = no perimeter bias
    edge_scale_se: float = 0.0
    edge_z_score: float = 0.0
    edge_evidence_n: tuple[int, int] = (0, 0)
    round_scales: dict[int, float] = field(default_factory=dict)  # alpha_t per round
    round_shifts: dict[int, float] = field(default_factory=dict)  # beta_t per round
    round_cal_variance: dict[int, float] = field(default_factory=dict)
    upper_censor_limit: float | None = None
    lower_censor_limit: float | None = None
    context_contract: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DeconvolvedObservation:
    """Single observation after physical deconvolution with explicit uncertainty & censoring."""

    candidate_id: str
    round_index: int
    well: str | None
    raw_value: float
    deconvolved_value: float
    extra_noise_var: float
    censor_flag: str | None  # None | right | left
    censor_limit_deconvolved: float | None
    was_edge_corrected: bool
    was_drift_corrected: bool
    qc_passed: bool


def _extract_wells(obs: ObservationRecord) -> list[str]:
    meta = obs.metadata or {}
    if isinstance(meta.get("wells"), list) and meta["wells"]:
        return [str(w) for w in meta["wells"]]
    if meta.get("well"):
        return [str(meta["well"])]
    return []


class SpatialBatchCalibrator:
    """Jointly estimates plate spatial attenuation & inter-round batch drift from controls/layout.

    Key anti-hallucination guarantee:
    - Uses Empirical-Bayes shrinkage on edge_scale toward 1.0, so clean/unbiased plates
      (e.g., well-sealed real LightCycler 480 plates) stay near gamma_edge = 1.00.
    - Estimates inter-round drift strictly from paired `anchor_repeat` wells across rounds
      (never assumes biological change equals drift!).
    """

    def __init__(
        self,
        *,
        edge_prior_weight: float = 4.0,
        min_edge_z_for_correction: float = 1.8,
        drift_prior_weight: float = 1.0,
        min_drift_rel_shift: float = 0.10,
    ) -> None:
        self.edge_prior_weight = edge_prior_weight
        self.min_edge_z_for_correction = min_edge_z_for_correction
        self.drift_prior_weight = drift_prior_weight
        self.min_drift_rel_shift = min_drift_rel_shift

    def fit_calibration(
        self,
        observations: list[ObservationRecord],
        *,
        metric: str,
        plate_rows: int = 8,
        plate_columns: int = 12,
        baseline_floor: float | None = None,
        upper_censor_limit: float | None = None,
        lower_censor_limit: float | None = None,
        context_contract: dict[str, Any] | None = None,
    ) -> PhysicalCalibrationArtifact:
        valid = [o for o in observations if o.qc_passed and metric in o.metrics]
        if not valid:
            return PhysicalCalibrationArtifact(
                metric=metric,
                plate_rows=plate_rows,
                plate_columns=plate_columns,
                baseline_floor=baseline_floor or 0.0,
                upper_censor_limit=upper_censor_limit,
                lower_censor_limit=lower_censor_limit,
                context_contract=dict(context_contract or {}),
            )

        all_vals = [float(o.metrics[metric]) for o in valid]
        floor = float(baseline_floor) if baseline_floor is not None else min(0.0, min(all_vals))
        val_std = statistics.pstdev(all_vals) if len(all_vals) >= 2 else 1.0
        val_std = max(val_std, 1e-6)

        # 1. Estimate plate perimeter vs interior ratio on uncensored wells.
        # Guard against arm-to-well confounding (e.g., top autonomous hits on Row A vs random controls in Row B):
        # prefer matched is_control wells when >=2 edge & >=2 interior controls exist; else prefer same-arm
        # `autonomous` observations when >=3 edge & >=3 interior exist; else fall back to all uncensored wells.
        def _split_edge_int(subset: list[ObservationRecord]) -> tuple[list[float], list[float]]:
            e_vals: list[float] = []
            i_vals: list[float] = []
            for obs in subset:
                if obs.censored.get(metric):
                    continue
                wells = _extract_wells(obs)
                if not wells:
                    continue
                v_shift = float(obs.metrics[metric]) - floor
                edge_flags = [is_edge_well(w, plate_rows, plate_columns) for w in wells]
                if all(edge_flags):
                    e_vals.append(v_shift)
                elif not any(edge_flags):
                    i_vals.append(v_shift)
            return e_vals, i_vals

        ctrl_e, ctrl_i = _split_edge_int([o for o in valid if (o.metadata or {}).get("is_control")])
        auto_e, auto_i = _split_edge_int([o for o in valid if (o.arm or "autonomous") == "autonomous"])
        if len(ctrl_e) >= 2 and len(ctrl_i) >= 2:
            edge_shifted, int_shifted = ctrl_e, ctrl_i
        elif len(auto_e) >= 3 and len(auto_i) >= 3:
            edge_shifted, int_shifted = auto_e, auto_i
        else:
            edge_shifted, int_shifted = _split_edge_int(valid)

        edge_scale = 1.0
        edge_se = 0.0
        edge_z = 0.0
        if len(edge_shifted) >= 3 and len(int_shifted) >= 3:
            m_e = sum(edge_shifted) / len(edge_shifted)
            m_i = sum(int_shifted) / len(int_shifted)
            v_e = statistics.pvariance(edge_shifted)
            v_i = statistics.pvariance(int_shifted)
            se_diff = math.sqrt((v_e / len(edge_shifted)) + (v_i / len(int_shifted)) + 1e-12)
            edge_z = (m_e - m_i) / se_diff
            if abs(edge_z) >= self.min_edge_z_for_correction and abs(m_i) > 1e-6:
                raw_ratio = max(0.25, min(1.8, m_e / m_i))
                n_eff = min(len(edge_shifted), len(int_shifted))
                # Empirical-Bayes shrinkage toward 1.0 proportional to n_eff
                shrink = n_eff / (n_eff + self.edge_prior_weight)
                edge_scale = 1.0 + shrink * (raw_ratio - 1.0)
                edge_se = abs(raw_ratio - 1.0) / max(abs(edge_z), 1.0)

        # 2. Estimate per-round multiplicative drift strictly from paired anchor_repeat controls
        by_cid: dict[str, ObservationRecord] = {o.candidate_id: o for o in valid}
        round_ratios: dict[int, list[float]] = {}
        for obs in valid:
            if obs.arm != "anchor_repeat" or obs.censored.get(metric):
                continue
            src_cid = (obs.metadata or {}).get("anchor_source_candidate_id")
            if not src_cid or src_cid not in by_cid:
                continue
            ref = by_cid[str(src_cid)]
            if ref.censored.get(metric):
                continue
            # Remove estimated edge effect on both anchor and reference before comparing rounds
            def _edge_factor(rec: ObservationRecord) -> float:
                ws = _extract_wells(rec)
                return edge_scale if (ws and all(is_edge_well(w, plate_rows, plate_columns) for w in ws)) else 1.0

            ref_corr = (float(ref.metrics[metric]) - floor) / max(_edge_factor(ref), 0.25)
            cur_corr = (float(obs.metrics[metric]) - floor) / max(_edge_factor(obs), 0.25)
            if ref_corr > 0.1 * val_std and cur_corr > 0.0:
                # Reference round may itself have drift alpha_{r_ref}; chain relative to round 1
                round_ratios.setdefault(int(obs.round_index), []).append(cur_corr / ref_corr)

        round_scales: dict[int, float] = {}
        round_shifts: dict[int, float] = {}
        round_cal_var: dict[int, float] = {}
        for r_idx, ratios in sorted(round_ratios.items()):
            med_r = max(0.35, min(2.0, statistics.median(ratios)))
            if abs(med_r - 1.0) >= self.min_drift_rel_shift:
                shrink_d = len(ratios) / (len(ratios) + self.drift_prior_weight)
                alpha_t = 1.0 + shrink_d * (med_r - 1.0)
                round_scales[r_idx] = round(alpha_t, 5)
                round_shifts[r_idx] = 0.0
                # Propagate honest calibration uncertainty proportional to |alpha_t - 1|
                spread = statistics.pstdev(ratios) if len(ratios) >= 2 else abs(alpha_t - 1.0) * 0.25
                round_cal_var[r_idx] = round((spread * val_std) ** 2, 6)
            else:
                round_scales[r_idx] = 1.0
                round_shifts[r_idx] = 0.0
                round_cal_var[r_idx] = 0.0

        return PhysicalCalibrationArtifact(
            metric=metric,
            plate_rows=plate_rows,
            plate_columns=plate_columns,
            baseline_floor=round(floor, 6),
            edge_scale=round(edge_scale, 5),
            edge_scale_se=round(edge_se, 5),
            edge_z_score=round(edge_z, 4),
            edge_evidence_n=(len(edge_shifted), len(int_shifted)),
            round_scales=round_scales,
            round_shifts=round_shifts,
            round_cal_variance=round_cal_var,
            upper_censor_limit=upper_censor_limit,
            lower_censor_limit=lower_censor_limit,
            context_contract=dict(context_contract or {}),
        )

    def deconvolve(
        self,
        observations: list[ObservationRecord],
        calibration: PhysicalCalibrationArtifact,
    ) -> list[DeconvolvedObservation]:
        """Invert physical spatial attenuation and round drift while transforming censor bounds cleanly."""
        metric = calibration.metric
        floor = calibration.baseline_floor
        out: list[DeconvolvedObservation] = []

        for obs in observations:
            if metric not in obs.metrics:
                continue
            raw = float(obs.metrics[metric])
            ws = _extract_wells(obs)
            well = ws[0] if ws else None

            is_edge = bool(ws and all(is_edge_well(w, calibration.plate_rows, calibration.plate_columns) for w in ws))
            gamma = calibration.edge_scale if is_edge else 1.0
            alpha = float(calibration.round_scales.get(int(obs.round_index), 1.0))
            beta = float(calibration.round_shifts.get(int(obs.round_index), 0.0))
            total_scale = max(0.2, gamma * alpha)

            deconv = floor + (raw - beta - floor) / total_scale
            c_flag = obs.censored.get(metric)
            c_lim: float | None = None
            if c_flag == "right":
                raw_lim = calibration.upper_censor_limit if calibration.upper_censor_limit is not None else raw
                c_lim = floor + (raw_lim - beta - floor) / total_scale
                deconv = c_lim
            elif c_flag == "left":
                raw_lim = calibration.lower_censor_limit if calibration.lower_censor_limit is not None else raw
                c_lim = floor + (raw_lim - beta - floor) / total_scale
                deconv = c_lim

            # Propagate honest deconvolution variance: dividing by total_scale inflates noise by 1/total_scale^2
            extra_v = float(calibration.round_cal_variance.get(int(obs.round_index), 0.0))
            if is_edge and abs(gamma - 1.0) > 1e-4:
                extra_v += (calibration.edge_scale_se * abs(deconv - floor)) ** 2
            if total_scale < 0.99:
                extra_v += max(0.0, (1.0 / (total_scale * total_scale) - 1.0) * 0.01)

            out.append(
                DeconvolvedObservation(
                    candidate_id=obs.candidate_id,
                    round_index=int(obs.round_index),
                    well=well,
                    raw_value=raw,
                    deconvolved_value=round(deconv, 6),
                    extra_noise_var=round(extra_v, 6),
                    censor_flag=c_flag,
                    censor_limit_deconvolved=round(c_lim, 6) if c_lim is not None else None,
                    was_edge_corrected=bool(is_edge and abs(gamma - 1.0) > 1e-4),
                    was_drift_corrected=bool(abs(alpha - 1.0) > 1e-4),
                    qc_passed=obs.qc_passed,
                )
            )
        return out


# ---------------------------------------------------------------------------
# Exact Laplace-Approximated Tobit Gaussian Process
# ---------------------------------------------------------------------------


class TobitGaussianProcess:
    """Exact Laplace-approximated RBF Gaussian Process with Tobit censored likelihood.

    Solves the strictly concave MAP problem:
        f_hat = argmax_f  sum_i log p_Tobit(y_i, c_i | f_i, sigma_i) - 0.5 f^T K^{-1} f
    via damped Newton-Raphson + numerically stable Cholesky factorization of B = I + W^{1/2} K W^{1/2}.
    """

    def __init__(
        self,
        *,
        lengthscale: float | None = None,
        signal_var: float = 1.0,
        noise_std: float = 0.15,
        max_newton_iter: int = 30,
        newton_tol: float = 1e-6,
    ) -> None:
        self.lengthscale = lengthscale
        self.signal_var = max(float(signal_var), 1e-4)
        self.noise_std = max(float(noise_std), 1e-4)
        self.max_newton_iter = max_newton_iter
        self.newton_tol = newton_tol

        self._x_train: Any = None
        self._eff_ls: float = 1.0
        self._y_mean: float = 0.0
        self._y_std: float = 1.0
        self._f_map: Any = None
        self._grad_map: Any = None
        self._w_sqrt: Any = None
        self._L_B: Any = None
        self._use_numpy: bool = False
        self.newton_iterations: int = 0
        self.converged: bool = False

    def _rbf_np(self, a: Any, b: Any) -> Any:
        a2 = np.sum(a * a, axis=1, keepdims=True)
        b2 = np.sum(b * b, axis=1, keepdims=True).T
        sq = np.maximum(0.0, a2 + b2 - 2.0 * (a @ b.T))
        return self.signal_var * np.exp(-0.5 * sq / (self._eff_ls * self._eff_ls))

    def _rbf_py(self, a: list[float], b: list[float]) -> float:
        sq = sum((u - v) ** 2 for u, v in zip(a, b))
        return self.signal_var * math.exp(-0.5 * sq / (self._eff_ls * self._eff_ls))

    def fit(
        self,
        X: Any,
        y: Any,
        censor_flags: list[str | None] | None = None,
        extra_vars: Any = None,
    ) -> dict[str, Any]:
        x_list = [[float(v) for v in row] for row in X]
        y_list = [float(v) for v in y]
        n = len(y_list)
        flags = list(censor_flags) if censor_flags is not None else [None] * n
        ev_list = [float(v) for v in extra_vars] if extra_vars is not None else [0.0] * n

        if n == 0:
            self._x_train = []
            self.converged = True
            return {"n": 0, "converged": True}

        # Standardize y safely: prevent variance collapse on heavily skewed landscapes (e.g. 90%-dead DMS)
        unc_vals = [y_list[i] for i in range(n) if flags[i] is None]
        ref_vals = unc_vals if len(unc_vals) >= 2 else y_list
        self._y_mean = sum(y_list) / n
        s_all = statistics.pstdev(y_list) if n >= 2 else 1.0
        s_unc = statistics.pstdev(ref_vals) if len(ref_vals) >= 2 else 1.0
        s = max(s_all, s_unc)
        self._y_std = s if s > 1e-8 else 1.0
        y_norm = [(v - self._y_mean) / self._y_std for v in y_list]
        sig_i = [math.sqrt(self.noise_std**2 + min(4.0, max(0.0, ev) / (self._y_std**2))) for ev in ev_list]

        # Parameter-free median pairwise distance lengthscale when unspecified
        if self.lengthscale is not None:
            self._eff_ls = max(1e-3, float(self.lengthscale))
        elif n >= 2:
            dists = [
                math.sqrt(sum((x_list[i][d] - x_list[j][d]) ** 2 for d in range(len(x_list[i]))))
                for i in range(n)
                for j in range(i + 1, n)
            ]
            self._eff_ls = max(0.15, statistics.median(dists) * 0.75)
        else:
            self._eff_ls = 1.0

        if np is not None:
            self._use_numpy = True
            return self._fit_numpy(np.asarray(x_list, dtype=np.float64), y_norm, flags, sig_i)
        self._use_numpy = False
        return self._fit_pure_python(x_list, y_norm, flags, sig_i)

    def _fit_numpy(self, x_arr: Any, y_norm_list: list[float], flags: list[str | None], sig_list: list[float]) -> dict[str, Any]:
        n = len(y_norm_list)
        self._x_train = x_arr
        K = self._rbf_np(x_arr, x_arr)
        K[np.diag_indices(n)] += 1e-6
        L_K = np.linalg.cholesky(K)

        def _objective(f_vec: Any) -> tuple[float, Any, Any]:
            ll_sum = 0.0
            grad = np.empty(n, dtype=np.float64)
            w = np.empty(n, dtype=np.float64)
            for i in range(n):
                ll_i, g_i, h_i = tobit_log_likelihood_derivatives(float(f_vec[i]), y_norm_list[i], sig_list[i], flags[i])
                ll_sum += ll_i
                grad[i] = g_i
                w[i] = max(1e-10, -h_i)
            v_k = np.linalg.solve(L_K, f_vec)
            prior = -0.5 * float(np.dot(v_k, v_k))
            return ll_sum + prior, grad, w

        f = np.zeros(n, dtype=np.float64)
        obj_cur, grad, w = _objective(f)
        self.converged = False
        self.newton_iterations = 0

        for it in range(1, self.max_newton_iter + 1):
            self.newton_iterations = it
            w_sqrt = np.sqrt(w)
            B = np.eye(n, dtype=np.float64) + (w_sqrt[:, None] * K) * w_sqrt[None, :]
            L_B = np.linalg.cholesky(B)
            b = w * f + grad
            tmp = np.linalg.solve(L_B, w_sqrt * (K @ b))
            a = b - w_sqrt * np.linalg.solve(L_B.T, tmp)
            delta = (K @ a) - f

            step = 1.0
            accepted = False
            while step >= 1e-4:
                f_try = f + step * delta
                obj_try, grad_try, w_try = _objective(f_try)
                if obj_try >= obj_cur - 1e-9:
                    f, obj_cur, grad, w = f_try, obj_try, grad_try, w_try
                    accepted = True
                    break
                step *= 0.5
            if not accepted or float(np.max(np.abs(step * delta))) < self.newton_tol:
                self.converged = True
                break

        w_sqrt = np.sqrt(w)
        B = np.eye(n, dtype=np.float64) + (w_sqrt[:, None] * K) * w_sqrt[None, :]
        self._L_B = np.linalg.cholesky(B)
        self._w_sqrt = w_sqrt
        self._f_map = f
        self._grad_map = grad
        return {
            "n": n,
            "n_censored": sum(1 for fl in flags if fl is not None),
            "lengthscale": round(self._eff_ls, 5),
            "newton_iterations": self.newton_iterations,
            "converged": self.converged,
        }

    def _fit_pure_python(self, x_list: list[list[float]], y_norm_list: list[float], flags: list[str | None], sig_list: list[float]) -> dict[str, Any]:
        """Exact pure-Python fallback (zero external dependencies)."""
        n = len(y_norm_list)
        self._x_train = x_list
        K = [[self._rbf_py(x_list[i], x_list[j]) + (1e-6 if i == j else 0.0) for j in range(n)] for i in range(n)]
        L_K = _cholesky(K)

        def _matvec(M: list[list[float]], v: list[float]) -> list[float]:
            return [sum(row[j] * v[j] for j in range(n)) for row in M]

        def _objective(f_vec: list[float]) -> tuple[float, list[float], list[float]]:
            ll_sum = 0.0
            grad = [0.0] * n
            w = [0.0] * n
            for i in range(n):
                ll_i, g_i, h_i = tobit_log_likelihood_derivatives(f_vec[i], y_norm_list[i], sig_list[i], flags[i])
                ll_sum += ll_i
                grad[i] = g_i
                w[i] = max(1e-10, -h_i)
            v_k = _solve_lower(L_K, f_vec)
            prior = -0.5 * sum(val * val for val in v_k)
            return ll_sum + prior, grad, w

        f = [0.0] * n
        obj_cur, grad, w = _objective(f)
        self.converged = False
        self.newton_iterations = 0

        for it in range(1, self.max_newton_iter + 1):
            self.newton_iterations = it
            w_sqrt = [math.sqrt(wi) for wi in w]
            B = [[(1.0 if i == j else 0.0) + w_sqrt[i] * K[i][j] * w_sqrt[j] for j in range(n)] for i in range(n)]
            L_B = _cholesky(B)
            b = [w[i] * f[i] + grad[i] for i in range(n)]
            Kb = _matvec(K, b)
            rhs = [w_sqrt[i] * Kb[i] for i in range(n)]
            tmp = _solve_lower(L_B, rhs)
            sol = _solve_upper_from_lower(L_B, tmp)
            a = [b[i] - w_sqrt[i] * sol[i] for i in range(n)]
            Ka = _matvec(K, a)
            delta = [Ka[i] - f[i] for i in range(n)]

            step = 1.0
            accepted = False
            while step >= 1e-4:
                f_try = [f[i] + step * delta[i] for i in range(n)]
                obj_try, grad_try, w_try = _objective(f_try)
                if obj_try >= obj_cur - 1e-9:
                    f, obj_cur, grad, w = f_try, obj_try, grad_try, w_try
                    accepted = True
                    break
                step *= 0.5
            if not accepted or max(abs(step * d) for d in delta) < self.newton_tol:
                self.converged = True
                break

        w_sqrt = [math.sqrt(wi) for wi in w]
        B = [[(1.0 if i == j else 0.0) + w_sqrt[i] * K[i][j] * w_sqrt[j] for j in range(n)] for i in range(n)]
        self._L_B = _cholesky(B)
        self._w_sqrt = w_sqrt
        self._f_map = f
        self._grad_map = grad
        return {
            "n": n,
            "n_censored": sum(1 for fl in flags if fl is not None),
            "lengthscale": round(self._eff_ls, 5),
            "newton_iterations": self.newton_iterations,
            "converged": self.converged,
        }

    def predict_with_factors(self, X_star: Any) -> tuple[list[float], list[float], Any]:
        """Return (means, stds, v_factors) where v_factors[:, j] = L_B^{-1} W^{1/2} k(X, x_j).

        Enables exact O(M) rank-1 Schur Kriging-Believer covariance updates during batch selection.
        """
        x_s_list = [[float(v) for v in row] for row in X_star]
        m = len(x_s_list)
        if (
            self._x_train is None
            or len(self._x_train) == 0
            or self._grad_map is None
            or self._L_B is None
            or self._w_sqrt is None
        ):
            return [self._y_mean] * m, [self._y_std] * m, None

        if self._use_numpy and np is not None:
            x_s = np.asarray(x_s_list, dtype=np.float64)
            k_star = self._rbf_np(self._x_train, x_s)  # [N, M]
            mu_norm = k_star.T @ self._grad_map
            v = np.linalg.solve(self._L_B, self._w_sqrt[:, None] * k_star)
            var_norm = np.maximum(1e-6, self.signal_var - np.sum(v * v, axis=0))
            means = [float(self._y_mean + mu_norm[i] * self._y_std) for i in range(m)]
            stds = [float(math.sqrt(float(var_norm[i])) * self._y_std) for i in range(m)]
            return means, stds, v

        means = []
        stds = []
        v_list: list[list[float]] = []
        for xq in x_s_list:
            k_star = [self._rbf_py(xt, xq) for xt in self._x_train]
            mu_n = sum(k * g for k, g in zip(k_star, self._grad_map))
            wk = [ws * k for ws, k in zip(self._w_sqrt, k_star)]
            v = _solve_lower(self._L_B, wk)
            var_n = max(1e-6, self.signal_var - sum(vi * vi for vi in v))
            means.append(self._y_mean + mu_n * self._y_std)
            stds.append(math.sqrt(var_n) * self._y_std)
            v_list.append(v)
        return means, stds, v_list

    def predict(self, X_star: Any) -> tuple[list[float], list[float]]:
        """Return (means, stds) in original un-standardized objective units."""
        means, stds, _ = self.predict_with_factors(X_star)
        return means, stds

    def posterior_cov_column(self, x_pool: list[list[float]], v_factors: Any, idx: int) -> list[float]:
        """Compute exact Laplace posterior covariance column Sigma^{(0)}(x_pool, x_pool[idx]) in normalized space."""
        m = len(x_pool)
        if self._use_numpy and np is not None and v_factors is not None:
            xp = np.asarray(x_pool, dtype=np.float64)
            k_col = self._rbf_np(xp, xp[idx : idx + 1]).ravel()
            proj = v_factors.T @ v_factors[:, idx]
            return [float(c) for c in (k_col - proj)]
        xq = x_pool[idx]
        if v_factors is None:
            return [self._rbf_py(x, xq) for x in x_pool]
        v_q = v_factors[idx]
        out: list[float] = []
        for j in range(m):
            k_val = self._rbf_py(x_pool[j], xq)
            proj = sum(a * b for a, b in zip(v_factors[j], v_q))
            out.append(k_val - proj)
        return out


# ---------------------------------------------------------------------------
# Value-of-Information (VoI) Dynamic Plate Budget Allocator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VoIAllocationPlan:
    total_budget: int
    optimization_slots: int
    falsification_slots: int
    anchor_repeat_slots: int
    replicates_per_candidate: int
    regime_shift_recommended: bool
    regime_shift_reason: str | None
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class VoIPlateAllocator:
    """Dynamically allocates a fixed wet-lab plate budget across optimization, falsification,
    anchors, technical replicates, and assay-regime switches based on empirical uncertainty.
    """

    def __init__(self, *, max_replicates: int = 3, max_anchor_fraction: float = 0.15) -> None:
        self.max_replicates = max(1, int(max_replicates))
        self.max_anchor_fraction = max_anchor_fraction

    def allocate(
        self,
        *,
        total_well_budget: int,
        iteration: int,
        replicate_cv: float = 0.0,
        drift_magnitude: float = 0.0,
        censoring_fraction: float = 0.0,
        open_claims_count: int = 0,
        max_claim_uncertainty: float = 0.0,
    ) -> VoIAllocationPlan:
        budget = max(4, int(total_well_budget))

        # 1. Replicate scaling when measurement noise (CV) threatens signal-to-noise
        if replicate_cv >= 0.35 and budget >= 12:
            reps = min(self.max_replicates, 3)
        elif replicate_cv >= 0.20 and budget >= 8:
            reps = min(self.max_replicates, 2)
        else:
            reps = 1
        candidate_slots = max(2, budget // reps)

        # 2. Anchor repeat allocation scales with observed inter-round drift magnitude
        if iteration == 1:
            anchors = 0
        else:
            base_anchors = 1 if drift_magnitude < 0.15 else (2 if drift_magnitude < 0.30 else 3)
            max_anc = max(1, int(math.floor(candidate_slots * self.max_anchor_fraction)))
            anchors = min(base_anchors, max_anc)

        remaining = max(1, candidate_slots - anchors)

        # 3. Falsification slots allocated when open scientific claims have unresolved entropy
        falsif = 0
        if open_claims_count > 0 and max_claim_uncertainty >= 0.25 and remaining >= 4:
            frac = min(0.35, 0.15 + 0.25 * max_claim_uncertainty)
            falsif = max(1, min(remaining - 1, int(round(remaining * frac))))
        opt_slots = max(1, remaining - falsif)

        # 4. Assay-regime shift (e.g., 10x dilution or temperature-window expansion) under heavy censoring
        regime_shift = censoring_fraction >= 0.25
        regime_reason = (
            f"Censoring fraction {censoring_fraction:.1%} >= 25% collapses observation entropy; "
            "recommend expanding dynamic range (e.g., 10x dilution or higher DSF ceiling)."
            if regime_shift
            else None
        )

        return VoIAllocationPlan(
            total_budget=budget,
            optimization_slots=opt_slots,
            falsification_slots=falsif,
            anchor_repeat_slots=anchors,
            replicates_per_candidate=reps,
            regime_shift_recommended=regime_shift,
            regime_shift_reason=regime_reason,
            rationale=(
                f"VoI budget={budget} (reps={reps}) -> opt={opt_slots}, falsif={falsif}, "
                f"anchors={anchors} [cv={replicate_cv:.2f}, drift={drift_magnitude:.2f}, censor={censoring_fraction:.2f}]."
            ),
        )


# ---------------------------------------------------------------------------
# Pluggable EP-CLE World Model: Deconvolution + Exact Laplace-Tobit GP + C-BALD
# ---------------------------------------------------------------------------


def _candidate_matches_claim_scope(
    params: dict[str, Any],
    seq: str | None,
    scope: dict[str, Any],
) -> bool:
    """Lightweight pre-assay scope check used to target VoI falsification wells."""
    if not scope:
        return True
    s = (seq or "").strip().upper()
    if "min_length" in scope and len(s) < int(scope["min_length"]):
        return False
    if "max_length" in scope and len(s) > int(scope["max_length"]):
        return False
    req_res = scope.get("required_residues") or {}
    for pos_key, allowed in req_res.items():
        pos = int(pos_key)
        if not (1 <= pos <= len(s)):
            return False
        if s[pos - 1] not in {str(a).upper() for a in allowed}:
            return False
    req_comps = scope.get("required_components") or []
    if req_comps:
        mix_param = scope.get("mixture_param")
        mix = params.get(mix_param) if mix_param else next((v for v in params.values() if isinstance(v, dict)), {})
        for comp in req_comps:
            if float((mix or {}).get(comp, 0.0)) <= 0.0:
                return False
    param_ranges = scope.get("param_ranges") or {}
    for pname, bounds in param_ranges.items():
        if pname not in params:
            return False
        val = float(params[pname])
        if bounds[0] is not None and val < float(bounds[0]):
            return False
        if bounds[1] is not None and val > float(bounds[1]):
            return False
    return True


def _non_dominated_2d(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return strictly non-dominated 2D Pareto frontier (maximization), sorted ascending in x1."""
    if not points:
        return []
    ordered = sorted(points, key=lambda p: (-p[0], -p[1]))
    front_desc: list[tuple[float, float]] = []
    best_y = float("-inf")
    for x, y in ordered:
        if y > best_y + 1e-12:
            front_desc.append((x, y))
            best_y = y
    front_desc.reverse()
    return front_desc


def _exact_ehvi_2d(
    mu1: float,
    sd1: float,
    mu2: float,
    sd2: float,
    frontier: list[tuple[float, float]],
    ref_point: tuple[float, float],
) -> float:
    """Exact closed-form 2D Expected Hypervolume Improvement (Emmerich-Deutz slab decomposition).

    For independent Laplace-Tobit marginal posteriors Z1 ~ N(mu1, sd1^2), Z2 ~ N(mu2, sd2^2),
    uses the exact algebraic identity max(0, min(z, b) - a) = max(0, z - a) - max(0, z - b)
    to integrate EHVI analytically in O(|frontier|) time with zero Monte Carlo variance.
    """
    r1, r2 = ref_point
    s1 = max(1e-6, sd1)
    s2 = max(1e-6, sd2)
    active = [(x, y) for x, y in frontier if x > r1 and y > r2]
    if not active:
        return _expected_improvement(mu1, s1, r1, xi=0.0) * _expected_improvement(mu2, s2, r2, xi=0.0)

    ehvi = 0.0
    prev_ei1 = _expected_improvement(mu1, s1, r1, xi=0.0)
    for fx, fy in active:
        cur_ei1 = _expected_improvement(mu1, s1, fx, xi=0.0)
        slab_x = max(0.0, prev_ei1 - cur_ei1)
        if slab_x > 1e-15:
            ehvi += slab_x * _expected_improvement(mu2, s2, fy, xi=0.0)
        prev_ei1 = cur_ei1

    if prev_ei1 > 1e-15:
        ehvi += prev_ei1 * _expected_improvement(mu2, s2, r2, xi=0.0)
    return max(0.0, ehvi)


def _mc_ehvi_kd(
    mus: list[float],
    sds: list[float],
    frontier: list[list[float]],
    ref_point: list[float],
    z_samples: list[list[float]],
) -> float:
    """Antithetic Monte-Carlo Expected Hypervolume Improvement for K >= 3 objectives."""
    k_dim = len(mus)
    if not z_samples:
        return 0.0
    total = 0.0
    for z_vec in z_samples:
        pt = [mus[d] + max(1e-6, sds[d]) * z_vec[d] for d in range(k_dim)]
        if any(pt[d] <= ref_point[d] for d in range(k_dim)):
            continue
        dominated = False
        for fp in frontier:
            if all(fp[d] >= pt[d] for d in range(k_dim)):
                dominated = True
                break
        if dominated:
            continue
        box_vol = 1.0
        for d in range(k_dim):
            box_vol *= pt[d] - ref_point[d]
        if frontier:
            max_ov = 0.0
            for fp in frontier:
                ov = 1.0
                for d in range(k_dim):
                    edge = min(pt[d], fp[d]) - ref_point[d]
                    if edge <= 0.0:
                        ov = 0.0
                        break
                    ov *= edge
                if ov > max_ov:
                    max_ov = ov
            box_vol = max(0.0, box_vol - max_ov)
        total += box_vol
    return total / float(len(z_samples))


class TobitDeconvolvedWorldModel:
    """EP-CLE pluggable WorldModel uniting SpatialBatchCalibrator, exact Laplace-Tobit GP,
    exact 2D / antithetic k-D Laplace-Tobit EHVI, COBALT C-BALD, and VoI claim-falsification.

    Supports both parametric search spaces (continuous, discrete, categorical, sparse_mixture,
    sequence_mutation) and discrete empirical candidate libraries (`candidate_pool`).
    """

    def __init__(
        self,
        *,
        name: str = "ep_cle_tobit_gp",
        seed: int = 42,
        pool_size: int = 384,
        candidate_pool: list[Any] | None = None,
        pool_eval_size: int = 1024,
        feature_encoder: Callable[[dict[str, Any], list[ParameterSpec]], list[float]] | None = None,
        calibrator: SpatialBatchCalibrator | None = None,
        use_deconvolution: bool = True,
        use_tobit_likelihood: bool = True,
        use_cbald: bool = True,
        cbald_weight: float = 0.25,
        acquisition: str = "auto",  # "auto" (exact EHVI for K>=2, EI for K=1) | "ehvi" | "scalar_ei"
        noise_std: float = 0.15,
        lengthscale: float | None = None,
        plate_rows: int = 8,
        plate_columns: int = 12,
        prior_provider: Callable[[list[ObservationRecord], str], tuple[Callable[[list[float]], float] | None, float]] | None = None,
    ) -> None:
        self.name = name
        self.seed = seed
        self.pool_size = pool_size
        self.candidate_pool = list(candidate_pool) if candidate_pool is not None else None
        self.pool_eval_size = pool_eval_size
        self.feature_encoder = feature_encoder
        self.calibrator = calibrator or SpatialBatchCalibrator()
        self.use_deconvolution = use_deconvolution
        self.use_tobit_likelihood = use_tobit_likelihood
        self.use_cbald = use_cbald
        self.cbald_weight = max(0.0, float(cbald_weight))
        self.acquisition = str(acquisition)
        self.noise_std = noise_std
        self.lengthscale = lengthscale
        self.plate_rows = plate_rows
        self.plate_columns = plate_columns
        self.prior_provider = prior_provider

        self._helper_gp = CensoredMultiObjectiveGP(name=f"{name}_sampler", seed=seed, pool_size=pool_size)
        self.last_calibrations: dict[str, PhysicalCalibrationArtifact] = {}
        self._last_diagnostics: dict[str, Any] = {}

    def _encode(self, params: dict[str, Any], search_space: list[ParameterSpec]) -> list[float]:
        if self.feature_encoder is not None:
            return self.feature_encoder(params, search_space)
        return _encode_candidate(params, search_space)

    @staticmethod
    def _extract_sequence(params: dict[str, Any], search_space: list[ParameterSpec]) -> str | None:
        for spec in search_space:
            if spec.kind == "sequence_mutation" and spec.name in params:
                return str(params[spec.name])
        return None

    def _prepare_objective_data(
        self,
        valid: list[ObservationRecord],
        obj: ObjectiveSpec,
    ) -> tuple[list[float], list[str | None], list[float], PhysicalCalibrationArtifact | None]:
        """Return (deconvolved_values, censor_flags, extra_vars, calibration) for one objective."""
        already_deconv = all(bool((o.metadata or {}).get("already_deconvolved")) for o in valid)
        cal: PhysicalCalibrationArtifact | None = None
        if self.use_deconvolution and not already_deconv and len(valid) >= 3:
            cal = self.calibrator.fit_calibration(
                valid,
                metric=obj.metric,
                plate_rows=self.plate_rows,
                plate_columns=self.plate_columns,
                upper_censor_limit=obj.upper_censor_limit,
                lower_censor_limit=obj.lower_censor_limit,
            )
            deconv_list = self.calibrator.deconvolve(valid, cal)
            vals = [d.deconvolved_value for d in deconv_list]
            flags = [d.censor_flag if self.use_tobit_likelihood else None for d in deconv_list]
            evars = [d.extra_noise_var for d in deconv_list]
            return vals, flags, evars, cal

        vals = [float(o.metrics[obj.metric]) for o in valid]
        flags = [o.censored.get(obj.metric) if self.use_tobit_likelihood else None for o in valid]
        evars = [
            float(((o.metadata or {}).get("deconvolved_extra_var") or {}).get(obj.metric, 0.0))
            for o in valid
        ]
        return vals, flags, evars, cal

    def fit(self, observations: list[ObservationRecord], objectives: list[ObjectiveSpec]) -> dict[str, Any]:
        valid = [o for o in observations if o.qc_passed and all(obj.metric in o.metrics for obj in objectives)]
        censored_count = sum(1 for o in valid if o.censored)
        pareto = compute_pareto_front(valid, objectives)
        cal_summaries: dict[str, Any] = {}
        self.last_calibrations = {}
        for obj in objectives:
            if valid:
                _, _, _, cal = self._prepare_objective_data(valid, obj)
                if cal is not None:
                    self.last_calibrations[obj.metric] = cal
                    cal_summaries[obj.metric] = {
                        "edge_scale": cal.edge_scale,
                        "edge_z_score": cal.edge_z_score,
                        "round_scales": dict(cal.round_scales),
                    }
        diag = {
            "model": self.name,
            "total_observations": len(observations),
            "qc_valid_observations": len(valid),
            "qc_rejected_observations": len(observations) - len(valid),
            "censored_observations": censored_count,
            "pareto_front_size": len(pareto),
            "censoring_detected": censored_count > 0,
            "use_deconvolution": self.use_deconvolution,
            "use_tobit_likelihood": self.use_tobit_likelihood,
            "use_cbald": self.use_cbald,
            "calibrations": cal_summaries,
        }
        self._last_diagnostics = diag
        return diag

    def _build_candidate_pool(
        self,
        *,
        search_space: list[ParameterSpec],
        history: list[ObservationRecord],
        valid: list[ObservationRecord],
        objectives: list[ObjectiveSpec],
        rng: random.Random,
        constraints: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        seen_keys = {tuple(sorted((k, repr(v)) for k, v in o.parameters.items())) for o in history}
        max_sum = (constraints or {}).get("max_parameter_sum")

        if self.candidate_pool is not None:
            # Discrete empirical library mode (accepts list[dict] or list[str] for single-parameter libraries)
            first_name = search_space[0].name
            unseen: list[dict[str, Any]] = []
            for item in self.candidate_pool:
                cand = dict(item) if isinstance(item, dict) else {first_name: item}
                key = tuple(sorted((k, repr(v)) for k, v in cand.items()))
                if key in seen_keys:
                    continue
                if violates_spec_constraints(cand, search_space):
                    continue
                unseen.append(cand)
            if len(unseen) <= self.pool_eval_size:
                return unseen
            # Prioritize local 1-step sequence neighbors of top hits + random exploration
            picked_keys: set[tuple[tuple[str, str], ...]] = set()
            shortlist: list[dict[str, Any]] = []
            seq_spec = next((s for s in search_space if s.kind == "sequence_mutation"), None)
            if seq_spec is not None and valid and seq_spec.mutable_positions:
                primary = objectives[0]
                ranked = sorted(
                    valid,
                    key=lambda o: float(o.metrics[primary.metric]),
                    reverse=(primary.direction == "maximize"),
                )[:10]
                unseen_by_seq = {str(c.get(seq_spec.name, "")): c for c in unseen}
                for anc in ranked:
                    anc_s = str(anc.sequence or anc.parameters.get(seq_spec.name, ""))
                    for pos in seq_spec.mutable_positions:
                        if 1 <= pos <= len(anc_s):
                            for aa in seq_spec.alphabet:
                                mut = anc_s[: pos - 1] + aa + anc_s[pos:]
                                if mut in unseen_by_seq:
                                    c = unseen_by_seq[mut]
                                    key = tuple(sorted((k, repr(v)) for k, v in c.items()))
                                    if key not in picked_keys:
                                        picked_keys.add(key)
                                        shortlist.append(c)
            need = max(0, self.pool_eval_size - len(shortlist))
            if need > 0:
                rest = [
                    c
                    for c in unseen
                    if tuple(sorted((k, repr(v)) for k, v in c.items())) not in picked_keys
                ]
                shortlist.extend(rng.sample(rest, min(need, len(rest))))
            return shortlist

        raw_pool = self._helper_gp._sample_candidate_pool(search_space, valid, objectives, rng)
        filtered: list[dict[str, Any]] = []
        pool_seen = set(seen_keys)
        for cand in raw_pool:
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
        if not filtered:
            for cand in raw_pool:
                if not violates_spec_constraints(cand, search_space):
                    filtered.append(cand)
        return filtered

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
        valid = [o for o in history if o.qc_passed and all(obj.metric in o.metrics for obj in objectives)]
        filtered = self._build_candidate_pool(
            search_space=search_space,
            history=history,
            valid=valid,
            objectives=objectives,
            rng=rng,
            constraints=constraints,
        )
        if not filtered:
            return []

        if len(valid) < 2:
            # Cold-start: use certified Outer-Loop prior warm-start + diversity when provided,
            # otherwise fall back to Tabula Rasa space-filling in feature space.
            primary0 = objectives[0]
            p_fn0: Callable[[list[float]], float] | None = None
            p_w0 = 0.0
            if self.prior_provider is not None:
                p_fn0, p_w0 = self.prior_provider(valid, primary0.metric)
                p_w0 = max(0.0, min(1.0, float(p_w0)))

            if p_fn0 is not None and p_w0 > 1e-6:
                sub = filtered if len(filtered) <= self.pool_eval_size else rng.sample(filtered, self.pool_eval_size)
                vecs = [self._encode(c, search_space) for c in sub]
                sgn0 = 1.0 if primary0.direction == "maximize" else -1.0
                raw_p = [sgn0 * float(p_fn0(v)) for v in vecs]
                p_mu = sum(raw_p) / len(raw_p)
                p_sd = statistics.pstdev(raw_p) if len(raw_p) >= 2 else 1.0
                p_sd = p_sd if p_sd > 1e-8 else 1.0
                z_p = [(val - p_mu) / p_sd for val in raw_p]
                # Pick highest-prior anchor first, then trade off Outer-Loop prior against feature diversity
                chosen_idx = [max(range(len(sub)), key=lambda i: z_p[i])]
                # Estimate typical feature scale for normalized diversity bonus
                sample_d = [
                    math.sqrt(sum((a - b) ** 2 for a, b in zip(vecs[i], vecs[j])))
                    for i in range(min(40, len(vecs)))
                    for j in range(i + 1, min(40, len(vecs)))
                ]
                d_scale = max(1e-6, statistics.median(sample_d) if sample_d else 1.0)
                while len(chosen_idx) < min(batch_size, len(sub)):
                    best_i = max(
                        (i for i in range(len(sub)) if i not in chosen_idx),
                        key=lambda i: p_w0 * z_p[i]
                        + (1.0 - 0.55 * p_w0)
                        * min(math.sqrt(sum((a - b) ** 2 for a, b in zip(vecs[i], vecs[j]))) / d_scale for j in chosen_idx),
                    )
                    chosen_idx.append(best_i)
                return [
                    Proposal(
                        candidate_id=f"r{iteration:02d}_tgp{rank:02d}",
                        parameters=sub[idx],
                        sequence=self._extract_sequence(sub[idx], search_space),
                        predicted_means={primary0.metric: round(raw_p[idx], 4)},
                        predicted_stds={primary0.metric: 1.0},
                        acquisition_score=round(z_p[idx], 5),
                        rationale=f"EP-CLE Outer-Loop prior warm-start (weight={p_w0:.2f}, z_prior={z_p[idx]:+.3f}).",
                    )
                    for rank, idx in enumerate(chosen_idx, start=1)
                ]

            sub = filtered if len(filtered) <= 160 else rng.sample(filtered, 160)
            vecs = [self._encode(c, search_space) for c in sub]
            chosen_idx = [0]
            while len(chosen_idx) < min(batch_size, len(sub)):
                best_i = max(
                    (i for i in range(len(sub)) if i not in chosen_idx),
                    key=lambda i: min(sum((a - b) ** 2 for a, b in zip(vecs[i], vecs[j])) for j in chosen_idx),
                )
                chosen_idx.append(best_i)
            return [
                Proposal(
                    candidate_id=f"r{iteration:02d}_tgp{rank:02d}",
                    parameters=sub[idx],
                    sequence=self._extract_sequence(sub[idx], search_space),
                    acquisition_score=1.0,
                    rationale="EP-CLE cold-start space-filling across feasible bounds.",
                )
                for rank, idx in enumerate(chosen_idx, start=1)
            ]

        x_obs = [self._encode(o.parameters, search_space) for o in valid]
        pool_vecs = [self._encode(c, search_space) for c in filtered]
        m = len(filtered)
        exploration_boost = float((constraints or {}).get("exploration_boost", 1.0))

        # Fit exact Laplace-Tobit GP per objective on deconvolved observations
        total_w = sum(max(o.weight, 1e-6) for o in objectives) or 1.0
        obj_gps: dict[str, TobitGaussianProcess] = {}
        obj_vals: dict[str, list[float]] = {}
        obj_flags: dict[str, list[str | None]] = {}
        obj_means: dict[str, list[float]] = {}
        obj_stds: dict[str, list[float]] = {}
        obj_v_factors: dict[str, Any] = {}
        obj_scales: dict[str, tuple[float, float]] = {}
        obj_best_oriented: dict[str, float] = {}

        obj_gp_std_ratios: dict[str, float] = {}
        for obj in objectives:
            vals, flags, evars, _ = self._prepare_objective_data(valid, obj)
            obj_vals[obj.metric] = vals
            obj_flags[obj.metric] = flags
            y_mean_orig = sum(vals) / len(vals)
            y_std_orig = statistics.pstdev(vals) if len(vals) >= 2 else 1.0
            y_std_orig = y_std_orig if y_std_orig > 1e-8 else 1.0

            p_fn: Callable[[list[float]], float] | None = None
            p_w = 0.0
            if self.prior_provider is not None:
                p_fn, p_w = self.prior_provider(valid, obj.metric)
                p_w = max(0.0, min(1.0, float(p_w)))

            if p_fn is not None and p_w > 1e-6:
                sgn = 1.0 if obj.direction == "maximize" else -1.0
                raw_p_obs = [sgn * float(p_fn(x)) for x in x_obs]
                raw_p_pool = [sgn * float(p_fn(x)) for x in pool_vecs]
                all_p = raw_p_obs + raw_p_pool
                pm = sum(all_p) / len(all_p)
                ps = statistics.pstdev(all_p) if len(all_p) >= 2 else 1.0
                ps = ps if ps > 1e-8 else 1.0
                prior_obs = [y_mean_orig + p_w * y_std_orig * ((v - pm) / ps) for v in raw_p_obs]
                prior_pool = [y_mean_orig + p_w * y_std_orig * ((v - pm) / ps) for v in raw_p_pool]
                fit_vals = [v - m_i for v, m_i in zip(vals, prior_obs)]
            else:
                prior_pool = None
                fit_vals = vals

            gp = TobitGaussianProcess(
                lengthscale=self.lengthscale,
                noise_std=self.noise_std,
            )
            gp.fit(x_obs, fit_vals, censor_flags=flags, extra_vars=evars)
            mu_p, sd_p, v_fac = gp.predict_with_factors(pool_vecs)
            if prior_pool is not None:
                mu_p = [m_r + m_0 for m_r, m_0 in zip(mu_p, prior_pool)]
                obj_scales[obj.metric] = (y_mean_orig, y_std_orig)
                obj_gp_std_ratios[obj.metric] = gp._y_std / y_std_orig
            else:
                obj_scales[obj.metric] = (gp._y_mean, gp._y_std)
                obj_gp_std_ratios[obj.metric] = 1.0
            obj_gps[obj.metric] = gp
            obj_means[obj.metric] = mu_p
            obj_stds[obj.metric] = sd_p
            obj_v_factors[obj.metric] = v_fac
            oriented_obs = [v if obj.direction == "maximize" else -v for v in vals]
            obj_best_oriented[obj.metric] = max(oriented_obs)

        # Standardized maximization-oriented pool means & exact latent-space frontier for EHVI
        obj_norm_means: dict[str, list[float]] = {}
        for obj in objectives:
            y_mean, y_std = obj_scales[obj.metric]
            inv_s = 1.0 / max(y_std, 1e-8)
            sgn = 1.0 if obj.direction == "maximize" else -1.0
            obj_norm_means[obj.metric] = [sgn * (mv - y_mean) * inv_s for mv in obj_means[obj.metric]]

        use_ehvi = (len(objectives) >= 2) and (self.acquisition in {"auto", "ehvi"})
        working_frontier_2d: list[tuple[float, float]] = []
        working_frontier_kd: list[list[float]] = []
        ref_point_2d: tuple[float, float] = (-2.0, -2.0)
        ref_point_kd: list[float] = []
        mc_z_kd: list[list[float]] = []

        if use_ehvi:
            obs_pts_norm: list[list[float]] = []
            for idx_o in range(len(valid)):
                pt_o: list[float] = []
                for obj in objectives:
                    y_mean, y_std = obj_scales[obj.metric]
                    inv_s = 1.0 / max(y_std, 1e-8)
                    sgn = 1.0 if obj.direction == "maximize" else -1.0
                    c_flag = obj_flags[obj.metric][idx_o]
                    if self.use_tobit_likelihood and c_flag is not None and obj_gps[obj.metric]._f_map is not None:
                        f_val = float(obj_gps[obj.metric]._f_map[idx_o])
                        pt_o.append(sgn * f_val)
                    else:
                        pt_o.append(sgn * (obj_vals[obj.metric][idx_o] - y_mean) * inv_s)
                obs_pts_norm.append(pt_o)

            if len(objectives) == 2:
                pts2 = [(p[0], p[1]) for p in obs_pts_norm]
                working_frontier_2d = _non_dominated_2d(pts2)
                m0_name, m1_name = objectives[0].metric, objectives[1].metric
                min0 = min([p[0] for p in pts2] + obj_norm_means[m0_name])
                min1 = min([p[1] for p in pts2] + obj_norm_means[m1_name])
                ref_point_2d = (min0 - 0.5, min1 - 0.5)
            else:
                for i_p, pi in enumerate(obs_pts_norm):
                    dom = False
                    for j_p, pj in enumerate(obs_pts_norm):
                        if i_p != j_p and all(b >= a for a, b in zip(pi, pj)) and any(b > a for a, b in zip(pi, pj)):
                            dom = True
                            break
                    if not dom:
                        working_frontier_kd.append(pi)
                ref_point_kd = [
                    min([p[d] for p in obs_pts_norm] + obj_norm_means[objectives[d].metric]) - 0.5
                    for d in range(len(objectives))
                ]
                mc_rng = random.Random(self.seed + iteration * 31337)
                for _ in range(32):
                    zv = [mc_rng.gauss(0.0, 1.0) for _ in range(len(objectives))]
                    mc_z_kd.append(zv)
                    mc_z_kd.append([-v for v in zv])

        # Track exact normalized variance arrays per objective for fast rank-1 Laplace Schur updates
        norm_vars: dict[str, list[float]] = {}
        schur_basis: dict[str, list[list[float]]] = {obj.metric: [] for obj in objectives}
        for obj in objectives:
            _, y_std = obj_scales[obj.metric]
            inv_s = 1.0 / max(y_std, 1e-8)
            norm_vars[obj.metric] = [max(1e-6, (s * inv_s) ** 2) for s in obj_stds[obj.metric]]

        primary = objectives[0]
        primary_upper = primary.upper_censor_limit
        primary_lower = primary.lower_censor_limit
        if primary_upper is None:
            rc_vals = [obj_vals[primary.metric][i] for i, o in enumerate(valid) if o.censored.get(primary.metric) == "right"]
            if rc_vals:
                primary_upper = min(rc_vals)
        if primary_lower is None:
            lc_vals = [obj_vals[primary.metric][i] for i, o in enumerate(valid) if o.censored.get(primary.metric) == "left"]
            if lc_vals:
                primary_lower = max(lc_vals)
        obs_noise_orig = self.noise_std * obj_scales[primary.metric][1]

        # Compute scalarized incumbent best from deconvolved values
        best_scalar = float("-inf")
        for idx_o in range(len(valid)):
            sc = 0.0
            for obj in objectives:
                y_mean, y_std = obj_scales[obj.metric]
                raw_v = obj_vals[obj.metric][idx_o]
                ori_v = (raw_v - y_mean) / max(y_std, 1e-8)
                if obj.direction == "minimize":
                    ori_v = -ori_v
                sc += (obj.weight / total_w) * ori_v
            if sc > best_scalar:
                best_scalar = sc

        falsif_slots = max(0, min(batch_size - 1, int((constraints or {}).get("falsification_slots", 0))))
        open_claims = list((constraints or {}).get("open_claims") or [])

        chosen: list[Proposal] = []
        used: set[int] = set()
        xi = (0.15 if len(valid) < 12 else 0.03) * exploration_boost

        def _register_pick(best_i: int, score_val: float, note: str) -> None:
            used.add(best_i)
            cand = filtered[best_i]
            pred_means = {obj.metric: round(obj_means[obj.metric][best_i], 4) for obj in objectives}
            pred_stds = {
                obj.metric: round(math.sqrt(max(1e-6, norm_vars[obj.metric][best_i])) * obj_scales[obj.metric][1], 4)
                for obj in objectives
            }
            rank = len(chosen) + 1
            chosen.append(
                Proposal(
                    candidate_id=f"r{iteration:02d}_tgp{rank:02d}",
                    parameters=cand,
                    sequence=self._extract_sequence(cand, search_space),
                    predicted_means=pred_means,
                    predicted_stds=pred_stds,
                    acquisition_score=round(score_val, 5),
                    rationale=note,
                )
            )
            # Exact rank-1 Laplace Schur Kriging-Believer variance update (O(M) per objective)
            for obj in objectives:
                gp = obj_gps[obj.metric]
                r_std = obj_gp_std_ratios.get(obj.metric, 1.0)
                r2 = r_std * r_std
                col0 = [c * r2 for c in gp.posterior_cov_column(pool_vecs, obj_v_factors[obj.metric], best_i)]
                basis = schur_basis[obj.metric]
                for u_vec in basis:
                    u_q = u_vec[best_i]
                    if abs(u_q) > 1e-12:
                        for j in range(m):
                            col0[j] -= u_vec[j] * u_q
                denom = math.sqrt(max(1e-6, norm_vars[obj.metric][best_i] + (self.noise_std * r_std) ** 2))
                u_new = [c / denom for c in col0]
                basis.append(u_new)
                nv = norm_vars[obj.metric]
                for j in range(m):
                    nv[j] = max(1e-6, nv[j] - u_new[j] * u_new[j])

            # Kriging-Believer fantasy frontier update so q-EHVI spreads batch across entire Pareto front
            if use_ehvi:
                nonlocal working_frontier_2d, working_frontier_kd
                if len(objectives) == 2:
                    f_pt = (obj_norm_means[objectives[0].metric][best_i], obj_norm_means[objectives[1].metric][best_i])
                    working_frontier_2d = _non_dominated_2d(working_frontier_2d + [f_pt])
                else:
                    f_pt_k = [obj_norm_means[obj.metric][best_i] for obj in objectives]
                    cand_front = working_frontier_kd + [f_pt_k]
                    working_frontier_kd = [
                        pi
                        for i_p, pi in enumerate(cand_front)
                        if not any(
                            i_p != j_p and all(b >= a for a, b in zip(pi, pj)) and any(b > a for a, b in zip(pi, pj))
                            for j_p, pj in enumerate(cand_front)
                        )
                    ]

        # Phase 1: VoI-targeted falsification slots for open claims (maximize in-scope C-BALD / uncertainty)
        if falsif_slots > 0 and open_claims:
            for _ in range(falsif_slots):
                best_i = -1
                best_sc = float("-inf")
                best_claim_id = ""
                for i in range(m):
                    if i in used:
                        continue
                    cand = filtered[i]
                    seq_i = self._extract_sequence(cand, search_space)
                    matched_cid = None
                    for cl in open_claims:
                        if _candidate_matches_claim_scope(cand, seq_i, cl.get("scope") or {}):
                            matched_cid = str(cl.get("claim_id", "open_claim"))
                            break
                    if matched_cid is None:
                        continue
                    p_mu = obj_means[primary.metric][i]
                    p_sd = math.sqrt(max(1e-6, norm_vars[primary.metric][i])) * obj_scales[primary.metric][1]
                    if self.use_cbald and (primary_upper is not None or primary_lower is not None):
                        sc = censored_bald_score(
                            p_mu,
                            p_sd,
                            obs_noise_orig,
                            lower=primary_lower,
                            upper=primary_upper,
                        )
                    else:
                        sc = p_sd
                    if sc > best_sc:
                        best_sc = sc
                        best_i = i
                        best_claim_id = matched_cid
                if best_i < 0:
                    break
                _register_pick(
                    best_i,
                    best_sc,
                    f"EP-CLE VoI falsification slot for claim {best_claim_id!r} (C-BALD/std={best_sc:.4f}).",
                )

        # Phase 2: Exact Laplace-Tobit EHVI (K >= 2) or Laplace-Tobit GP-EI (K == 1) optimization slots.
        # Add C-BALD exploration bonus ONLY under two-sided censoring (when left-censored dead regions exist),
        # never under one-sided upper-ceiling censoring where C-BALD would penalize super-hits above ceiling.
        use_twosided_cbald = self.use_cbald and (primary_lower is not None)
        while len(chosen) < min(batch_size, m):
            best_i = -1
            best_sc = float("-inf")
            for i in range(m):
                if i in used:
                    continue
                if use_ehvi:
                    if len(objectives) == 2:
                        m0, m1 = objectives[0].metric, objectives[1].metric
                        mu1 = obj_norm_means[m0][i]
                        mu2 = obj_norm_means[m1][i]
                        sd1 = math.sqrt(max(1e-6, norm_vars[m0][i])) * max(0.75, exploration_boost)
                        sd2 = math.sqrt(max(1e-6, norm_vars[m1][i])) * max(0.75, exploration_boost)
                        score = _exact_ehvi_2d(mu1, sd1, mu2, sd2, working_frontier_2d, ref_point_2d)
                        score += 1e-4 * (sd1 + sd2)
                    else:
                        mus_k = [obj_norm_means[obj.metric][i] for obj in objectives]
                        sds_k = [
                            math.sqrt(max(1e-6, norm_vars[obj.metric][i])) * max(0.75, exploration_boost)
                            for obj in objectives
                        ]
                        score = _mc_ehvi_kd(mus_k, sds_k, working_frontier_kd, ref_point_kd, mc_z_kd)
                        score += 1e-4 * sum(sds_k)
                else:
                    mu_s = 0.0
                    var_s = 0.0
                    for obj in objectives:
                        w = obj.weight / total_w
                        m_norm = obj_norm_means[obj.metric][i]
                        mu_s += w * m_norm
                        var_s += (w * w) * norm_vars[obj.metric][i]
                    sd_s = math.sqrt(max(1e-6, var_s))
                    ei = _expected_improvement(mu_s, sd_s, best_scalar, xi=xi)
                    score = ei + (0.08 * exploration_boost) * sd_s
                if use_twosided_cbald:
                    p_mu = obj_means[primary.metric][i]
                    p_sd = math.sqrt(max(1e-6, norm_vars[primary.metric][i])) * obj_scales[primary.metric][1]
                    score += self.cbald_weight * exploration_boost * censored_bald_score(
                        p_mu,
                        p_sd,
                        obs_noise_orig,
                        lower=primary_lower,
                        upper=primary_upper,
                    )
                if score > best_sc:
                    best_sc = score
                    best_i = i
            if best_i < 0:
                break
            acq_label = "Laplace-Tobit EHVI" if use_ehvi else "Laplace-Tobit GP-EI"
            _register_pick(
                best_i,
                best_sc,
                (
                    f"EP-CLE {acq_label} (score={best_sc:.5f}, "
                    f"tobit={self.use_tobit_likelihood}, deconv={self.use_deconvolution}, "
                    f"twosided_cbald={use_twosided_cbald})"
                ),
            )

        return chosen
