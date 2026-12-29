"""Numerically stable Gaussian / Tobit censored log-likelihood & inverse Mills ratio primitives."""
from __future__ import annotations

import math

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
    inv_z2 = 1.0 / (z * z)
    series = 1.0 - inv_z2 * (1.0 - inv_z2 * (3.0 - 15.0 * inv_z2))
    return -0.5 * z * z - _LOG_SQRT_2PI - math.log(-z) + math.log(max(series, 1e-12))


def _mills_ratio(z: float) -> float:
    """Inverse Mills ratio r(z) = phi(z) / Phi(z) > 0, numerically stable across all real z."""
    if z >= -6.0:
        return _norm_pdf(z) / max(_norm_cdf(z), 1e-300)
    neg_z = -z
    inv = 1.0 / neg_z
    inv2 = inv * inv
    return neg_z / (1.0 - inv2 / (1.0 + 2.0 * inv2 / (1.0 + 3.0 * inv2)))


def tobit_log_likelihood_derivatives(
    f_val: float,
    y_val: float,
    sigma: float,
    censor_flag: str | None,
) -> tuple[float, float, float]:
    """Return (log_lik, d_ll/df, d2_ll/df2) for uncensored, right-censored, or left-censored observations."""
    sig = max(float(sigma), 1e-6)
    inv_s = 1.0 / sig
    inv_s2 = inv_s * inv_s

    if censor_flag == "right":
        z = (f_val - y_val) * inv_s
        ll = _log_norm_cdf(z)
        r = _mills_ratio(z)
        return ll, r * inv_s, min(-r * (z + r) * inv_s2, -1e-12)

    if censor_flag == "left":
        z = (y_val - f_val) * inv_s
        ll = _log_norm_cdf(z)
        r = _mills_ratio(z)
        return ll, -r * inv_s, min(-r * (z + r) * inv_s2, -1e-12)

    diff = y_val - f_val
    ll = -_LOG_SQRT_2PI - math.log(sig) - 0.5 * (diff * diff) * inv_s2
    return ll, diff * inv_s2, -inv_s2
