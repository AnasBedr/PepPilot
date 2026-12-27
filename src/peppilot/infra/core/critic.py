"""Autonomous Experimental Critic & Bounded Reflex Engine for Closed-Loop Wet-Lab RSI.

Implements BioMA-Infra North Star Law #4 (Strict Epistemic Boundaries) and Law #6
(Online Ablations & Confounder Control):
- Never silently coerces contaminated, edge-confounded, high-variance, or censored data.
- Diagnoses 5 real biofoundry failure modes directly from raw assay observations + plate layout:
  1. Blank control contamination (halts / rejects contaminated training data).
  2. High well-level QC failure rate.
  3. Plate perimeter vs interior edge-effect bias -> reflexively enables interior-only & randomized layout.
  4. High replicate variance (CV) -> reflexively increases technical replicates (bounded cap).
  5. Inter-round batch drift on anchor-repeat controls -> logs drift ratio and warns before merging.
  6. Instrument censoring / saturation -> recommends assay regime shift & bounded exploration boost.
- Computes live on-plate online ablation scoreboards (autonomous arm vs random control arm).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import re
import statistics
from typing import Any

from ..world_model.base import ObjectiveSpec, ObservationRecord

_WELL_COORD_RE = re.compile(r"^([A-Za-z]+)(\d+)$")


def parse_well_coords(well: str) -> tuple[int, int] | None:
    """Parse well label like 'B12' into 0-based (row, col) indices."""
    m = _WELL_COORD_RE.match(str(well).strip())
    if not m:
        return None
    letters, num_str = m.group(1).upper(), m.group(2)
    row = 0
    for ch in letters:
        row = row * 26 + (ord(ch) - ord("A") + 1)
    return row - 1, int(num_str) - 1


def is_edge_well(well: str, rows: int, columns: int) -> bool:
    coords = parse_well_coords(well)
    if coords is None:
        return False
    r, c = coords
    return r == 0 or r == rows - 1 or c == 0 or c == columns - 1


def _average_ranks(vals: list[float]) -> list[float]:
    """Compute tie-aware 1-based average ranks in pure Python."""
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def _pearson_r(xs: list[float], ys: list[float]) -> float | None:
    n = min(len(xs), len(ys))
    if n < 3:
        return None
    mx = sum(xs[:n]) / n
    my = sum(ys[:n]) / n
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    vx = sum((xs[i] - mx) ** 2 for i in range(n))
    vy = sum((ys[i] - my) ** 2 for i in range(n))
    if vx <= 1e-12 or vy <= 1e-12:
        return None
    return max(-1.0, min(1.0, num / math.sqrt(vx * vy)))


def _spearman_rho(xs: list[float], ys: list[float]) -> float | None:
    n = min(len(xs), len(ys))
    if n < 4:
        return None
    return _pearson_r(_average_ranks(xs[:n]), _average_ranks(ys[:n]))


@dataclass
class CriticFinding:
    code: str
    severity: str  # info | warning | critical
    message: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ReflexAction:
    action: str
    parameter: str
    old_value: Any
    new_value: Any
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RoundDiagnosis:
    iteration: int
    halt_recommended: bool
    reject_round_observations: bool
    findings: list[CriticFinding] = field(default_factory=list)
    reflex_actions: list[ReflexAction] = field(default_factory=list)
    updated_policy: dict[str, Any] = field(default_factory=dict)
    replicate_stats: dict[str, Any] = field(default_factory=dict)
    edge_effect_stats: dict[str, Any] = field(default_factory=dict)
    batch_drift_stats: dict[str, Any] = field(default_factory=dict)
    ablation_scoreboard: dict[str, Any] = field(default_factory=dict)
    trigger_atms_rollback: bool = False
    anomaly_stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "iteration": self.iteration,
            "halt_recommended": self.halt_recommended,
            "reject_round_observations": self.reject_round_observations,
            "trigger_atms_rollback": self.trigger_atms_rollback,
            "findings": [f.to_dict() for f in self.findings],
            "reflex_actions": [a.to_dict() for a in self.reflex_actions],
            "updated_policy": dict(self.updated_policy),
            "replicate_stats": dict(self.replicate_stats),
            "edge_effect_stats": dict(self.edge_effect_stats),
            "batch_drift_stats": dict(self.batch_drift_stats),
            "anomaly_stats": dict(self.anomaly_stats),
            "ablation_scoreboard": dict(self.ablation_scoreboard),
        }


def compute_ablation_scoreboard(
    observations: list[ObservationRecord],
    objectives: list[ObjectiveSpec],
) -> dict[str, Any]:
    """Summarize cumulative performance by experimental arm (autonomous vs ablation_random vs anchor_repeat)."""
    if not objectives:
        return {}
    primary = objectives[0]
    by_arm: dict[str, list[float]] = {}
    for obs in observations:
        if not obs.qc_passed or primary.metric not in obs.metrics:
            continue
        by_arm.setdefault(obs.arm or "autonomous", []).append(float(obs.metrics[primary.metric]))

    summary: dict[str, Any] = {"primary_metric": primary.metric, "direction": primary.direction, "arms": {}}
    for arm, vals in sorted(by_arm.items()):
        best = max(vals) if primary.direction == "maximize" else min(vals)
        summary["arms"][arm] = {
            "count": len(vals),
            "mean": round(sum(vals) / len(vals), 4),
            "best": round(best, 4),
        }
    if "autonomous" in summary["arms"] and "ablation_random" in summary["arms"]:
        auto_best = summary["arms"]["autonomous"]["best"]
        rand_best = summary["arms"]["ablation_random"]["best"]
        auto_mean = summary["arms"]["autonomous"]["mean"]
        rand_mean = summary["arms"]["ablation_random"]["mean"]
        sign = 1.0 if primary.direction == "maximize" else -1.0
        summary["autonomous_minus_random_best"] = round(sign * (auto_best - rand_best), 4)
        summary["autonomous_minus_random_mean"] = round(sign * (auto_mean - rand_mean), 4)
    return summary


class ExperimentalCritic:
    """Stateless, deterministic diagnostic critic & bounded reflex controller."""

    def __init__(
        self,
        *,
        edge_z_threshold: float = 2.0,
        edge_rel_shift_threshold: float = 0.15,
        max_replicate_cv: float = 0.25,
        max_batch_drift: float = 0.25,
        max_replicates: int = 3,
        reject_on_blank_failure: bool = True,
        enable_blind_anomaly_detection: bool = True,
        inversion_spearman_threshold: float = -0.55,
        inversion_t_threshold: float = -2.2,
        inversion_collapse_z: float = 2.5,
    ) -> None:
        self.edge_z_threshold = edge_z_threshold
        self.edge_rel_shift_threshold = edge_rel_shift_threshold
        self.max_replicate_cv = max_replicate_cv
        self.max_batch_drift = max_batch_drift
        self.max_replicates = max(1, int(max_replicates))
        self.reject_on_blank_failure = reject_on_blank_failure
        self.enable_blind_anomaly_detection = bool(enable_blind_anomaly_detection)
        self.inversion_spearman_threshold = float(inversion_spearman_threshold)
        self.inversion_t_threshold = float(inversion_t_threshold)
        self.inversion_collapse_z = float(inversion_collapse_z)

    def diagnose_round(
        self,
        *,
        iteration: int,
        observation: dict[str, Any],
        manifest: list[dict[str, Any]],
        plate_geometry: dict[str, Any],
        objectives: list[ObjectiveSpec],
        prior_history: list[ObservationRecord],
        round_records: list[ObservationRecord],
        current_policy: dict[str, Any] | None = None,
    ) -> RoundDiagnosis:
        policy = {
            "avoid_edge_wells": False,
            "randomize_layout": False,
            "replicates_per_candidate": 1,
            "exploration_boost": 1.0,
            **dict(current_policy or {}),
        }
        findings: list[CriticFinding] = []
        reflexes: list[ReflexAction] = []
        halt = False
        reject_round = False
        trigger_atms = False
        anomaly_stats: dict[str, Any] = {}

        qc = dict(observation.get("qc") or {})
        primary = objectives[0] if objectives else ObjectiveSpec(metric="value", direction="maximize")

        # 1. Blank control contamination check
        if qc.get("blank_controls_passed") is False:
            halt = True
            reject_round = self.reject_on_blank_failure
            findings.append(
                CriticFinding(
                    code="blank_contamination",
                    severity="critical",
                    message=(
                        "Blank controls failed QC; round observations rejected from surrogate training "
                        "to prevent contamination drift."
                    ),
                    evidence={"qc": qc, "reject_round_observations": reject_round},
                )
            )

        # 2. High well-level QC rejection rate
        total_cands = len(round_records)
        failed_cands = sum(1 for r in round_records if not r.qc_passed)
        if total_cands > 0 and failed_cands / total_cands >= 0.5:
            sev = "critical" if failed_cands / total_cands >= 0.8 else "warning"
            if sev == "critical":
                halt = True
            findings.append(
                CriticFinding(
                    code="high_qc_failure_rate",
                    severity=sev,
                    message=f"{failed_cands}/{total_cands} candidates failed well QC.",
                    evidence={"failed": failed_cands, "total": total_cands},
                )
            )

        # 3. Plate edge-effect detection (perimeter vs interior wells on primary objective)
        rows = int(plate_geometry.get("rows", 8))
        cols = int(plate_geometry.get("columns", 12))
        edge_vals: list[float] = []
        interior_vals: list[float] = []
        for meas in observation.get("measurements", []):
            if meas.get("is_control") or meas.get("qc_passed") is False:
                continue
            if str(meas.get("metric", primary.metric)) != primary.metric:
                continue
            well = str(meas.get("well", ""))
            if not well:
                continue
            if is_edge_well(well, rows, cols):
                edge_vals.append(float(meas["value"]))
            else:
                interior_vals.append(float(meas["value"]))

        edge_stats: dict[str, Any] = {"n_edge": len(edge_vals), "n_interior": len(interior_vals)}
        if len(edge_vals) >= 3 and len(interior_vals) >= 3:
            m_edge = sum(edge_vals) / len(edge_vals)
            m_int = sum(interior_vals) / len(interior_vals)
            v_edge = statistics.pvariance(edge_vals)
            v_int = statistics.pvariance(interior_vals)
            pooled_se = math.sqrt((v_edge / len(edge_vals)) + (v_int / len(interior_vals)) + 1e-12)
            z_score = (m_edge - m_int) / pooled_se
            rel_shift = abs(m_edge - m_int) / max(abs(m_int), 1e-6)
            edge_stats.update(
                {
                    "edge_mean": round(m_edge, 4),
                    "interior_mean": round(m_int, 4),
                    "z_score": round(z_score, 3),
                    "relative_shift": round(rel_shift, 4),
                }
            )
            if abs(z_score) >= self.edge_z_threshold and rel_shift >= self.edge_rel_shift_threshold:
                findings.append(
                    CriticFinding(
                        code="plate_edge_effect",
                        severity="warning",
                        message=(
                            f"Systematic perimeter vs interior bias detected on {primary.metric} "
                            f"(edge={m_edge:.2f} vs interior={m_int:.2f}, z={z_score:.2f})."
                        ),
                        evidence=dict(edge_stats),
                    )
                )
                if not policy["avoid_edge_wells"]:
                    reflexes.append(
                        ReflexAction(
                            action="enable_avoid_edge_wells",
                            parameter="avoid_edge_wells",
                            old_value=False,
                            new_value=True,
                            reason="Exclude evaporation-prone perimeter wells starting next round.",
                        )
                    )
                    policy["avoid_edge_wells"] = True
                if not policy["randomize_layout"]:
                    reflexes.append(
                        ReflexAction(
                            action="enable_randomize_layout",
                            parameter="randomize_layout",
                            old_value=False,
                            new_value=True,
                            reason="Randomize candidate well assignment to break spatial confounding.",
                        )
                    )
                    policy["randomize_layout"] = True

        # 4. Technical replicate variance check
        by_cid: dict[str, list[float]] = {}
        manifest_by_well = {str(m["well"]).upper(): m for m in manifest}
        manifest_by_cid = {str(m["candidate_id"]): m for m in manifest}
        for meas in observation.get("measurements", []):
            if meas.get("is_control") or meas.get("qc_passed") is False:
                continue
            if str(meas.get("metric", primary.metric)) != primary.metric:
                continue
            well_k = str(meas.get("well", "")).upper()
            sample_k = str(meas.get("sample", ""))
            meta = manifest_by_well.get(well_k) or manifest_by_cid.get(sample_k)
            if meta is None:
                continue
            by_cid.setdefault(str(meta["candidate_id"]), []).append(float(meas["value"]))

        cvs: dict[str, float] = {}
        for cid, vals in by_cid.items():
            if len(vals) >= 2:
                mean_v = sum(vals) / len(vals)
                sd_v = statistics.stdev(vals)
                cvs[cid] = round(sd_v / max(abs(mean_v), 1e-6), 4)

        rep_stats: dict[str, Any] = {"multi_replicate_candidates": len(cvs), "per_candidate_cv": cvs}
        if cvs:
            med_cv = round(statistics.median(cvs.values()), 4)
            noisy = [cid for cid, cv in cvs.items() if cv > self.max_replicate_cv]
            rep_stats["median_cv"] = med_cv
            rep_stats["noisy_candidates"] = noisy
            if med_cv > self.max_replicate_cv:
                findings.append(
                    CriticFinding(
                        code="high_replicate_variance",
                        severity="warning",
                        message=f"High technical replicate noise (median CV={med_cv:.2%} > {self.max_replicate_cv:.0%}).",
                        evidence=dict(rep_stats),
                    )
                )
                cur_reps = int(policy["replicates_per_candidate"])
                if cur_reps < self.max_replicates:
                    new_reps = cur_reps + 1
                    reflexes.append(
                        ReflexAction(
                            action="increase_replicates",
                            parameter="replicates_per_candidate",
                            old_value=cur_reps,
                            new_value=new_reps,
                            reason="Increase technical replicates per candidate to reduce assay variance.",
                        )
                    )
                    policy["replicates_per_candidate"] = new_reps

        # 5. Inter-round batch drift check via anchor_repeat wells
        prior_by_id = {o.candidate_id: o for o in prior_history if o.qc_passed}
        drift_records: list[dict[str, Any]] = []
        for rec in round_records:
            if rec.arm != "anchor_repeat" or not rec.qc_passed:
                continue
            src_id = rec.metadata.get("anchor_source_candidate_id")
            baseline = prior_by_id.get(str(src_id)) if src_id else None
            if baseline and primary.metric in baseline.metrics and primary.metric in rec.metrics:
                base_v = float(baseline.metrics[primary.metric])
                cur_v = float(rec.metrics[primary.metric])
                drift_ratio = (cur_v - base_v) / max(abs(base_v), 1e-6)
                drift_records.append(
                    {
                        "anchor_candidate_id": rec.candidate_id,
                        "source_candidate_id": src_id,
                        "baseline_value": round(base_v, 4),
                        "current_value": round(cur_v, 4),
                        "drift_ratio": round(drift_ratio, 4),
                    }
                )
        batch_stats: dict[str, Any] = {"anchors_checked": len(drift_records), "drifts": drift_records}
        if drift_records:
            max_abs = max(abs(d["drift_ratio"]) for d in drift_records)
            batch_stats["max_abs_drift"] = round(max_abs, 4)
            if max_abs >= self.max_batch_drift:
                findings.append(
                    CriticFinding(
                        code="inter_round_batch_drift",
                        severity="warning",
                        message=(
                            f"Anchor-repeat control drifted by {max_abs:.1%} between rounds; "
                            "inspect reagent lot/incubator calibration before comparing raw intensities."
                        ),
                        evidence=dict(batch_stats),
                    )
                )
                cur_reps = int(policy["replicates_per_candidate"])
                if cur_reps < self.max_replicates:
                    new_reps = cur_reps + 1
                    reflexes.append(
                        ReflexAction(
                            action="increase_replicates",
                            parameter="replicates_per_candidate",
                            old_value=cur_reps,
                            new_value=new_reps,
                            reason="Increase technical replicates to buffer inter-round batch drift.",
                        )
                    )
                    policy["replicates_per_candidate"] = new_reps

        # 6. Instrument censoring & saturation detection
        censored_hits: list[str] = []
        for rec in round_records:
            for m_name, c_dir in rec.censored.items():
                censored_hits.append(f"{rec.candidate_id}:{m_name}={rec.metrics.get(m_name)}({c_dir})")
        # Also detect saturation against objective censoring limits
        saturated_count = 0
        valid_primary = [r for r in round_records if r.qc_passed and primary.metric in r.metrics]
        if valid_primary:
            for r in valid_primary:
                v = float(r.metrics[primary.metric])
                if primary.upper_censor_limit is not None and v >= primary.upper_censor_limit * 0.98:
                    saturated_count += 1
                elif primary.lower_censor_limit is not None and v <= primary.lower_censor_limit * 1.02:
                    saturated_count += 1

        if censored_hits or (valid_primary and saturated_count / len(valid_primary) >= 0.5):
            findings.append(
                CriticFinding(
                    code="instrument_censoring_or_saturation",
                    severity="warning",
                    message=(
                        f"Detected {len(censored_hits)} censored readouts and {saturated_count} near-limit wells; "
                        "recommend assay regime shift (e.g., isothermal t1/2, denaturant DSF, or shifted dilution)."
                    ),
                    evidence={"censored_hits": censored_hits[:10], "saturated_count": saturated_count},
                )
            )
            cur_boost = float(policy["exploration_boost"])
            if cur_boost < 1.4:
                new_boost = round(min(1.4, cur_boost + 0.2), 2)
                reflexes.append(
                    ReflexAction(
                        action="boost_exploration",
                        parameter="exploration_boost",
                        old_value=cur_boost,
                        new_value=new_boost,
                        reason="Push acquisition exploration beyond flat saturated/censored boundary.",
                    )
                )
                policy["exploration_boost"] = new_boost

        # 6b. Blind plate polarity-inversion / corrupted readout detector -> autonomous ATMS rollback
        # Operates purely on anchor ordering + pre-measurement prediction residuals (zero hardcoded round index!).
        prior_primary_vals = [
            float(o.metrics[primary.metric])
            for o in prior_history
            if o.qc_passed and primary.metric in o.metrics
        ]
        if self.enable_blind_anomaly_detection and not reject_round and len(prior_primary_vals) >= 4:
            sign = 1.0 if primary.direction == "maximize" else -1.0
            prior_mean = statistics.fmean(prior_primary_vals)
            prior_sd = statistics.pstdev(prior_primary_vals) if len(prior_primary_vals) >= 2 else 0.0

            # Signal A: Multi-anchor polarity flip (immune to positive multiplicative batch drift!)
            anchor_base = [float(d["baseline_value"]) for d in drift_records]
            anchor_cur = [float(d["current_value"]) for d in drift_records]
            anchor_r = _pearson_r(anchor_base, anchor_cur) if len(anchor_base) >= 3 else None
            anchor_rho = _spearman_rho(anchor_base, anchor_cur) if len(anchor_base) >= 4 else None
            anchor_polarity_flip = False
            if anchor_r is not None and anchor_r <= -0.45:
                anchor_polarity_flip = True
            elif anchor_rho is not None and anchor_rho <= -0.60:
                anchor_polarity_flip = True
            elif len(anchor_base) == 2 and prior_sd > 1e-6:
                b_diff = anchor_base[0] - anchor_base[1]
                c_diff = anchor_cur[0] - anchor_cur[1]
                if abs(b_diff) >= 0.75 * prior_sd and (b_diff * c_diff) < 0.0 and abs(c_diff) >= 0.35 * prior_sd:
                    anchor_polarity_flip = True

            # Signal B: Pre-measurement WorldModel prediction vs observed rank inversion
            pred_xs: list[float] = []
            obs_ys: list[float] = []
            for rec in round_records:
                if not rec.qc_passed or rec.arm == "anchor_repeat" or primary.metric not in rec.metrics:
                    continue
                m_entry = manifest_by_cid.get(rec.candidate_id) or {}
                p_means = m_entry.get("predicted_means") or {}
                if primary.metric in p_means and p_means[primary.metric] is not None:
                    pv = float(p_means[primary.metric])
                    ov = float(rec.metrics[primary.metric])
                    if math.isfinite(pv) and math.isfinite(ov):
                        pred_xs.append(pv)
                        obs_ys.append(ov)

            pred_rho = _spearman_rho(pred_xs, obs_ys) if len(pred_xs) >= 6 else None
            pred_t: float | None = None
            if pred_rho is not None:
                pred_t = pred_rho * math.sqrt(float(len(pred_xs) - 2) / max(1.0 - pred_rho * pred_rho, 1e-6))
            pred_rank_inversion = bool(
                pred_rho is not None
                and pred_t is not None
                and pred_rho <= self.inversion_spearman_threshold
                and pred_t <= self.inversion_t_threshold
            )

            # Signal C: High-anchor catastrophic inversion + round collapse, OR prediction-vs-history collapse
            auto_obs_vals = [
                float(r.metrics[primary.metric])
                for r in round_records
                if r.qc_passed and r.arm == "autonomous" and primary.metric in r.metrics
            ]
            obs_batch_vals = obs_ys if obs_ys else auto_obs_vals
            pred_z: float | None = None
            obs_z: float | None = None
            z_drop: float | None = None
            pred_collapse = False
            high_anchor_collapse = False

            if prior_sd > 1e-6 and obs_batch_vals:
                obs_mean = statistics.fmean(obs_batch_vals)
                obs_z = sign * (obs_mean - prior_mean) / prior_sd
                z_drop = sign * (obs_mean - prior_mean) / (prior_sd / math.sqrt(float(len(obs_batch_vals))))
                if pred_xs:
                    pred_mean = statistics.fmean(pred_xs)
                    pred_z = sign * (pred_mean - prior_mean) / prior_sd
                    sign_flipped = (
                        (pred_mean * obs_mean) < 0.0
                        and abs(pred_mean) >= 0.25 * prior_sd
                        and abs(obs_mean) >= 0.25 * prior_sd
                    )
                    if (
                        len(pred_xs) >= 5
                        and len(prior_primary_vals) >= 6
                        and pred_z >= 0.30
                        and obs_z <= -0.45
                        and z_drop <= -self.inversion_collapse_z
                        and (pred_rho is None or pred_rho <= -0.10 or sign_flipped)
                    ):
                        pred_collapse = True

                # High-anchor inversion: previously verified top anchor drops >= 2.5 SD into negative z-regime
                # while the autonomous batch simultaneously collapses or anti-correlates with predictions
                if anchor_base and (obs_z <= -0.35 or (pred_rho is not None and pred_rho <= -0.25)):
                    for b_v, c_v in zip(anchor_base, anchor_cur):
                        zb = sign * (b_v - prior_mean) / prior_sd
                        zc = sign * (c_v - prior_mean) / prior_sd
                        if zb >= 1.2 and zc <= -0.5 and (zb - zc) >= 2.5:
                            high_anchor_collapse = True
                            break

            anomaly_stats = {
                "n_anchors": len(anchor_base),
                "anchor_pearson_r": round(anchor_r, 4) if anchor_r is not None else None,
                "anchor_spearman_rho": round(anchor_rho, 4) if anchor_rho is not None else None,
                "anchor_polarity_flip": anchor_polarity_flip,
                "high_anchor_collapse": high_anchor_collapse,
                "n_pred_pairs": len(pred_xs),
                "pred_spearman_rho": round(pred_rho, 4) if pred_rho is not None else None,
                "pred_spearman_t": round(pred_t, 3) if pred_t is not None else None,
                "pred_rank_inversion": pred_rank_inversion,
                "pred_z": round(pred_z, 3) if pred_z is not None else None,
                "obs_z": round(obs_z, 3) if obs_z is not None else None,
                "z_drop": round(z_drop, 3) if z_drop is not None else None,
                "pred_collapse": pred_collapse,
            }

            if anchor_polarity_flip or high_anchor_collapse or pred_rank_inversion or pred_collapse:
                reject_round = True
                trigger_atms = True
                triggers = [
                    name
                    for name, active in (
                        ("anchor_polarity_flip", anchor_polarity_flip),
                        ("high_anchor_collapse", high_anchor_collapse),
                        ("pred_rank_inversion", pred_rank_inversion),
                        ("pred_collapse", pred_collapse),
                    )
                    if active
                ]
                findings.append(
                    CriticFinding(
                        code="plate_polarity_inversion",
                        severity="critical",
                        message=(
                            f"Blind anomaly detector flagged severe polarity inversion/corrupted readout on round "
                            f"{iteration} via {', '.join(triggers)}; quarantining round via ATMS rollback."
                        ),
                        evidence={"triggers": triggers, **anomaly_stats},
                    )
                )
                reflexes.append(
                    ReflexAction(
                        action="atms_quarantine_round",
                        parameter="round_assumption",
                        old_value="trusted",
                        new_value=f"invalidated:round_{iteration:02d}_blank_ok",
                        reason=(
                            f"Autonomous ATMS rollback triggered blindly by {', '.join(triggers)} "
                            "so corrupted round cannot poison surrogate or causal memory."
                        ),
                    )
                )

        # 7. Online ablation scoreboard across all cumulative QC-valid records
        effective_round = (
            [ObservationRecord(**{**r.to_dict(), "qc_passed": False}) for r in round_records]
            if reject_round
            else round_records
        )
        scoreboard = compute_ablation_scoreboard(prior_history + effective_round, objectives)

        return RoundDiagnosis(
            iteration=iteration,
            halt_recommended=halt,
            reject_round_observations=reject_round,
            findings=findings,
            reflex_actions=reflexes,
            updated_policy=policy,
            replicate_stats=rep_stats,
            edge_effect_stats=edge_stats,
            batch_drift_stats=batch_stats,
            ablation_scoreboard=scoreboard,
            trigger_atms_rollback=trigger_atms,
            anomaly_stats=anomaly_stats,
        )
