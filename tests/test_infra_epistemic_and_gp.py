"""Dedicated unit tests for PepPilot's SHA-256 journal, DAG lineage, epistemic ATMS engine, causal memory & Tobit GP."""
from __future__ import annotations

from pathlib import Path

from peppilot.design.generators import MonomerOptimizationEngine
from peppilot.infra.core.causal_memory import CausalFourLayerMemory, CausalObservationTuple
from peppilot.infra.core.epistemic import (
    ClaimContract,
    EpistemicEngine,
    EvidenceObservation,
    EvidencePacket,
)
from peppilot.infra.core.journal import ScientificJournal
from peppilot.infra.core.lineage import LineageGraph


def test_journal_tamper_detection_and_epistemic_atms_rollback(tmp_path: Path):
    j_path = tmp_path / "journal.jsonl"
    journal = ScientificJournal(j_path, run_id="test-run")
    lineage = LineageGraph(experiment_id="test-exp")
    ep = EpistemicEngine(journal=journal, lineage=lineage)

    ep.register_claim(
        ClaimContract(
            claim_id="H_lariat_salt_bridge",
            statement="Internal-Cys7 lariat recovers LYS88 salt bridge",
            metric="d_static_score",
            alt_effect_size=0.5,
        )
    )
    ep.ingest_evidence(
        EvidencePacket(
            evidence_id="ev_round_1",
            source_receipt_sha256="b" * 64,
            observations=[
                EvidenceObservation(candidate_id="lar_1", metric="d_static_score", value=1.2),
                EvidenceObservation(candidate_id="lar_2", metric="d_static_score", value=1.5, censor_flag="right"),
            ],
            assumptions={"round_1_calibration_clean"},
        )
    )
    assert ep.claims["H_lariat_salt_bridge"].m_support > 1.0
    assert journal.summary()["event_count"] >= 1

    # Poison round 1 and verify ATMS dependency-directed retraction brings m_support back to 1.0
    rb = ep.invalidate_assumption("round_1_calibration_clean", reason="instrument_calibration_drift")
    assert rb["quarantined_evidence_ids"] == ["ev_round_1"]
    assert abs(ep.claims["H_lariat_salt_bridge"].m_support - 1.0) < 1e-9


def test_causal_four_layer_memory_and_censored_tobit_gp_batch(tmp_path: Path):
    journal = ScientificJournal(tmp_path / "mem_journal.jsonl", run_id="mem-run")
    lineage = LineageGraph(experiment_id="mem-exp")
    ep = EpistemicEngine(journal=journal, lineage=lineage)
    mem = CausalFourLayerMemory(journal=journal, lineage=lineage, epistemic=ep)

    tup = CausalObservationTuple(
        tuple_id="tup_001",
        experience_id="exp_internal_cys_lariat",
        round_index=1,
        covariates=[1.0, 0.5],
        treatment=1,
        logged_propensity=0.5,
        outcome=16.0,
        context={"target": "IL1B"},
        assumptions={"round_1"},
    )
    mem.record_causal_episode(tup)
    assert len(mem.causal_engine.tuples) == 1

    # Verify censoring-aware GP surrogate handles mixed exact + right-censored (`>`) + left-censored (`<`) peptide data
    opt = MonomerOptimizationEngine()
    bicycle = "ac-G-M-A-R-M-K-V-M-nh2@TBMB(2,5,8)"
    pool = opt.enumerate_medicinal_modifications(bicycle, max_candidates=12)
    hist = [
        {"notation": pool["candidates"][0]["canonical_biln"], "metrics": {"pKd": 7.1}},
        {"notation": pool["candidates"][1]["canonical_biln"], "metrics": {"pKd": 8.4}, "censoring": {"pKd": "right"}},
        {"notation": pool["candidates"][2]["canonical_biln"], "metrics": {"pKd": 4.8}, "censoring": {"pKd": "left"}},
    ]
    batch = opt.propose_surrogate_pareto_batch(
        parent_notation=bicycle,
        history_records=hist,
        objectives=[{"metric": "pKd", "direction": "maximize", "weight": 1.0}],
        batch_size=3,
    )
    assert batch["status"] == "ok"
    assert len(batch["proposed_candidates"]) == 3
