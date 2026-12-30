"""Opt-in ring enumeration, GP features and refusal to rank without support."""

import json
import math

import pytest

from peppilot.chemistry.notation import parse_notation
from peppilot.design.cyclic_nme import FEATURE_MODES, structure
from peppilot.design.generators import MonomerOptimizationEngine
from peppilot.infra.world_model.gaussian_process import _ScalarGP
from peppilot.mcp.server import PepPilotMCPServer

pytest.importorskip("rdkit")
PARENT = "cyclo(dA-dL-dL-P-L-F)"
ROT = "cyclo(P-L-F-dA-dL-dL)"
PAIR, MORGAN = FEATURE_MODES
ENGINE = MonomerOptimizationEngine()


def obs(s, value, **kw):
    return {"notation": s, "metrics": {"PAMPA": value}, **kw}


HISTORY = [obs(PARENT, -5.43), obs("cyclo(P-L-F-dA-medL-dL)", -6.06)]


def scan(s=PARENT, **kw):
    return ENGINE.enumerate_medicinal_modifications(s, scan_mode="cyclic_nme", **kw)


def rank(mode=PAIR, s=PARENT, hist=HISTORY, **kw):
    args = {
        "parent_notation": s,
        "history_records": hist,
        "objectives": [{"metric": "PAMPA"}],
        "feature_mode": mode,
        "batch_size": 24,
    }
    return ENGINE.propose_surrogate_pareto_batch(**{**args, **kw})


def graph(c):
    return parse_notation(c["canonical_biln"], verify_rdkit=True).isomeric_smiles


def test_legacy_defaults_and_explicit_modes():
    args = {"parent_notation": PARENT, "max_candidates": 6}
    fn = ENGINE.enumerate_medicinal_modifications
    assert fn(**args) == fn(**args, scan_mode="legacy")
    assert fn(**args)["locked_positions"] == [1, 6]
    assert rank("legacy") == ENGINE.propose_surrogate_pareto_batch(
        parent_notation=PARENT,
        history_records=HISTORY,
        objectives=[{"metric": "PAMPA"}],
        batch_size=24,
    )
    with pytest.raises(ValueError):
        rank("typo")
    with pytest.raises(ValueError):
        fn(PARENT, scan_mode="typo")
    with pytest.raises(ValueError):
        scan(enable_n_methyl_scan=False)


def test_inputs_and_protection():
    p = parse_notation(PARENT)
    for s in (PARENT, p.canonical_biln, p.canonical_helm):
        a = scan(s)
        assert a["locked_positions"] == []
        assert sorted(c["site_index"] for c in a["candidates"]) == [1, 2, 3, 5, 6]
        assert all(c["strategy"] == "n_methyl_scan" for c in a["candidates"])
        locked = scan(s, fixed_positions=[1, 3, 6])
        assert sorted(c["site_index"] for c in locked["candidates"]) == [2, 5]
        assert all(
            parse_notation(c["canonical_biln"]).topology_class == "head_to_tail_cyclic"
            for c in a["candidates"]
        )
    assert scan("cyclo(meA-dP-medL-P-meL-meF)")["candidate_count"] == 0
    assert rank(fixed_positions=[1, 2, 3, 4, 5, 6])["status"] == "empty_pool"
    for lock in ([0], [7], [1.0], [True]):
        with pytest.raises(ValueError):
            scan(fixed_positions=lock)


@pytest.mark.parametrize(
    "bad",
    [
        "A-L-P-F",
        "cyclo(A-Aib-P-F)",
        "cyclo(C(1,3)-A-G-C(1,3)-L)",
        "cyclo(K(1,3)-A-D(1,3)-F)",
        "C(1,3)-A-G-C(1,3)-L",
    ],
)
def test_unsupported_rings_fail_closed(bad):
    with pytest.raises(ValueError, match="simple head-to-tail"):
        scan(bad)
    with pytest.raises(ValueError, match="simple head-to-tail"):
        rank(hist=HISTORY + [obs(bad, 0.0)])


def test_symmetry_and_achiral_glycine():
    ring = "cyclo(A-G-A-dG)"
    children = scan(ring)["candidates"]
    assert sorted(c["equivalent_sites"] for c in children) == [[1, 3], [2, 4]]
    assert len({graph(c) for c in children}) == 2
    assert sorted(
        c["equivalent_sites"] for c in scan(ring, fixed_positions=[1, 4])["candidates"]
    ) == [[2], [3]]


def test_circular_heuristic_is_also_invariant():
    def indicators(s):
        r = scan(s)
        return r["parent"]["proteolytic_stability_index"], [
            (
                graph(c),
                c["proteolytic_stability_index"],
                c["macrocycle_permeability_index"],
            )
            for c in r["candidates"]
        ]

    assert indicators("cyclo(F-L-G-A-L-F)") == indicators("cyclo(L-G-A-L-F-F)")


@pytest.mark.parametrize("mode", FEATURE_MODES)
def test_features_and_rank_by_graph(mode):
    def fp(s):
        return structure(s, 7.4, mode).features

    assert fp(PARENT) == fp(ROT)
    assert math.isclose(sum(x * x for k, x in fp(PARENT)), 1.0)
    assert fp(PARENT) != fp("cyclo(A-dL-dL-P-L-F)")
    assert fp(PARENT) != fp("cyclo(F-L-P-dL-dL-dA)")
    assert fp("cyclo(dA-medL-dL-P-L-F)") != fp("cyclo(dA-dL-medL-P-L-F)")

    def summary(notation):
        r = rank(mode, notation)
        assert r["status"] == "ok" and r["observed_excluded"] == 1
        assert r["objective_support"]["PAMPA"]["nearest_nonparent_stereo_distance"] == 0
        json.dumps(r, allow_nan=False)
        return [
            (graph(c), c["acquisition_score"], c["surrogate_posterior"])
            for c in r["proposed_candidates"]
        ]

    assert summary(PARENT) == summary(ROT)
    assert {c["site_index"] for c in rank(mode)["proposed_candidates"]} == {1, 3, 5, 6}
    assert rank(mode, hist=HISTORY + [obs("BAD", 1, qc_status="invalid")]) == rank(mode)


@pytest.mark.parametrize("mode", FEATURE_MODES)
@pytest.mark.parametrize(
    "rows,why",
    [
        ([], "no_observations"),
        ([obs(PARENT, 0, qc_passed=False)], "no_observations"),
        (HISTORY[:1], "parent_only"),
        ([obs(PARENT, -5), obs(ROT, -6)], "parent_only"),
        ([obs("cyclo(A-L-G-P-A-F)", 1)], "single_structure"),
        ([obs(PARENT, 0.1), obs("cyclo(dA-dL-L-P-L-F)", 0.1)] * 3, "constant_values"),
        (
            [
                obs(PARENT, 0, censoring={"PAMPA": "left"}),
                obs("cyclo(dA-dL-L-P-L-F)", 1, censoring={"PAMPA": "right"}),
            ],
            "only_censored",
        ),
    ],
)
def test_no_false_winner(mode, rows, why):
    r = rank(mode, hist=rows, batch_size=1)
    assert r["status"] == (
        "no_observations" if why == "no_observations" else "insufficient_history"
    )
    assert r["objective_support"]["PAMPA"]["reason"] == why
    assert not r["proposed_candidates"] and r["batch_size"] == 0
    assert len(r["unranked_candidates"]) == 5


def test_unsupported_objective_and_history():
    r = rank(objectives=[{"metric": "PAMPA"}, {"metric": "other"}])
    assert r["status"] == "insufficient_history" and not r["proposed_candidates"]
    assert r["objective_support"]["other"]["reason"] == "no_observations"
    for kw in (
        {"batch_size": 0},
        {"objectives": []},
        {"objectives": [{"metric": "PAMPA", "weight": 0}]},
        {"objectives": [{"metric": "PAMPA", "direction": "unknown"}]},
        {"hist": [obs(PARENT, float("nan"))]},
        {"hist": [obs(PARENT, 1, censoring={"PAMPA": "unknown"})]},
    ):
        with pytest.raises(ValueError):
            rank(**kw)
    h = [
        obs(PARENT, -5.43),
        obs("cyclo(L-L-L-L-A-F)", -5.8, censoring={"PAMPA": "right"}),
    ]
    r = rank(hist=h, objectives=[{"metric": "PAMPA", "direction": "minimize"}])
    assert any("Transfer" in w for w in r["warnings"])


def test_graph_identity_is_separate_from_pair_collisions():
    ring = "cyclo(A-L-A-L-A-F)"
    rows = [obs(ring, 1), obs("cyclo(meA-L-A-L-A-F)", 3)]
    r = rank(s=ring, hist=rows, fixed_positions=[1, 3, 5, 6], batch_size=1)
    assert r["status"] == "all_tied" and r["proposed_candidates"] == []
    assert len({graph(c) for c in r["unranked_candidates"]}) == 2
    assert r["top_tie_count"] == 2 and r["feature_collisions"] == r["score_ties"]
    r = rank(hist=[obs("cyclo(A-meL-A-L-A-F)", 1), obs("cyclo(A-L-A-meL-A-F)", 3)])
    assert r["objective_support"]["PAMPA"]["reason"] == "identical_history_features"


def test_mcp_schema_and_boundaries(tmp_path):
    server = PepPilotMCPServer(workspace_dir=tmp_path)
    enum = "peppilot_enumerate_modifications"
    recommend = "peppilot_propose_pareto_batch"
    schema = {
        t["name"]: t["inputSchema"]["properties"] for t in server.tool_definitions()
    }
    assert (
        schema[enum]["scan_mode"]["default"]
        == schema[recommend]["feature_mode"]["default"]
        == "legacy"
    )
    assert set(schema[recommend]["feature_mode"]["enum"]) == {"legacy", *FEATURE_MODES, "residue_pairs", "morgan3"}
    assert server.call_tool(
        enum,
        {"parent_notation": PARENT, "scan_mode": "cyclic_nme", "fixed_positions": [6]},
    ) == scan(fixed_positions=[6])
    for mode in FEATURE_MODES:
        args = {
            "parent_notation": PARENT,
            "objectives": [{"metric": "PAMPA"}],
            "feature_mode": mode,
        }
        assert server.call_tool(recommend, args)["status"] == "no_observations"
        assert server.call_tool(recommend, dict(args, history_records=HISTORY)) == rank(
            mode, batch_size=8
        )


def test_acceleration_agrees_with_scalar_gp():
    # Repeated vectors and heterogeneous noise, including a censored datum.
    xs = [[0.2, 0.4], [0.2, 0.4], [-0.4, 0.1], [0, 0], [0.5, 0.7]]
    plain, fast = _ScalarGP(), _ScalarGP()
    for model in (plain, fast):
        model.fit(
            xs,
            [1.0, 1.0, 4.0, 2.0, 0.0],
            [0.0, 0.0, 0.2, 0.0, 0.0],
            use_numpy=model is fast,
        )
    for x in xs + [[0.8, -0.2], [0.2, 0.3]]:
        assert plain.predict(x) == pytest.approx(fast.predict(x), abs=1e-11, rel=0)


def test_world_model_flags_and_sequence():
    records = [
        {
            "sequence": r["notation"],
            "metrics": r["metrics"],
            "censored": {"PAMPA": "left"},
        }
        for r in HISTORY
    ]
    assert rank(hist=records)["objective_support"]["PAMPA"]["reason"] == "only_censored"
    records[0]["censoring"] = {"PAMPA": "right"}
    with pytest.raises(ValueError, match="Conflicting"):
        rank(hist=records)


def test_mcp_limits_and_incomplete_tie(tmp_path):
    server = PepPilotMCPServer(workspace_dir=tmp_path)
    for value in (True, 1.5):
        with pytest.raises(ValueError):
            server.call_tool(
                "peppilot_enumerate_modifications",
                {
                    "parent_notation": PARENT,
                    "scan_mode": "cyclic_nme",
                    "max_candidates": value,
                },
            )
        with pytest.raises(ValueError):
            server.call_tool(
                "peppilot_propose_pareto_batch",
                {
                    "parent_notation": PARENT,
                    "feature_mode": PAIR,
                    "batch_size": value,
                    "objectives": [{"metric": "PAMPA"}],
                },
            )
    r = rank(batch_size=1)
    assert r["batch_splits_tie"] and r["top_tie_count"] == 2
    assert sorted(r["top_tie_sites"]) == [[5], [6]]


def test_rotation_guard_and_numeric_bounds():
    for bad in (True, False):
        with pytest.raises(ValueError):
            rank(hist=[obs(PARENT, bad)])
    with pytest.raises(ValueError):
        rank(hist=[obs(PARENT, None, censoring={"PAMPA": "left"})])
    with pytest.raises(ValueError):
        scan(pH=math.nan)
    with pytest.raises(ValueError):
        scan(fixed_positions=["1"])


@pytest.mark.parametrize("mode", FEATURE_MODES)
@pytest.mark.parametrize("censored", [False, True])
def test_variance_alone_cannot_nominate_a_site(mode, censored):
    # Repeated parent measurements and a second graph at their center.
    if censored:
        history = [
            obs(PARENT, 1),
            obs(HISTORY[1]["notation"], 0.825, censoring={"PAMPA": "right"}),
        ]
    else:
        history = [obs(PARENT, -6), obs(PARENT, -5), obs(HISTORY[1]["notation"], -5.5)]
    reply = rank(mode, hist=history)
    assert reply["flat_mean_objectives"] == ["PAMPA"]
    assert reply["status"] in {"flat_posterior_mean", "all_tied"}
    assert not reply["proposed_candidates"] and reply["unranked_candidates"]


@pytest.mark.parametrize(
    "bad",
    [
        "PEPTIDE1{A.L.F}|RNA1{R(A)P}$PEPTIDE1,PEPTIDE1,1:R1-3:R2$$$",
        "PEPTIDE1{A.L.F}$PEPTIDE2,PEPTIDE2,1:R1-3:R2$$$",
        "PEPTIDE1{A.L.F}$PEPTIDE1,PEPTIDE1,1:R1-3:R2|PEPTIDE1,PEPTIDE1,1:R3-2:R3$$$",
    ],
)
def test_no_silent_helm_block_or_connection_loss(bad):
    with pytest.raises(ValueError):
        scan(bad)
    with pytest.raises(ValueError):
        rank(hist=[*HISTORY, obs(bad, -5)])


def test_conflicting_observations_are_rejected():
    with pytest.raises(ValueError, match="Conflicting measurements"):
        rank(hist=[obs(PARENT, -5, objectives={"PAMPA": -6})])
    with pytest.raises(ValueError, match="Conflicting notation"):
        rank(hist=[obs(PARENT, -5, sequence=HISTORY[1]["notation"])])
    compatible = obs(PARENT, -5.43, sequence=ROT, objectives={"PAMPA": "-5.43"})
    assert rank(hist=[compatible, HISTORY[1]])["status"] == "ok"


@pytest.mark.parametrize(
    "history, expected", [(HISTORY[:1], "insufficient_history"), (HISTORY, "ok")]
)
def test_agent_receipt_separates_execution_and_ranking(tmp_path, history, expected):
    from peppilot.agent.runtime import PepPilotAgent

    class ScriptedClient:
        def complete(self, messages, tools, tool_choice):
            if messages[-1]["role"] == "tool":
                assert json.loads(messages[-1]["content"])["status"] == expected
                return {"content": "Use the first site.", "tool_calls": []}
            args = {
                "parent_notation": PARENT,
                "feature_mode": PAIR,
                "batch_size": 1,
                "history_records": history,
                "objectives": [{"metric": "PAMPA"}],
            }
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-test",
                        "name": "peppilot_propose_pareto_batch",
                        "arguments": args,
                        "arguments_raw": json.dumps(args),
                    }
                ],
            }

    agent = PepPilotAgent(llm_client=ScriptedClient(), work_dir=tmp_path, max_steps=2)
    result = agent.run("Check evidence for a single edit.")
    assert result["status"] == "completed" and result["lineage_dag_valid"]
    (trace,) = result["tool_trace"]
    assert trace["ok"] and trace["feature_mode"] == PAIR
    assert trace["ranking_status"] == expected
    if expected == "ok":
        assert trace["top_tie_count"] == 2 and trace["ranking_warnings"]
        assert "ranking_abstention" not in result
    else:
        assert result["ranking_abstention"] == expected
        assert "No site is recommended" in result["answer"]
        assert "Use the first site" not in result["answer"]


@pytest.mark.parametrize("aa", ["A", "L"])
def test_cycpept_alias_counts_and_graph(tmp_path, monkeypatch, aa):
    import csv

    from peppilot.datasets.hub import query_cycpeptmpdb

    helm = "PEPTIDE1{[dA].[Me_d" + aa + "].[dL].P.L.F}$PEPTIDE1,PEPTIDE1,1:R1-6:R2$$$"
    db = tmp_path / "peptides.csv"
    with db.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "HELM", "PAMPA", "Monomer_Length"])
        writer.writerow([1, helm, -6.06, 6])
    monkeypatch.setenv("PEPPILOT_CYCPEPTMPDB_CSV", str(db))
    (hit,) = query_cycpeptmpdb(
        min_log_pe=None, require_n_methyl=True, require_d_aa=True
    )["records"]
    assert hit["helm"] == helm
    assert hit["n_methyl_count"] == 1 and hit["d_aa_count"] == 3
    assert structure(helm, 7.4, PAIR) == structure(
        "cyclo(dA-med" + aa + "-dL-P-L-F)", 7.4, PAIR
    )
    with pytest.raises(ValueError):
        scan(helm.replace("Me_d" + aa, "Me_dX"))


@pytest.mark.parametrize(
    "residues",
    [
        "A-C-D-E-F-G-H-I-K-L-M-N-P-Q-R-S-T-V-W-Y",
        "dA-dC-dD-dE-dF-G-dH-dI-dK-dL-dM-dN-dP-dQ-dR-dS-dT-dV-dW-dY",
    ],
)
def test_supported_alphabet_survives_each_edit(residues):
    pool = scan("cyclo(" + residues + ")", max_candidates=25)["candidates"]
    assert {c["site_index"] for c in pool} == set(range(1, 21)) - {13}
    assert len({graph(c) for c in pool}) == 19
    with pytest.raises(ValueError):
        scan("cyclo(A-met-L-F)")


def test_abstention_guard_is_limited_to_a_single_unsupported_ranking():
    from peppilot.agent.runtime import _site_abstention

    attempt = {
        "tool": "peppilot_propose_pareto_batch",
        "ok": False,
        "arguments": {"parent_notation": PARENT, "feature_mode": MORGAN},
    }
    refused = dict(attempt, ok=True, ranking_status="no_observations")
    assert _site_abstention([attempt, refused]) == "no_observations"
    assert _site_abstention([dict(refused, ranking_status="ok"), refused]) is None
    assert _site_abstention([dict(attempt, tool="other"), refused]) is None
    assert (
        _site_abstention(
            [dict(attempt, arguments={"parent_notation": PARENT}), refused]
        )
        is None
    )
    assert (
        _site_abstention(
            [
                dict(attempt, arguments={"parent_notation": ROT, "feature_mode": PAIR}),
                refused,
            ]
        )
        is None
    )
    assert _site_abstention([attempt]) is None
