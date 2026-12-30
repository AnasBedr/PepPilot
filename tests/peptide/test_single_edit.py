"""Graph and ranking invariants for the opt-in single-edit path."""

from __future__ import annotations

import pytest

from peppilot.chemistry.notation import NNAA_MONOMERS
from peppilot.design.generators import MonomerOptimizationEngine
from peppilot.design.single_edit import (
    EDIT_MODES,
    compile_chain,
    edit_distance,
    edit_structure,
    sequence,
)

pytest.importorskip("rdkit")
engine = MonomerOptimizationEngine()
P = "cyclo(F-L-G-A-L-F)"


def scan(text=P, **kw):
    return engine.enumerate_medicinal_modifications(text, scan_mode="single_edit", **kw)


def rank(history, mode="residue_pairs", text=P, **kw):
    kw.setdefault("objectives", [{"metric": "test_score"}])
    kw.setdefault("edit_types", ["d_inversion"])
    return engine.propose_surrogate_pareto_batch(
        parent_notation=text, history_records=history, feature_mode=mode, **kw
    )


def form(s):
    return compile_chain(s, 7.4)


def graphs(pool):
    return [form(c["canonical_biln"]).isomeric_smiles for c in pool]


def obs(s, v):
    return {"notation": s, "metrics": {"test_score": v}}


def test_ring_equivalent_sites_use_the_actual_representative():
    parent = "cyclo(G-A-dG-A)"
    before = form(parent)
    r = scan(parent, canonical_subset="AGVL")
    assert any(c["equivalent_sites"] == [1, 3] for c in r["candidates"])
    for c in r["candidates"]:
        y = form(c["canonical_biln"])
        assert [
            j + 1
            for j, (a, b) in enumerate(zip(before.monomers, y.monomers))
            if a.raw != b.raw
        ] == [c["site_index"]]
        assert c["site_index"] == min(c["equivalent_sites"])
    one = scan(parent, edit_types=["canonical"], canonical_subset="V", max_candidates=1)
    assert one["total_unique_candidates"] == 2 and one["truncated"]
    assert len(one["candidates"][0]["equivalent_sites"]) == 2


def test_alias_equivalence_before_and_after_truncation():
    a = "cyclo(Nphe-Nleu-Sar-A-V-F)"
    b = a.replace("Sar", "meG")
    for mode in EDIT_MODES:
        assert edit_structure(a, 7.4, mode) == edit_structure(b, 7.4, mode)
    for limit in (5, 30):
        x, y = [scan(s, canonical_subset="AGVL", max_candidates=limit) for s in (a, b)]
        assert x["total_unique_candidates"] == y["total_unique_candidates"] == 21
        assert graphs(x["candidates"]) == graphs(y["candidates"])


def test_rotate_truncate_remap_locks_and_keep_feature_vectors():
    tokens = ["F", "L", "G", "A", "L", "F"]
    expected = None
    for j in range(len(tokens)):
        ring = "cyclo(" + "-".join(tokens[j:] + tokens[:j]) + ")"
        fixed = [(i - j - 1) % len(tokens) + 1 for i in (2, 4)]
        pool = scan(
            ring,
            fixed_positions=fixed,
            max_candidates=8,
            canonical_subset="AFL",
            nnaa_subset=["Nle", "Aib"],
        )
        assert pool["truncated"] and len(pool["candidates"]) == 8
        assert {c["edit_type"] for c in pool["candidates"]} == {
            "n_methyl",
            "d_inversion",
            "canonical",
            "nnaa",
        }
        for mode in EDIT_MODES:
            assert (
                edit_structure(ring, 7.4, mode).features
                == edit_structure(P, 7.4, mode).features
            )
        assert edit_distance(sequence(form(ring)), sequence(form(P))) == 0
        actual = {}
        for c in pool["candidates"]:
            assert not set(c["equivalent_sites"]).intersection(fixed)
            actual[form(c["canonical_biln"]).isomeric_smiles] = (
                c["edit_type"],
                (j + c["site_index"] - 1) % 6 + 1,
            )
        if expected is None:
            expected = actual
        assert actual == expected


def test_canonical_round_robin_and_stereochemistry():
    assert (
        len(
            {
                c["site_index"]
                for c in scan(edit_types=["canonical"], max_candidates=6)["candidates"]
            }
        )
        == 6
    )
    c = scan("cyclo(medL-meA-G-dP)", edit_types=["canonical"], canonical_subset="VGP")[
        "candidates"
    ]
    assert {x["edit"] for x in c} == {
        "medL1->medV",
        "medL1->meG",
        "meA2->meV",
        "meA2->meG",
        "G3->V",
        "G3->P",
        "dP4->dV",
        "dP4->G",
    }
    c = scan("cyclo(meL-G-A-dF-P-Hyp)", edit_types=["d_inversion"])["candidates"]
    assert {x["edit"] for x in c} == {"meL1->medL", "A3->dA", "P5->dP"}


@pytest.mark.parametrize("prefix", ["", "ac-", "clac-"])
def test_terminal_chemistry_and_methylable_amides(prefix):
    s = prefix + "A-P-Hyp-Nphe-Sar-meL-dV-nh2"
    c = scan(s, edit_types=["n_methyl"])["candidates"]
    assert {v["site_index"] for v in c} == ({1, 7} if prefix else {7})
    for v in c:
        y = form(v["canonical_biln"])
        assert sequence(y)[0] == sequence(form(s))[0]
        assert form(v["canonical_helm"]).isomeric_smiles == y.isomeric_smiles


@pytest.mark.parametrize("mode", EDIT_MODES)
def test_linear_order_and_caps_are_not_rotated(mode):
    items = ["A-G-L-V", "G-L-V-A", "ac-A-G-L-V", "A-G-L-V-nh2", "cyclo(A-G-L-V)"]
    enc = [edit_structure(s, 7.4, mode) for s in items]
    assert len({x.features for x in enc}) == len(items)
    assert edit_distance(enc[0].sequence, enc[1].sequence) == 4
    assert all(edit_distance(enc[0].sequence, b.sequence) is None for b in enc[2:])


@pytest.mark.parametrize("parent", ["cyclo(G-A-V-F)", "ac-G-A-V-F-nh2"])
def test_registered_targets_roundtrip_and_dedup(parent):
    r = scan(
        parent,
        edit_types=["nnaa"],
        nnaa_subset=list(NNAA_MONOMERS),
        fixed_positions=[1, 3, 4],
    )
    assert (
        r["candidate_count"] == len(NNAA_MONOMERS) == len(set(graphs(r["candidates"])))
    )
    for c in r["candidates"]:
        y = form(c["canonical_biln"])
        assert y.monomers[1].nnaa_code in NNAA_MONOMERS
        assert form(c["canonical_helm"]).isomeric_smiles == y.isomeric_smiles
    pool = scan(
        "cyclo(Nphe-dL-meA-G)", edit_types=["nnaa"], nnaa_subset=["Nphe", "b3hPhe"]
    )
    assert {c["edit"] for c in pool["candidates"]} == {
        "Nphe1->b3hPhe",
        "G4->Nphe",
        "G4->b3hPhe",
    }


@pytest.mark.parametrize(
    "bad",
    [
        "cyclo(-A-G-L)",
        "A- -G",
        "cyclo(A-L-)",
        "A-C-G-C@SS(2,4)",
        "C(1,3)-A-C(1,3)",
        "cyclo(ac-A-F-V)",
        "PEPTIDE1{A..L}$$$$V2.0",
        "PEPTIDE1{A.L.G}$PEPTIDE1,PEPTIDE1,1:R2-3:R1$$$V2.0",
        "PEPTIDE1{A.L}|PEPTIDE2{L.G}$$$$V2.0",
        "PEPTIDE1{A.L}$$$$unparsed",
        "PEPTIDE1{A.L}$$$ignored$V2.0",
    ],
)
def test_reject_extra_chemistry_and_malformed_records(bad):
    with pytest.raises(ValueError):
        scan(bad)


@pytest.mark.parametrize(
    "kw",
    [
        {"fixed_positions": [False]},
        {"fixed_positions": [7]},
        {"max_candidates": 0},
        {"edit_types": []},
        {"edit_types": ["nnaa", "nnaa"]},
        {"edit_types": ["bad"]},
        {"canonical_subset": "AA"},
        {"edit_types": ["d_inversion"], "canonical_subset": "F"},
        {"nnaa_subset": ["Xx"]},
        {"pH": float("inf")},
    ],
)
def test_reject_bad_controls(kw):
    with pytest.raises(ValueError):
        scan(**kw)


def test_same_pool_for_all_encoders_and_no_history():
    opts = {
        "edit_types": ["canonical", "nnaa"],
        "canonical_subset": "VL",
        "nnaa_subset": ["Aib"],
        "max_candidates": 8,
    }
    expected = graphs(scan(**opts)["candidates"])
    for mode in ("legacy", *EDIT_MODES):
        r = rank([], mode, **opts)
        assert r["truncated"] and r["status"] == "no_observations"
        assert (
            not r["proposed_candidates"]
            and graphs(r["unranked_candidates"]) == expected
        )
        assert (
            rank([], mode, fixed_positions=list(range(1, 7)))["status"] == "empty_pool"
        )


@pytest.mark.parametrize("mode", EDIT_MODES)
def test_different_graphs_can_still_collide(mode):
    p = "cyclo(dP-dL-L-L-dL-Y)"
    r = rank(
        [obs(p, 1), obs("cyclo(dP-dL-L-L-dL-F)", 0)], mode, text=p, fixed_positions=[6]
    )
    assert r["feature_collisions"] and r["status"] == "all_tied"
    assert not r["proposed_candidates"] and r["top_tie_count"] == 2
    assert len(set(graphs(r["unranked_candidates"]))) == 2


@pytest.mark.parametrize("mode", EDIT_MODES)
def test_history_censoring_and_transfer(mode):
    hist = [obs(P, 0), obs("cyclo(A-A-A-A-A-A)", 1)]
    a = rank(hist, mode)
    assert a["objective_support"]["test_score"]["limited_transfer_support"]
    assert any("uncertain" in w for w in a["warnings"])
    with pytest.raises(ValueError, match="separate histories"):
        rank([obs("F-L-G-A-L-F", 1)], mode)
    for row in hist:
        row["censoring"] = {"test_score": "right"}
    assert rank(hist, mode)["status"] == "insufficient_history"
    del hist[0]["censoring"]
    hist[0]["metrics"]["cost"] = 2
    assert (
        rank(
            hist,
            mode,
            objectives=[
                {"metric": "test_score"},
                {"metric": "cost", "direction": "minimize"},
            ],
        )["status"]
        == "insufficient_history"
    )
    hist[1]["metrics"]["cost"] = 1
    hist.append(
        {"notation": "cyclo(F-L-G-A-L-A)", "metrics": {"cost": 3, "test_score": 0.4}}
    )
    assert (
        rank(
            hist,
            mode,
            objectives=[
                {"metric": "test_score"},
                {"metric": "cost", "direction": "minimize"},
            ],
        )["status"]
        == "ok"
    )


@pytest.mark.parametrize("template", ["cyclo(F-{}-A-L-P-G)", "ac-F-{}-A-L-P-G-nh2"])
def test_sar_spelling_preserves_six_coordinate_control(template):
    from peppilot.design.generators import edit_encoder

    a, b = (template.format(token) for token in ("Sar", "meG"))
    assert edit_encoder(a, 7.4, "legacy") == edit_encoder(b, 7.4, "legacy")
    pools = [scan(s, edit_types=["d_inversion"]) for s in (a, b)]
    assert graphs(pools[0]["candidates"]) == graphs(pools[1]["candidates"])
    for pool in pools:
        assert pool["parent"]["proteolytic_stability_index"] == 1.0
        assert all(c["proteolytic_stability_index"] == 1.0 for c in pool["candidates"])
    for s in (a, b):
        r = rank([obs(s, 0), obs(s.replace("A-L", "V-L"), 1)], mode="legacy", text=s)
        assert r["status"] == "all_tied"


@pytest.mark.parametrize(
    "s",
    [
        "A(1,2)-G-F(1,1)",
        "cyclo(A--G-F)",
        "cyclo(A(1,1)-G-F(1,2))",
        "PEPTIDE1{[dA]G.F}$PEPTIDE1,PEPTIDE1,1:R1-3:R2$$$V2.0",
        "PEPTIDE1{[dA]G.F}$$$$V2.0",
    ],
)
def test_both_opt_in_scans_reject_invalid_or_ambiguous_residues(s):
    with pytest.raises(ValueError):
        scan(s)
    with pytest.raises(ValueError):
        engine.enumerate_medicinal_modifications(s, scan_mode="cyclic_nme")


@pytest.mark.parametrize("key", ["censored", "censoring"])
@pytest.mark.parametrize("bad", [False, [], "right", [["test_score", "left"]]])
def test_bad_censoring_metadata_is_rejected(key, bad):
    with pytest.raises(ValueError, match="must map"):
        rank([{**obs(P, 0), key: bad}, obs("cyclo(F-L-G-A-L-A)", 1)])


def test_top_tie_exposes_edits_even_when_batch_only_shows_one():
    parent = "cyclo(A-L-V-K-F-W)"
    result = rank(
        [obs(parent, 0), obs("cyclo(A-G-V-K-F-W)", 1)],
        text=parent,
        edit_types=["canonical"],
        canonical_subset="AFGDI",
        batch_size=1,
    )
    assert result["status"] == "ok" and result["batch_splits_tie"]
    assert result["top_tie_count"] == 4
    assert {c["edit"] for c in result["top_tie_edits"]} == {
        "L2->A",
        "L2->I",
        "L2->D",
        "L2->F",
    }
    assert [c["candidate_id"] for c in result["top_tie_edits"]] == result["score_ties"][
        0
    ]
