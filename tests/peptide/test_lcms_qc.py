"""Independent numerical and evidence-boundary regression controls."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("rdkit")
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from peppilot.chemistry.lcms_qc import (
    PROTON,
    analyze,
    candidate_library,
    formula_counts,
    ion_mz,
    isotope_envelope,
    load_peak_csv,
    reference_mass,
    reference_species,
    species,
)


@pytest.mark.parametrize("seq", ["GG", "KDE", "CYG", "MWR", "AFIV"])
def test_formula_and_ph_invariance(seq):
    independent = Chem.MolFromFASTA(seq)
    ref = rdMolDescriptors.CalcExactMolWt(independent)
    for ph in [2.0, 7.4, 12.0]:
        comp, target = reference_species(seq, ph)
        assert target.composition == formula_counts(
            rdMolDescriptors.CalcMolFormula(independent)
        )
        assert reference_mass(target)[0] == pytest.approx(ref, abs=2e-6)
        assert ion_mz(target, 2) == pytest.approx((ref + 2 * PROTON) / 2, abs=2e-6)
        assert reference_species(comp.canonical_helm, ph)[1] == target


@pytest.mark.parametrize(
    "seq,alternative,delta",
    [
        ("cyclo(P-L)", "open_head_to_tail", 18.010564684),
        ("C(1,3)-A-C(1,3)", "reduced_disulfide", 2.015650064),
        ("ac-A-S5-A-A-A-S5-A-nh2@RCM(2,6)", "open_rcm", 28.031300128),
        ("ac-C-G-C-nh2@DCA(1,3)", "DCA_unattached_arms_at_1", 35.976677712),
        ("G-M-G", "methionine_oxidation_at_2", 15.99491462),
        ("G-D-G", "aspartimide_formula_at_2", -18.010564684),
    ],
)
def test_formula_hypotheses(seq, alternative, delta):
    comp, target = reference_species(seq)
    lib = candidate_library(comp, target)
    match = next(s for s in lib if s.label.startswith(alternative))
    assert reference_mass(match)[0] - reference_mass(target)[0] == pytest.approx(
        delta, abs=2e-6
    )


def test_fixed_charge_and_bromine():
    seq = "ac-M-G-M-G-M-nh2@TBMB(1,3,5)"
    comp, target = reference_species(seq)
    assert target.fixed_charge == 3
    assert reference_mass(target)[0] / 3 == pytest.approx(ion_mz(target, 3))
    assert reference_species(seq, 2)[1] == reference_species(seq, 12)[1]
    with pytest.raises(ValueError, match="intrinsic"):
        analyze(seq, max_charge=2)
    incomplete = next(
        s
        for s in candidate_library(comp, target)
        if s.label == "TBMB_unattached_arms_at_1"
    )
    assert incomplete.fixed_charge == 2
    assert incomplete.composition["Br"] == 1
    assert not any(
        s.label.startswith("deletion_at_1_") for s in candidate_library(comp, target)
    )


@pytest.mark.parametrize("halogen", ["Cl", "Br"])
def test_isotope_probability_and_spacing(halogen):
    # Independent two-atom binomial check (all charged atoms explicitly present).
    sp = species("binomial", {halogen: 2}, fixed_charge=1)
    pt = Chem.GetPeriodicTable()
    number = pt.GetAtomicNumber(halogen)
    base = pt.GetMostCommonIsotope(number)
    light = pt.GetAbundanceForIsotope(number, base) / 100
    heavy = pt.GetAbundanceForIsotope(number, base + 2) / 100
    dist = isotope_envelope(sp, 1, 5)
    peaks = {p["isotope"]: p for p in dist["peaks"]}
    assert set(peaks) == {0, 2, 4}
    assert peaks[0]["probability"] == pytest.approx(light**2, abs=1e-6)
    assert peaks[2]["probability"] == pytest.approx(2 * light * heavy, abs=1e-6)
    assert peaks[4]["probability"] == pytest.approx(heavy**2, abs=1e-6)
    assert peaks[2]["mz"] - peaks[0]["mz"] == pytest.approx(
        pt.GetMassForIsotope(number, base + 2) - pt.GetMassForIsotope(number, base)
    )
    cut = isotope_envelope(sp, 1, 1)
    assert cut["captured_probability"] == pytest.approx(light**2, abs=1e-6)
    assert cut["discarded_probability"] == pytest.approx(1 - light**2, abs=1e-6)


def test_observational_boundary_and_ambiguity():
    comp, target = reference_species("GAG")
    deletion = next(
        s for s in candidate_library(comp, target) if s.label == "deletion_at_1_G"
    )
    out = analyze(
        "GAG",
        max_charge=1,
        peaks=[
            {"mz": ion_mz(target, 1), "intensity": 1e308},
            {"mz": ion_mz(deletion, 1), "intensity": 1e308},
            {"mz": 1.1, "intensity": 1e308},
        ],
    )
    by_mz = {p["mz"]: p for p in out["intact_ms1_matches"]}
    assert by_mz[ion_mz(deletion, 1)]["ambiguous"]
    assert {h["label"] for h in by_mz[ion_mz(deletion, 1)]["hits"]} >= {
        "deletion_at_1_G",
        "deletion_at_3_G",
    }
    assert out["unique_target_monoisotopic_peak_count"] == 1
    assert out["observed_target_signal_fraction_of_unique_matches"] == 1
    assert out["conversion_estimate"] is None
    out_zero = analyze(
        "GG",
        max_charge=1,
        peaks=[{"mz": ion_mz(reference_species("GG")[1], 1), "intensity": 0}],
    )
    assert out_zero["observed_target_signal_fraction_of_unique_matches"] is None


def test_ms2_product_is_not_ms1():
    out = analyze(
        "GP",
        spectrum_type="ms2",
        precursor_mz=173.0926,
        max_charge=1,
        peaks=[{"mz": 116.0708, "intensity": 100}],
    )
    assert out["target_evidence"] == "compatible_ms2_precursor_metadata_only"
    assert out["ms2_fragment_matches"][0]["hits"][0]["label"] == "y1"
    assert out["unique_target_monoisotopic_peak_count"] == 0
    assert out["conversion_estimate"] is None
    assert out["observed_target_signal_fraction_of_unique_matches"] is None
    assert "intact_ms1_matches" not in out
    cyclic = analyze(
        "cyclo(P-L)",
        spectrum_type="ms2",
        precursor_mz=211.1441043,
        max_charge=1,
        peaks=[{"mz": 86.096, "intensity": 100}],
    )
    assert cyclic["ms2_fragment_matches"] == []
    assert cyclic["precursor_matches"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ppm_tolerance": float("nan")},
        {"max_charge": True},
        {"isotope_bins": 8},
        {"pH": -1},
        {"spectrum_type": "unknown"},
        {"precursor_mz": 100},
        {"peaks": [{"mz": float("inf"), "intensity": 1}]},
        {"peaks": [{"mz": 100, "intensity": -1}]},
        {"peaks": [{"mz": 100, "intensity": 1}, {"mz": 100, "intensity": 2}]},
        {"peaks": [{"mz": 100, "intensity": True}]},
    ],
)
def test_invalid_payload(kwargs):
    with pytest.raises((ValueError, TypeError)):
        analyze("GP", **kwargs)


def test_csv_and_cli(tmp_path):
    path = tmp_path / "peaks.csv"
    path.write_text("mz,intensity\n116.0708,100\n")
    peaks = load_peak_csv(path)
    payload = {
        "notation": "GP",
        "max_charge": 1,
        "spectrum_type": "ms2",
        "precursor_mz": 173.0926,
    }
    expected = analyze(**payload, peaks=peaks)
    script = (
        Path(__file__).resolve().parents[2]
        / "skills/native/peptide-lcms-qc/scripts/run.py"
    )
    result = subprocess.run(
        [sys.executable, str(script)],
        input=json.dumps({**payload, "peak_csv": str(path)}),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout) == expected
    script2 = (
        Path(__file__).resolve().parents[2]
        / "src/peppilot/assets/skills/native/peptide-lcms-qc/scripts/run.py"
    )
    assert script.read_bytes() == script2.read_bytes()
    for entry in [script, script2]:
        desc = subprocess.run(
            [sys.executable, "-S", str(entry), "--describe"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert json.loads(desc.stdout)["skill"] == "peptide-lcms-qc"
    path.write_text("mz,intensity,extra\n100,1,0\n")
    with pytest.raises(ValueError):
        load_peak_csv(path)
