"""Audit a downloaded MoNA Dipeptide_pos snapshot (no spectral redistribution).

Predeclared inclusion: canonical two-residue names, positive MS2, explicit
[M+H]+ precursor, finite centroid list. Non-proton adducts are out of scope.
Keep all in-scope mass or fragment failures; no filtering by measured agreement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
from collections import Counter
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from peppilot.chemistry.lcms_qc import PROTON, analyze, ppm_error

AA3 = dict(
    zip(
        [
            "Ala",
            "Arg",
            "Asn",
            "Asp",
            "Cys",
            "Glu",
            "Gln",
            "Gly",
            "His",
            "Ile",
            "Leu",
            "Lys",
            "Met",
            "Phe",
            "Pro",
            "Ser",
            "Thr",
            "Trp",
            "Tyr",
            "Val",
        ],
        "ARNDCEQGHILKMFPSTWYV",
    )
)


def parse_row(row):
    name = row["compound"][0]["names"][0]["name"]
    if not re.fullmatch(r"[A-Z][a-z]{2}-[A-Z][a-z]{2}", name):
        return None, "noncanonical_name"
    a, b = name.split("-")
    if a not in AA3 or b not in AA3:
        return None, "noncanonical_name"
    metadata = {m["name"]: m["value"] for m in row["metaData"] if not m.get("computed")}
    if (
        metadata.get("ionization mode") != "positive"
        or metadata.get("ms level") != "MS2"
    ):
        return None, "not_positive_ms2"
    if metadata.get("precursor type") != "[M+H]+":
        return None, "excluded_adduct:" + str(metadata.get("precursor type"))
    peaks = [
        {"mz": float(pair.split(":")[0]), "intensity": float(pair.split(":")[1])}
        for pair in row["spectrum"].split()
    ]
    if not peaks:
        return None, "empty_spectrum"
    return {
        "sequence": AA3[a] + AA3[b],
        "precursor": float(metadata["precursor m/z"]),
        "metadata_formula": metadata["molecular formula"],
        "metadata_exact_mass": float(metadata["exact mass"]),
        "peaks": peaks,
    }, None


def evaluate(source):
    data = json.loads(source.read_text())
    if not isinstance(data, list) or len({r["id"] for r in data}) != len(data):
        raise ValueError("Expected unique MoNA record IDs")
    rows, excluded = [], Counter()
    for item in sorted(data, key=lambda row: row["id"]):
        parsed, reason = parse_row(item)
        if reason:
            excluded[reason] += 1
            continue
        seq = parsed["sequence"]
        out = analyze(
            seq,
            peaks=parsed["peaks"],
            spectrum_type="ms2",
            precursor_mz=parsed["precursor"],
            ppm_tolerance=10.0,
            max_charge=1,
        )
        target = out["target"]
        exact_mz = target["ions"][0]["mz"]
        # Compare the independently constructed standard linear peptide graph,
        # not the compiler's own formula read back from its SMILES.
        independent = Chem.MolFromFASTA(seq)
        if independent is None:
            raise ValueError(f"Independent FASTA graph failed: {seq}")
        independent_mass = rdMolDescriptors.CalcExactMolWt(independent) + PROTON
        independent_formula = rdMolDescriptors.CalcMolFormula(independent)
        assert abs(exact_mz - independent_mass) < 2e-6
        assert target["formula"] == independent_formula

        original_graph = Chem.MolFromMolBlock(item["compound"][0]["molFile"])
        source_formula = (
            rdMolDescriptors.CalcMolFormula(original_graph)
            if original_graph is not None
            else None
        )
        # Residual precursor in the measured product-ion spectrum is distinct
        # from nominal/recorded precursor metadata, and never treated as MS1.
        observed = min(
            parsed["peaks"], key=lambda peak: abs(ppm_error(peak["mz"], exact_mz))
        )
        observed_ppm = ppm_error(observed["mz"], exact_mz)
        labels = sorted(
            {
                h["label"]
                for row in out["ms2_fragment_matches"]
                for h in row["hits"]
                if row["intensity"] > 0
            }
        )
        rev_labels = None
        if seq != seq[::-1]:
            rev = analyze(
                seq[::-1],
                peaks=parsed["peaks"],
                spectrum_type="ms2",
                precursor_mz=parsed["precursor"],
                ppm_tolerance=10.0,
                max_charge=1,
            )
            rev_labels = sorted(
                {
                    h["label"]
                    for row in rev["ms2_fragment_matches"]
                    for h in row["hits"]
                    if row["intensity"] > 0
                }
            )
            assert abs(rev["target"]["ions"][0]["mz"] - exact_mz) < 1e-8

        rows.append(
            {
                "id": item["id"],
                "sequence": seq,
                "precursor_metadata_ppm": ppm_error(parsed["precursor"], exact_mz),
                "formula_metadata_agrees": parsed["metadata_formula"]
                == target["formula"],
                "exact_mass_metadata_delta_da": parsed["metadata_exact_mass"]
                - target["reference_monoisotopic_mass"],
                "source_structure_status": "unparseable"
                if source_formula is None
                else "match"
                if source_formula == target["formula"]
                else "mismatch",
                "source_structure_formula": source_formula,
                "nearest_product_peak_to_precursor_ppm": observed_ppm,
                "residual_precursor_observed_within_10ppm": abs(observed_ppm) <= 10
                and observed["intensity"] > 0,
                "matched_b_y_labels": labels,
                "reverse_control_matched_labels": rev_labels,
                "product_peak_count": out["peak_count"],
                "record_sha256": hashlib.sha256(
                    json.dumps(item, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest(),
            }
        )
    if not rows:
        raise ValueError("No eligible records")
    reverse = [r for r in rows if r["reverse_control_matched_labels"] is not None]

    def label_diff(r):
        return len(r["matched_b_y_labels"]) - len(r["reverse_control_matched_labels"])

    summary = {
        "total_records": len(data),
        "included": len(rows),
        "excluded": dict(excluded),
        "unique_sequences": len({x["sequence"] for x in rows}),
        "independent_fasta_formula_mass_agreement": len(rows),
        "precursor_metadata_within_10ppm": sum(
            abs(r["precursor_metadata_ppm"]) <= 10 for r in rows
        ),
        "median_abs_precursor_metadata_ppm": statistics.median(
            abs(r["precursor_metadata_ppm"]) for r in rows
        ),
        "reported_formula_agreement": sum(r["formula_metadata_agrees"] for r in rows),
        "source_structure_status": dict(
            Counter(r["source_structure_status"] for r in rows)
        ),
        "reported_exact_mass_within_1mDa": sum(
            abs(r["exact_mass_metadata_delta_da"]) <= 0.001 for r in rows
        ),
        "residual_precursors_observed_within_10ppm": sum(
            r["residual_precursor_observed_within_10ppm"] for r in rows
        ),
        "with_at_least_one_measured_b_y_match": sum(
            bool(r["matched_b_y_labels"]) for r in rows
        ),
        "reverse_controls": len(reverse),
        "correct_more_fragment_matches": sum(label_diff(r) > 0 for r in reverse),
        "reverse_more_fragment_matches": sum(label_diff(r) < 0 for r in reverse),
        "equal_fragment_matches": sum(label_diff(r) == 0 for r in reverse),
    }
    return {
        "source": "MoNA Dipeptide_pos (rest/spectra/search; tags.text:'Dipeptide_pos')",
        "snapshot_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "summary": summary,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.snapshot)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
