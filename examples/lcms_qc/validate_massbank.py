"""Independent, accession-pinned linear and cyclic peptide reference audit."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from peppilot.chemistry.lcms_qc import analyze, ppm_error

COMMIT = "a35b0885ace0b48a497650695c31893d10a3b032"
BASE = f"https://raw.githubusercontent.com/MassBank/MassBank-data/{COMMIT}"
RECORDS = {
    "RIKEN/MSBNK-RIKEN-PR100136": "GG",
    "RIKEN/MSBNK-RIKEN-PR100397": "GP",
    "RIKEN/MSBNK-RIKEN-PR311065": "GL",
    "mFam/MSBNK-mFam-MC02_001009": "GP",
    "mFam/MSBNK-mFam-MC02_001010": "GP",
    "RIKEN/MSBNK-RIKEN-PR300771": "cyclo(P-L)",
    "RIKEN/MSBNK-RIKEN-PR300781": "cyclo(P-L)",
    "RIKEN/MSBNK-RIKEN-PR300796": "cyclo(P-L)",
}


def field(lines, prefix):
    values = [line[len(prefix) :].strip() for line in lines if line.startswith(prefix)]
    if len(values) != 1:
        raise ValueError(f"Expected one {prefix}")
    return values[0]


def audit(record, notation):
    lines = record.decode("utf-8").splitlines()
    precursor = float(field(lines, "MS$FOCUSED_ION: PRECURSOR_M/Z "))
    adduct = field(lines, "MS$FOCUSED_ION: PRECURSOR_TYPE ")
    assert adduct == "[M+H]+"
    assert field(lines, "AC$MASS_SPECTROMETRY: MS_TYPE ") == "MS2"
    start = next(i for i, line in enumerate(lines) if line.startswith("PK$PEAK:")) + 1
    peaks = []
    for line in lines[start:]:
        if line.strip() == "//":
            break
        mz, intensity, _ = map(float, line.split())
        peaks.append({"mz": mz, "intensity": intensity})
    assert len(peaks) == int(field(lines, "PK$NUM_PEAK:"))
    out = analyze(
        notation,
        peaks=peaks,
        spectrum_type="ms2",
        max_charge=1,
        precursor_mz=precursor,
        ppm_tolerance=10.0,
    )
    target = out["target"]
    calculated = target["ions"][0]["mz"]
    expected_formula = field(lines, "CH$FORMULA:")
    assert target["formula"] == expected_formula
    reported_exact_mass = float(field(lines, "CH$EXACT_MASS:"))
    labels = sorted(
        {
            hit["label"]
            for r in out["ms2_fragment_matches"]
            for hit in r["hits"]
            if r["intensity"] > 0
        }
    )
    return {
        "accession": field(lines, "ACCESSION:"),
        "notation": notation,
        "sha256": hashlib.sha256(record).hexdigest(),
        "formula": expected_formula,
        "calculated_precursor_mz": calculated,
        "precursor_metadata_ppm": ppm_error(precursor, calculated),
        "reported_exact_mass": reported_exact_mass,
        "delta_from_calculated_monoisotopic_da": reported_exact_mass
        - target["reference_monoisotopic_mass"],
        "delta_from_calculated_average_da": reported_exact_mass
        - target["reference_average_mass"],
        "product_peak_count": len(peaks),
        "matched_b_y_labels": labels,
        "residual_precursor_within_10ppm": any(
            abs(ppm_error(p["mz"], calculated)) <= 10 and p["intensity"] > 0
            for p in peaks
        ),
        "conversion_estimate": out["conversion_estimate"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, notation in RECORDS.items():
        accession = name.split("/")[-1]
        path = args.cache / (accession + ".txt")
        if not path.exists():
            with urlopen(f"{BASE}/{name}.txt", timeout=30) as response:
                path.write_bytes(response.read())
        rows.append(audit(path.read_bytes(), notation))
    report = {
        "source": "MassBank/MassBank-data",
        "source_commit": COMMIT,
        "records": rows,
    }
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
