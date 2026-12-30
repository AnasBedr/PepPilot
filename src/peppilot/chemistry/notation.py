"""Deterministic BILN & HELM macromolecular line-notation compiler for linear, cyclic, and bicyclic peptides.

Solves the representation gap between 1D canonical FASTA (cannot express bicycles, N-methylation,
D-enantiomers, or chemical linkers) and raw SMILES (error-prone stereochemistry and ring closures for LLMs).

Supported syntaxes:
1. BILN (Boehringer Ingelheim Line Notation) extended for multi-arm crosslinkers:
   - Linear capped: `ac-G-M-N-S-Q-W-R-S-M-K-V-Q-L-V-A-M-nh2`
   - Head-to-tail cyclic: `G(1,1)-A-V-dA-meL-F(1,2)` or `cyclo(G-A-V-dA-meL-F)`
   - Disulfide cyclic: `ac-C(1,3)-R-G-D-F-C(1,3)-nh2`
   - TBMB bicyclic (3-arm sulfonium / thioether crosslink):
     `ac-G-M(1,3)-N-S-Q-W-R-S-M(2,3)-K-V-Q-L-V-A-M(3,3)-nh2.TBMB(1,1)(2,2)(3,3)`
     or shorthand `ac-G-M-N-S-Q-W-R-S-M-K-V-Q-L-V-A-M-nh2@TBMB(2,9,16)`
2. HELM (Hierarchical Editing Language for Macromolecules v2 subset):
   - `PEPTIDE1{[ac].G.M.N.S.[dA].[meL].M.K.M.[am]}|CHEM1{[TBMB]}$PEPTIDE1,CHEM1,3:R3-1:R1|PEPTIDE1,CHEM1,8:R3-1:R2|PEPTIDE1,CHEM1,10:R3-1:R3$$$V2.0`

Outputs:
- Validated `CompiledPeptide` containing exact `chemical_spec` JSON (100% compatible with
  `build_crosslinked_peptide_topology`), canonical BILN, canonical HELM, `chemical_hash` (SHA-256),
  and optional RDKit atomistic 2D topological Mol + isomeric SMILES + formal charge verification.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
from typing import Any


CANONICAL_AA: dict[str, dict[str, Any]] = {
    "A": {"three": "ALA", "ca_l": "[C@@H](C)", "ca_d": "[C@H](C)", "pka": None, "charge_ph7": 0},
    "R": {"three": "ARG", "ca_l": "[C@@H](CCCNC(=[NH2+])N)", "ca_d": "[C@H](CCCNC(=[NH2+])N)", "pka": 12.48, "charge_ph7": 1, "group": "arginine_sidechain"},
    "N": {"three": "ASN", "ca_l": "[C@@H](CC(=O)N)", "ca_d": "[C@H](CC(=O)N)", "pka": None, "charge_ph7": 0},
    "D": {"three": "ASP", "ca_l": "[C@@H](CC(=O)[O-])", "ca_d": "[C@H](CC(=O)[O-])", "pka": 3.65, "charge_ph7": -1, "group": "aspartate_sidechain"},
    "C": {"three": "CYS", "ca_l": "[C@@H](CS)", "ca_d": "[C@H](CS)", "pka": 8.18, "charge_ph7": 0, "reactive_atom": "SG"},
    "E": {"three": "GLU", "ca_l": "[C@@H](CCC(=O)[O-])", "ca_d": "[C@H](CCC(=O)[O-])", "pka": 4.25, "charge_ph7": -1, "group": "glutamate_sidechain"},
    "Q": {"three": "GLN", "ca_l": "[C@@H](CCC(=O)N)", "ca_d": "[C@H](CCC(=O)N)", "pka": None, "charge_ph7": 0},
    "G": {"three": "GLY", "ca_l": "C", "ca_d": "C", "is_gly": True, "pka": None, "charge_ph7": 0},
    "H": {"three": "HIS", "ca_l": "[C@@H](Cc1c[nH]cn1)", "ca_d": "[C@H](Cc1c[nH]cn1)", "pka": 6.00, "charge_ph7": 0, "group": "histidine_sidechain"},
    "I": {"three": "ILE", "ca_l": "[C@@H]([C@@H](C)CC)", "ca_d": "[C@H]([C@H](C)CC)", "pka": None, "charge_ph7": 0},
    "L": {"three": "LEU", "ca_l": "[C@@H](CC(C)C)", "ca_d": "[C@H](CC(C)C)", "pka": None, "charge_ph7": 0},
    "K": {"three": "LYS", "ca_l": "[C@@H](CCCC[NH3+])", "ca_d": "[C@H](CCCC[NH3+])", "pka": 10.53, "charge_ph7": 1, "group": "lysine_sidechain"},
    "M": {"three": "MET", "ca_l": "[C@@H](CCSC)", "ca_d": "[C@H](CCSC)", "pka": None, "charge_ph7": 0, "reactive_atom": "SD"},
    "F": {"three": "PHE", "ca_l": "[C@@H](Cc1ccccc1)", "ca_d": "[C@H](Cc1ccccc1)", "pka": None, "charge_ph7": 0},
    "P": {"three": "PRO", "ca_l": "proline_l", "ca_d": "proline_d", "is_pro": True, "pka": None, "charge_ph7": 0},
    "S": {"three": "SER", "ca_l": "[C@@H](CO)", "ca_d": "[C@H](CO)", "pka": None, "charge_ph7": 0},
    "T": {"three": "THR", "ca_l": "[C@@H]([C@H](O)C)", "ca_d": "[C@H]([C@@H](O)C)", "pka": None, "charge_ph7": 0},
    "W": {"three": "TRP", "ca_l": "[C@@H](Cc1c[nH]c2ccccc12)", "ca_d": "[C@H](Cc1c[nH]c2ccccc12)", "pka": None, "charge_ph7": 0},
    "Y": {"three": "TYR", "ca_l": "[C@@H](Cc1ccc(O)cc1)", "ca_d": "[C@H](Cc1ccc(O)cc1)", "pka": 10.07, "charge_ph7": 0},
    "V": {"three": "VAL", "ca_l": "[C@@H](C(C)C)", "ca_d": "[C@H](C(C)C)", "pka": None, "charge_ph7": 0},
}

NNAA_MONOMERS: dict[str, dict[str, Any]] = {
    "Aib": {"base": "A", "three": "AIB", "ca": "C(C)(C)", "stereo": "achiral", "n_methyl": False, "charge_ph7": 0, "desc": "2-aminoisobutyric acid (helix stapling)"},
    "Nle": {"base": "L", "three": "NLE", "ca": "[C@@H](CCCC)", "stereo": "L", "n_methyl": False, "charge_ph7": 0, "desc": "L-Norleucine (oxidation-resistant Met bioisostere)"},
    "Orn": {"base": "K", "three": "ORN", "ca": "[C@@H](CCC[NH3+])", "stereo": "L", "n_methyl": False, "charge_ph7": 1, "pka": 10.76, "ionizable": "base", "desc": "L-Ornithine"},
    "Dab": {"base": "K", "three": "DAB", "ca": "[C@@H](CC[NH3+])", "stereo": "L", "n_methyl": False, "charge_ph7": 1, "pka": 9.70, "ionizable": "base", "desc": "L-2,4-diaminobutyric acid"},
    "Hyp": {"base": "P", "three": "HYP", "ca": "hyp_l", "stereo": "L", "n_methyl": False, "charge_ph7": 0, "is_pro": True, "desc": "(2S,4R)-4-hydroxy-L-proline"},
    "Cha": {"base": "F", "three": "CHA", "ca": "[C@@H](CC1CCCCC1)", "stereo": "L", "n_methyl": False, "charge_ph7": 0, "desc": "3-cyclohexyl-L-alanine"},
    "Nal": {"base": "W", "three": "NAL", "ca": "[C@@H](Cc1ccc2ccccc2c1)", "stereo": "L", "n_methyl": False, "charge_ph7": 0, "desc": "3-(2-naphthyl)-L-alanine"},
    "hSer": {"base": "S", "three": "HSE", "ca": "[C@@H](CCO)", "stereo": "L", "n_methyl": False, "charge_ph7": 0, "desc": "L-homoserine"},
    # All-hydrocarbon ring-closing metathesis (RCM) stapling olefin monomers
    "S5": {
        "base": "A", "three": "S5A", "ca": "[C@@](C)(CCCC=C)", "stereo": "L", "n_methyl": False, "charge_ph7": 0,
        "staple_olefin": True, "alkenyl_carbons": 5, "rcm_prefix": "[C@@](C)(CCC",
        "desc": "(S)-2-(4'-pentenyl)alanine (i,i+4 and i,i+7 hydrocarbon RCM staple)",
    },
    "R5": {
        "base": "A", "three": "R5A", "ca": "[C@](C)(CCCC=C)", "stereo": "D", "n_methyl": False, "charge_ph7": 0,
        "staple_olefin": True, "alkenyl_carbons": 5, "rcm_prefix": "[C@](C)(CCC",
        "desc": "(R)-2-(4'-pentenyl)alanine (i,i+3 and i,i+4 hydrocarbon RCM staple)",
    },
    "R8": {
        "base": "A", "three": "R8A", "ca": "[C@](C)(CCCCCCC=C)", "stereo": "D", "n_methyl": False, "charge_ph7": 0,
        "staple_olefin": True, "alkenyl_carbons": 8, "rcm_prefix": "[C@](C)(CCCCCC",
        "desc": "(R)-2-(7'-octenyl)alanine (i,i+7 hydrocarbon RCM staple)",
    },
    "S8": {
        "base": "A", "three": "S8A", "ca": "[C@@](C)(CCCCCCC=C)", "stereo": "L", "n_methyl": False, "charge_ph7": 0,
        "staple_olefin": True, "alkenyl_carbons": 8, "rcm_prefix": "[C@@](C)(CCCCCC",
        "desc": "(S)-2-(7'-octenyl)alanine (i,i+7 hydrocarbon RCM staple)",
    },
    # Beta-amino acid backbone monomers
    "bAla": {
        "base": "G", "three": "BAL", "ca": "CC", "stereo": "achiral", "n_methyl": False, "charge_ph7": 0,
        "backbone_class": "beta", "desc": "beta-Alanine (3-aminopropanoic acid)",
    },
    "b3hAla": {
        "base": "A", "three": "B3A", "ca": "[C@@H](C)C", "stereo": "L", "n_methyl": False, "charge_ph7": 0,
        "backbone_class": "beta", "desc": "(S)-beta3-Homoalanine",
    },
    "b3hPhe": {
        "base": "F", "three": "B3F", "ca": "[C@@H](Cc1ccccc1)C", "stereo": "L", "n_methyl": False, "charge_ph7": 0,
        "backbone_class": "beta", "desc": "(S)-beta3-Homophenylalanine",
    },
    "b3hLys": {
        "base": "K", "three": "B3K", "ca": "[C@@H](CCCC[NH3+])C", "stereo": "L", "n_methyl": False, "charge_ph7": 1,
        "pka": 10.53, "ionizable": "base", "backbone_class": "beta", "desc": "(S)-beta3-Homolysine",
    },
    "b3hGlu": {
        "base": "E", "three": "B3E", "ca": "[C@@H](CCC(=O)[O-])C", "stereo": "L", "n_methyl": False, "charge_ph7": -1,
        "pka": 4.25, "ionizable": "acid", "backbone_class": "beta", "desc": "(S)-beta3-Homoglutamic acid",
    },
    # Peptoid (N-substituted glycine) monomers
    "Sar": {
        "base": "G", "three": "SAR", "ca": "C", "n_substituent": "C", "stereo": "achiral", "n_methyl": False, "charge_ph7": 0,
        "backbone_class": "peptoid", "is_peptoid": True, "desc": "Sarcosine (N-methylglycine peptoid)",
    },
    "Nphe": {
        "base": "F", "three": "NPF", "ca": "C", "n_substituent": "Cc1ccccc1", "stereo": "achiral", "n_methyl": False, "charge_ph7": 0,
        "backbone_class": "peptoid", "is_peptoid": True, "desc": "N-benzylglycine (Phe peptoid)",
    },
    "Nleu": {
        "base": "L", "three": "NPL", "ca": "C", "n_substituent": "CC(C)C", "stereo": "achiral", "n_methyl": False, "charge_ph7": 0,
        "backbone_class": "peptoid", "is_peptoid": True, "desc": "N-isobutylglycine (Leu peptoid)",
    },
    "Nlys": {
        "base": "K", "three": "NPK", "ca": "C", "n_substituent": "CCCC[NH3+]", "n_substituent_neutral": "CCCCN",
        "stereo": "achiral", "n_methyl": False, "charge_ph7": 1, "pka": 10.53, "ionizable": "base",
        "backbone_class": "peptoid", "is_peptoid": True, "desc": "N-(4-aminobutyl)glycine (Lys peptoid)",
    },
    "Nglu": {
        "base": "E", "three": "NPE", "ca": "C", "n_substituent": "CCC(=O)[O-]", "n_substituent_neutral": "CCC(=O)O",
        "stereo": "achiral", "n_methyl": False, "charge_ph7": -1, "pka": 4.25, "ionizable": "acid",
        "backbone_class": "peptoid", "is_peptoid": True, "desc": "N-(2-carboxyethyl)glycine (Glu peptoid)",
    },
    "Nspe": {
        "base": "F", "three": "NSP", "ca": "C", "n_substituent": "[C@@H](C)c1ccccc1", "stereo": "L", "n_methyl": False, "charge_ph7": 0,
        "backbone_class": "peptoid", "is_peptoid": True, "desc": "N-((S)-1-phenylethyl)glycine (chiral helix-inducing peptoid)",
    },
}

STAPLE_OLEFIN_MONOMERS: frozenset[str] = frozenset(
    code for code, meta in NNAA_MONOMERS.items() if meta.get("staple_olefin")
)
BETA_AA_MONOMERS: frozenset[str] = frozenset(
    code for code, meta in NNAA_MONOMERS.items() if meta.get("backbone_class") == "beta"
)
PEPTOID_MONOMERS: frozenset[str] = frozenset(
    code for code, meta in NNAA_MONOMERS.items() if meta.get("is_peptoid")
)

CROSSLINK_COMPONENTS: dict[str, dict[str, Any]] = {
    "TBMB": {
        "component_id": "TBMB",
        "name": "1,3,5-tris(bromomethyl)benzene",
        "smiles": "BrCc1cc(CBr)cc(CBr)c1",
        "arms": 3,
        "leaving_element": "Br",
        "residue_name": "TMB",
        "allowed_anchors": ("M", "C"),
    },
    "TATA": {
        "component_id": "TATA",
        "name": "1,3,5-tri(3-chloropropionyl)-1,3,5-triazinane",
        "smiles": "ClCCC(=O)N1CN(C(=O)CCCl)CN(C(=O)CCCl)C1",
        "arms": 3,
        "leaving_element": "Cl",
        "residue_name": "TAT",
        "allowed_anchors": ("M", "C"),
    },
    "DBMB": {
        "component_id": "DBMB",
        "name": "1,3-bis(bromomethyl)benzene",
        "smiles": "BrCc1cccc(CBr)c1",
        "arms": 2,
        "leaving_element": "Br",
        "residue_name": "DBM",
        "allowed_anchors": ("M", "C"),
    },
    "DCA": {
        "component_id": "DCA",
        "name": "1,3-dichloroacetone",
        "smiles": "ClCC(=O)CCl",
        "arms": 2,
        "leaving_element": "Cl",
        "residue_name": "DCA",
        "allowed_anchors": ("C",),
        "topology_class": "dichloroacetone_stapled_cyclic",
    },
    "BTA": {
        "component_id": "BTA",
        "name": "methylene bis-thioacetal (diiodomethane precursor)",
        "smiles": "ICI",
        "arms": 2,
        "leaving_element": "I",
        "residue_name": "BTA",
        "allowed_anchors": ("C",),
        "topology_class": "thioacetal_stapled_cyclic",
    },
    "HFB": {
        "component_id": "HFB",
        "name": "hexafluorobenzene (1,4-perfluoroaryl cysteine staple)",
        "smiles": "Fc1c(F)c(F)c(F)c(F)c1F",
        "arms": 2,
        "leaving_element": "F",
        "residue_name": "HFB",
        "allowed_anchors": ("C",),
        "topology_class": "perfluoroaryl_stapled_cyclic",
    },
    "DFB": {
        "component_id": "DFB",
        "name": "decafluorobiphenyl (4,4'-perfluoroaryl cysteine staple)",
        "smiles": "Fc1c(F)c(F)c(-c2c(F)c(F)c(F)c(F)c2F)c(F)c1F",
        "arms": 2,
        "leaving_element": "F",
        "residue_name": "DFB",
        "allowed_anchors": ("C",),
        "topology_class": "perfluoroaryl_stapled_cyclic",
    },
}


@dataclass(frozen=True)
class MonomerToken:
    index: int
    raw: str
    base_aa: str
    stereo: str
    n_methyl: bool = False
    nnaa_code: str | None = None
    anchors: tuple[tuple[int, int], ...] = ()


@dataclass
class CompiledPeptide:
    notation_kind: str
    canonical_biln: str
    canonical_helm: str
    base_sequence: str
    length: int
    n_terminus: str
    c_terminus: str
    topology_class: str
    monomers: list[MonomerToken]
    total_charge: int
    microstate_sensitive_sites: list[dict[str, Any]]
    chemical_spec: dict[str, Any]
    chemical_hash: str
    isomeric_smiles: str | None = None
    molecular_formula: str | None = None
    exact_mass: float | None = None
    rdkit_verified: bool = False
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "notation_kind": self.notation_kind,
            "canonical_biln": self.canonical_biln,
            "canonical_helm": self.canonical_helm,
            "base_sequence": self.base_sequence,
            "length": self.length,
            "n_terminus": self.n_terminus,
            "c_terminus": self.c_terminus,
            "topology_class": self.topology_class,
            "total_charge": self.total_charge,
            "microstate_sensitive_sites": self.microstate_sensitive_sites,
            "chemical_hash": self.chemical_hash,
            "isomeric_smiles": self.isomeric_smiles,
            "molecular_formula": self.molecular_formula,
            "exact_mass": self.exact_mass,
            "rdkit_verified": self.rdkit_verified,
            "warnings": self.warnings,
            "monomers": [
                {
                    "index": m.index,
                    "token": m.raw,
                    "base_aa": m.base_aa,
                    "stereo": m.stereo,
                    "n_methyl": m.n_methyl,
                    "nnaa_code": m.nnaa_code,
                }
                for m in self.monomers
            ],
            "chemical_spec": self.chemical_spec,
        }


_ANCHOR_RE = re.compile(r"\((\d+),(\d+)\)")


def _canonical_digest(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# Only aliases checked against CycPeptMPDB isomeric graphs. Do not fold case
# or guess the chemistry of other noncanonical HELM monomers.
CYCPEPT_HELM_ALIASES = {"Me_dA": "medA", "Me_dL": "medL"}


def _parse_monomer_code(code: str, index: int, anchors: list[tuple[int, int]] | None = None) -> MonomerToken:
    token = code.strip()
    if token.startswith("[") and token.endswith("]"):
        token = token[1:-1].strip()
    anc = tuple(anchors or ())

    n_me = False
    work = CYCPEPT_HELM_ALIASES.get(token, token)
    if work.startswith("me") and len(work) >= 3 and work != "met":
        n_me = True
        work = work[2:]
    elif work.startswith("NMe-") or work.startswith("NMe"):
        n_me = True
        work = work[4:] if work.startswith("NMe-") else work[3:]

    if work in NNAA_MONOMERS:
        info = NNAA_MONOMERS[work]
        if n_me and (info.get("is_pro") or info.get("is_peptoid")):
            raise ValueError(f"Position {index} ({token}): Proline/Hyp/peptoid monomer cannot be N-methylated.")
        canonical_tok = ("me" if n_me else "") + work
        return MonomerToken(
            index=index,
            raw=canonical_tok,
            base_aa=info["base"],
            stereo=info["stereo"],
            n_methyl=n_me,
            nnaa_code=work,
            anchors=anc,
        )

    stereo = "L"
    if (work.startswith("d") and len(work) == 2 and work[1] in CANONICAL_AA) or work.startswith("D-"):
        aa = work[1] if len(work) == 2 else work[2:]
        if aa not in CANONICAL_AA:
            raise ValueError(f"Unknown D-amino acid monomer '{token}' at residue {index}")
        stereo = "achiral" if aa == "G" else "D"
        base = aa
    elif len(work) == 1 and work in CANONICAL_AA:
        base = work
        stereo = "achiral" if base == "G" else "L"
    else:
        raise ValueError(
            f"Unsupported monomer '{token}' at residue {index}. "
            f"Supported: 20 canonical L/D AAs (e.g. A, dA), N-methylated AAs (e.g. meA, medA), "
            f"and registered NNAAs {sorted(NNAA_MONOMERS)}."
        )

    if n_me and base == "P":
        raise ValueError(f"Position {index} ({token}): Proline cannot carry an extra N-methyl group.")

    canonical_tok = ("me" if n_me else "") + ("d" + base if stereo == "D" else base)
    return MonomerToken(
        index=index,
        raw=canonical_tok,
        base_aa=base,
        stereo=stereo,
        n_methyl=n_me,
        nnaa_code=None,
        anchors=anc,
    )


def parse_notation(
    notation: str,
    *,
    pH: float = 7.4,
    verify_rdkit: bool = True,
    experimental_conditions: dict[str, Any] | None = None,
) -> CompiledPeptide:
    """Auto-detect and compile BILN, HELM, or canonical linear sequence into CompiledPeptide."""
    text = (notation or "").strip()
    if not text:
        raise ValueError("Empty peptide notation.")
    if text.startswith("PEPTIDE1{") or "$$$" in text:
        return compile_helm(text, pH=pH, verify_rdkit=verify_rdkit, experimental_conditions=experimental_conditions)
    if "-" not in text and not text.lower().startswith("cyclo(") and re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]{2,120}(@[A-Za-z0-9_]+\([\d,\s]+\))?", text):
        if "@" in text:
            seq_p, link_p = text.split("@", 1)
            text = "-".join(list(seq_p)) + "@" + link_p
        else:
            text = "-".join(list(text))
    return compile_biln(text, pH=pH, verify_rdkit=verify_rdkit, experimental_conditions=experimental_conditions)


def compile_biln(
    biln: str,
    *,
    pH: float = 7.4,
    verify_rdkit: bool = True,
    experimental_conditions: dict[str, Any] | None = None,
) -> CompiledPeptide:
    """Compile extended BILN string into a deterministic chemical specification and RDKit topology."""
    raw = biln.strip()
    head_to_tail = False
    shorthand_linker: tuple[str, list[int]] | None = None

    if "@" in raw:
        seq_part, linker_part = raw.rsplit("@", 1)
        m = re.fullmatch(r"([A-Za-z0-9_]+)\(([\d,\s]+)\)", linker_part.strip())
        if not m:
            raise ValueError(f"Invalid crosslinker shorthand '@{linker_part}'. Expected e.g. @TBMB(2,9,16).")
        cname = m.group(1).upper()
        positions = [int(x.strip()) for x in m.group(2).split(",") if x.strip()]
        shorthand_linker = (cname, positions)
        raw = seq_part.strip()

    if raw.lower().startswith("cyclo(") and raw.endswith(")"):
        head_to_tail = True
        raw = raw[6:-1].strip()
        if "-" not in raw and re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]{2,120}", raw):
            raw = "-".join(list(raw))

    parts = raw.split(".")
    chain_str = parts[0].strip()
    ext_components_raw = [p.strip() for p in parts[1:] if p.strip()]

    tokens = [t.strip() for t in chain_str.split("-") if t.strip()]
    if not tokens:
        raise ValueError("No monomer tokens found in BILN chain.")

    n_terminus = "free"
    c_terminus = "free"
    if tokens[0].lower() in {"ac", "[ac]"}:
        n_terminus = "acetylated"
        tokens = tokens[1:]
    elif tokens[0].lower() in {"clac", "[clac]"}:
        n_terminus = "chloroacetylated"
        tokens = tokens[1:]
    if tokens and tokens[-1].lower() in {"nh2", "am", "[am]", "[nh2]"}:
        c_terminus = "primary_amide"
        tokens = tokens[:-1]

    if head_to_tail and (n_terminus != "free" or c_terminus != "free"):
        raise ValueError("Head-to-tail cyclic peptide cannot simultaneously carry N/C terminal caps.")
    if len(tokens) < 2:
        raise ValueError("Peptide must contain at least 2 amino acid residues.")

    monomers: list[MonomerToken] = []
    anchor_groups: dict[int, list[tuple[str, int, int]]] = {}

    for idx, tok in enumerate(tokens, start=1):
        anchors = [(int(g), int(r)) for g, r in _ANCHOR_RE.findall(tok)]
        clean_code = _ANCHOR_RE.sub("", tok).strip()
        m_tok = _parse_monomer_code(clean_code, idx, anchors)
        monomers.append(m_tok)
        for g_id, r_pt in anchors:
            anchor_groups.setdefault(g_id, []).append(("PEP", idx, r_pt))

    linker_specs: list[tuple[str, list[tuple[int, int]]]] = []
    for comp_str in ext_components_raw:
        c_anchors = [(int(g), int(r)) for g, r in _ANCHOR_RE.findall(comp_str)]
        cname = _ANCHOR_RE.sub("", comp_str).strip().upper()
        if cname not in CROSSLINK_COMPONENTS:
            raise ValueError(f"Unsupported crosslinker '{cname}'. Registered: {sorted(CROSSLINK_COMPONENTS)}")
        linker_specs.append((cname, c_anchors))
        for g_id, arm_idx in c_anchors:
            anchor_groups.setdefault(g_id, []).append((cname, arm_idx, 3))

    if shorthand_linker is not None and shorthand_linker[0] == "THIOETHER":
        _, positions = shorthand_linker
        if len(positions) != 2 or positions[0] != 1 or not (2 <= positions[1] <= len(monomers)):
            raise ValueError(
                f"@thioether(1,k) requires N-terminal position 1 and a Cys position k in 2..{len(monomers)}, got {positions}"
            )
        cys_pos = positions[1]
        if monomers[cys_pos - 1].base_aa != "C":
            raise ValueError(f"@thioether(1,{cys_pos}) requires residue {cys_pos} to be Cys ('C'), got '{monomers[cys_pos - 1].raw}'")
        if n_terminus not in {"free", "chloroacetylated"}:
            raise ValueError(f"Thioether N-chloroacetyl closure conflicts with n_terminus='{n_terminus}'")
        n_terminus = "chloroacetylated"
        gid = max(anchor_groups.keys(), default=0) + 1
        anchor_groups[gid] = [("PEP", 1, 1), ("PEP", cys_pos, 3)]
        monomers[0] = MonomerToken(
            index=monomers[0].index, raw=monomers[0].raw, base_aa=monomers[0].base_aa,
            stereo=monomers[0].stereo, n_methyl=monomers[0].n_methyl, nnaa_code=monomers[0].nnaa_code,
            anchors=monomers[0].anchors + ((gid, 1),),
        )
        old_c = monomers[cys_pos - 1]
        monomers[cys_pos - 1] = MonomerToken(
            index=old_c.index, raw=old_c.raw, base_aa=old_c.base_aa,
            stereo=old_c.stereo, n_methyl=old_c.n_methyl, nnaa_code=old_c.nnaa_code,
            anchors=old_c.anchors + ((gid, 3),),
        )
        shorthand_linker = None

    rcm_stereos: dict[tuple[int, int], str] = {}
    if shorthand_linker is not None and shorthand_linker[0] in {"RCM", "STAPLE", "RCM_E", "RCM_Z"}:
        cname, positions = shorthand_linker
        if len(positions) != 2 or len(set(positions)) != 2:
            raise ValueError(f"@{cname} requires 2 distinct olefin residue positions, got {positions}")
        p1, p2 = positions
        if not (1 <= p1 <= len(monomers) and 1 <= p2 <= len(monomers)):
            raise ValueError(f"@{cname} residue positions {positions} out of range 1..{len(monomers)}")
        lo, hi = sorted((p1, p2))
        if hi - lo < 2:
            raise ValueError(f"@{cname}({lo},{hi}) cannot staple adjacent or identical residues (min spacing i, i+2).")
        for pos in (lo, hi):
            if monomers[pos - 1].nnaa_code not in STAPLE_OLEFIN_MONOMERS:
                raise ValueError(
                    f"@{cname}({lo},{hi}) requires olefin stapling monomers {sorted(STAPLE_OLEFIN_MONOMERS)} "
                    f"at positions {lo} and {hi}, got '{monomers[pos - 1].raw}' at position {pos}."
                )
        gid = max(anchor_groups.keys(), default=0) + 1
        anchor_groups[gid] = [("PEP", lo, 3), ("PEP", hi, 3)]
        for pos in (lo, hi):
            old_m = monomers[pos - 1]
            monomers[pos - 1] = MonomerToken(
                index=old_m.index, raw=old_m.raw, base_aa=old_m.base_aa,
                stereo=old_m.stereo, n_methyl=old_m.n_methyl, nnaa_code=old_m.nnaa_code,
                anchors=old_m.anchors + ((gid, 3),),
            )
        if cname == "RCM_E":
            rcm_stereos[(lo, hi)] = "E"
        elif cname == "RCM_Z":
            rcm_stereos[(lo, hi)] = "Z"
        shorthand_linker = None

    if shorthand_linker is not None and shorthand_linker[0] == "THIOACETAL":
        shorthand_linker = ("BTA", shorthand_linker[1])

    if shorthand_linker is not None:
        cname, positions = shorthand_linker
        if cname not in CROSSLINK_COMPONENTS:
            raise ValueError(
                f"Unsupported crosslinker '{cname}'. Registered: "
                f"{sorted([*CROSSLINK_COMPONENTS, 'THIOETHER', 'THIOACETAL', 'RCM', 'STAPLE', 'RCM_E', 'RCM_Z'])}"
            )
        expected_arms = CROSSLINK_COMPONENTS[cname]["arms"]
        if len(positions) != expected_arms or len(set(positions)) != len(positions):
            raise ValueError(f"{cname} requires {expected_arms} distinct residue positions, got {positions}")
        next_gid = max(anchor_groups.keys(), default=0) + 1
        c_anchors = []
        for arm_i, pos in enumerate(positions, start=1):
            if not (1 <= pos <= len(monomers)):
                raise ValueError(f"Crosslink residue {pos} out of range 1..{len(monomers)}")
            gid = next_gid + arm_i - 1
            anchor_groups[gid] = [("PEP", pos, 3), (cname, arm_i, 3)]
            c_anchors.append((gid, arm_i))
            old = monomers[pos - 1]
            monomers[pos - 1] = MonomerToken(
                index=old.index, raw=old.raw, base_aa=old.base_aa, stereo=old.stereo,
                n_methyl=old.n_methyl, nnaa_code=old.nnaa_code, anchors=old.anchors + ((gid, 3),),
            )
        linker_specs.append((cname, c_anchors))

    return _assemble_compiled_peptide(
        notation_kind="biln",
        monomers=monomers,
        n_terminus=n_terminus,
        c_terminus=c_terminus,
        head_to_tail_flag=head_to_tail,
        anchor_groups=anchor_groups,
        linker_specs=linker_specs,
        rcm_stereos=rcm_stereos,
        pH=pH,
        verify_rdkit=verify_rdkit,
        experimental_conditions=experimental_conditions,
    )


def compile_helm(
    helm: str,
    *,
    pH: float = 7.4,
    verify_rdkit: bool = True,
    experimental_conditions: dict[str, Any] | None = None,
) -> CompiledPeptide:
    """Compile HELM v2 macromolecular notation into CompiledPeptide."""
    sections = helm.strip().split("$")
    if len(sections) < 2:
        raise ValueError("Invalid HELM string: missing '$' polymer/connection delimiters.")
    polymers_raw = sections[0]
    connections_raw = sections[1] if len(sections) > 1 else ""
    extended_raw = sections[3].strip() if len(sections) > 3 else ""
    rcm_stereos: dict[tuple[int, int], str] = {}
    if extended_raw.startswith("{") and extended_raw.endswith("}"):
        try:
            ext_meta = json.loads(extended_raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid HELM extended annotation JSON: {extended_raw}") from exc
        raw_rcm_stereo = ext_meta.get("rcm_stereo")
        if isinstance(raw_rcm_stereo, dict):
            for k, v in raw_rcm_stereo.items():
                parts = str(k).split("-")
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    s_val = str(v).upper()
                    if s_val in {"E", "Z"}:
                        lo_i, hi_i = sorted((int(parts[0]), int(parts[1])))
                        rcm_stereos[(lo_i, hi_i)] = s_val

    poly_matches = re.findall(r"([A-Z]+\d+)\{([^}]+)\}", polymers_raw)
    if not poly_matches:
        raise ValueError("No polymer blocks found in HELM string.")

    pep_tokens_raw: list[str] = []
    chem_map: dict[str, str] = {}
    for pid, body in poly_matches:
        if pid.startswith("PEPTIDE"):
            if pep_tokens_raw:
                raise ValueError("Multi-chain PEPTIDE blocks are not supported in single-ligand mode.")
            pep_tokens_raw = [t.strip() for t in re.findall(r"\[[^\]]+\]|[^.]+", body) if t.strip() and t.strip() != "."]
        elif pid.startswith("CHEM"):
            cname = body.strip()
            if cname.startswith("[") and cname.endswith("]"):
                cname = cname[1:-1].strip()
            cname = cname.upper()
            if cname not in CROSSLINK_COMPONENTS:
                raise ValueError(f"Unsupported HELM CHEM monomer '{cname}'.")
            chem_map[pid] = cname

    n_terminus = "free"
    c_terminus = "free"
    if pep_tokens_raw and pep_tokens_raw[0].lower() in {"[ac]", "ac"}:
        n_terminus = "acetylated"
        pep_tokens_raw = pep_tokens_raw[1:]
    elif pep_tokens_raw and pep_tokens_raw[0].lower() in {"[clac]", "clac"}:
        n_terminus = "chloroacetylated"
        pep_tokens_raw = pep_tokens_raw[1:]
    if pep_tokens_raw and pep_tokens_raw[-1].lower() in {"[am]", "[nh2]", "am", "nh2"}:
        c_terminus = "primary_amide"
        pep_tokens_raw = pep_tokens_raw[:-1]

    offset = 1 if n_terminus in {"acetylated", "chloroacetylated"} else 0
    monomers = [_parse_monomer_code(tok, idx) for idx, tok in enumerate(pep_tokens_raw, start=1)]

    anchor_groups: dict[int, list[tuple[str, int, int]]] = {}
    linker_anchors: dict[str, list[tuple[int, int]]] = {cname: [] for cname in chem_map.values()}
    head_to_tail = False

    if connections_raw.strip():
        for gid, conn in enumerate(connections_raw.split("|"), start=1):
            conn = conn.strip()
            if not conn:
                continue
            cparts = conn.split(",")
            if len(cparts) != 3:
                raise ValueError(f"Invalid HELM connection '{conn}'")
            src, dst, pair = cparts[0].strip(), cparts[1].strip(), cparts[2].strip()
            m = re.fullmatch(r"(\d+):R(\d+)-(\d+):R(\d+)", pair)
            if not m:
                raise ValueError(f"Invalid HELM attachment pair '{pair}'")
            p1, r1, p2, r2 = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
            if src.startswith("PEPTIDE") and dst.startswith("PEPTIDE"):
                if n_terminus == "chloroacetylated" and p1 == 1 and r2 == 3:
                    anchor_groups[gid] = [("PEP", 1, 1), ("PEP", p2 - offset, 3)]
                elif n_terminus == "chloroacetylated" and p2 == 1 and r1 == 3:
                    anchor_groups[gid] = [("PEP", 1, 1), ("PEP", p1 - offset, 3)]
                else:
                    idx1, idx2 = p1 - offset, p2 - offset
                    if {r1, r2} == {1, 2} and ({idx1, idx2} == {1, len(monomers)}):
                        head_to_tail = True
                    else:
                        anchor_groups[gid] = [("PEP", idx1, r1), ("PEP", idx2, r2)]
            elif src.startswith("PEPTIDE") and dst in chem_map:
                idx1 = p1 - offset
                cname = chem_map[dst]
                anchor_groups[gid] = [("PEP", idx1, r1), (cname, r2, 3)]
                linker_anchors[cname].append((gid, r2))
            elif dst.startswith("PEPTIDE") and src in chem_map:
                idx2 = p2 - offset
                cname = chem_map[src]
                anchor_groups[gid] = [("PEP", idx2, r2), (cname, r1, 3)]
                linker_anchors[cname].append((gid, r1))
            else:
                raise ValueError(f"Unsupported HELM connection entities: {src} -> {dst}")

    monomer_anchor_map: dict[int, list[tuple[int, int]]] = {}
    for gid, endpoints in anchor_groups.items():
        for ent, pos, rpt in endpoints:
            if ent == "PEP":
                monomer_anchor_map.setdefault(pos, []).append((gid, rpt))
    monomers = [
        MonomerToken(
            index=m.index, raw=m.raw, base_aa=m.base_aa, stereo=m.stereo,
            n_methyl=m.n_methyl, nnaa_code=m.nnaa_code,
            anchors=tuple(monomer_anchor_map.get(m.index, ())),
        )
        for m in monomers
    ]
    linker_specs = [(cname, anchors) for cname, anchors in linker_anchors.items()]

    return _assemble_compiled_peptide(
        notation_kind="helm",
        monomers=monomers,
        n_terminus=n_terminus,
        c_terminus=c_terminus,
        head_to_tail_flag=head_to_tail,
        anchor_groups=anchor_groups,
        linker_specs=linker_specs,
        rcm_stereos=rcm_stereos,
        pH=pH,
        verify_rdkit=verify_rdkit,
        experimental_conditions=experimental_conditions,
    )


def _assemble_compiled_peptide(
    *,
    notation_kind: str,
    monomers: list[MonomerToken],
    n_terminus: str,
    c_terminus: str,
    head_to_tail_flag: bool,
    anchor_groups: dict[int, list[tuple[str, int, int]]],
    linker_specs: list[tuple[str, list[tuple[int, int]]]],
    rcm_stereos: dict[tuple[int, int], str] | None = None,
    pH: float,
    verify_rdkit: bool,
    experimental_conditions: dict[str, Any] | None,
) -> CompiledPeptide:
    N = len(monomers)
    components: list[dict[str, Any]] = []
    connections: list[dict[str, Any]] = []
    charge_states: list[dict[str, Any]] = []
    microstate_sensitive: list[dict[str, Any]] = []
    warnings: list[str] = []

    sulfonium_residues: set[int] = set()
    disulfide_pairs: list[tuple[int, int]] = []
    lactam_pairs: list[tuple[int, int]] = []
    thioether_pairs: list[tuple[int, int]] = []
    rcm_pairs: list[tuple[int, int]] = []
    rcm_stereo_map = dict(rcm_stereos or {})
    head_to_tail = head_to_tail_flag

    for cname, c_anchors in linker_specs:
        cinfo = CROSSLINK_COMPONENTS[cname]
        if len(c_anchors) != cinfo["arms"]:
            raise ValueError(f"Crosslinker {cname} requires {cinfo['arms']} connections, got {len(c_anchors)}")
        components.append(
            {
                "component_id": cinfo["component_id"],
                "name": cinfo["name"],
                "smiles": cinfo["smiles"],
                "residue_name": cinfo["residue_name"],
            }
        )

    for gid in sorted(anchor_groups):
        endpoints = anchor_groups[gid]
        if len(endpoints) != 2:
            raise ValueError(f"Anchor group {gid} must connect exact 2 endpoints, got {endpoints}")
        (e1, p1, r1), (e2, p2, r2) = endpoints
        if e1 == "PEP" and e2 == "PEP":
            if {r1, r2} == {1, 2} and {p1, p2} == {1, N}:
                head_to_tail = True
            elif r1 == 3 and r2 == 3:
                m1, m2 = monomers[p1 - 1], monomers[p2 - 1]
                aa1, aa2 = m1.base_aa, m2.base_aa
                if m1.nnaa_code in STAPLE_OLEFIN_MONOMERS and m2.nnaa_code in STAPLE_OLEFIN_MONOMERS:
                    lo, hi = sorted((p1, p2))
                    if hi - lo < 2:
                        raise ValueError(f"Hydrocarbon RCM staple ({lo},{hi}) requires spacing >= 2 residues.")
                    rcm_pairs.append((lo, hi))
                    c1_len = int(NNAA_MONOMERS[monomers[lo - 1].nnaa_code]["alkenyl_carbons"])
                    c2_len = int(NNAA_MONOMERS[monomers[hi - 1].nnaa_code]["alkenyl_carbons"])
                    bridge_carbons = c1_len + c2_len - 2
                    if hi - lo not in {3, 4, 7}:
                        warnings.append(
                            f"Non-canonical RCM staple spacing (i, i+{hi - lo}) for {monomers[lo - 1].nnaa_code}-{monomers[hi - 1].nnaa_code}; "
                            f"canonical helix spacings are (i,i+3), (i,i+4), or (i,i+7)."
                        )
                    connections.append(
                        {
                            "connection_id": f"rcm_olefin_{lo}_{hi}",
                            "atom1": f"PEP:{lo}:CE",
                            "atom2": f"PEP:{hi}:CE",
                            "bond_order": 2,
                            "bridge_carbons": bridge_carbons,
                            "olefin_geometry": rcm_stereo_map.get((lo, hi), "unspecified"),
                        }
                    )
                elif aa1 == "C" and aa2 == "C":
                    lo, hi = sorted((p1, p2))
                    disulfide_pairs.append((lo, hi))
                    connections.append(
                        {
                            "connection_id": f"disulfide_{lo}_{hi}",
                            "atom1": f"PEP:{lo}:SG",
                            "atom2": f"PEP:{hi}:SG",
                            "bond_order": 1,
                        }
                    )
                elif {aa1, aa2} in ({"K", "D"}, {"K", "E"}):
                    k_pos = p1 if aa1 == "K" else p2
                    de_pos = p2 if aa1 == "K" else p1
                    de_atom = "CG" if monomers[de_pos - 1].base_aa == "D" else "CD"
                    lactam_pairs.append((k_pos, de_pos))
                    connections.append(
                        {
                            "connection_id": f"lactam_{k_pos}_{de_pos}",
                            "atom1": f"PEP:{k_pos}:NZ",
                            "atom2": f"PEP:{de_pos}:{de_atom}",
                            "bond_order": 1,
                        }
                    )
                else:
                    raise ValueError(f"Unsupported sidechain-sidechain cyclization between {m1.raw}{p1} and {m2.raw}{p2}")
            elif n_terminus == "chloroacetylated" and (
                (p1 == 1 and r1 == 1 and r2 == 3 and monomers[p2 - 1].base_aa == "C")
                or (p2 == 1 and r2 == 1 and r1 == 3 and monomers[p1 - 1].base_aa == "C")
            ):
                cys_pos = p2 if (p1 == 1 and r1 == 1) else p1
                thioether_pairs.append((1, cys_pos))
                connections.append(
                    {
                        "connection_id": f"n_chloroacetyl_thioether_1_{cys_pos}",
                        "atom1": "CAP:N_ACETYL:C2",
                        "atom2": f"PEP:{cys_pos}:SG",
                        "bond_order": 1,
                    }
                )
            else:
                raise ValueError(f"Unsupported peptide-peptide BILN R-group pairing: {endpoints}")
        else:
            pep_ent, linker_ent = ((e1, p1, r1), (e2, p2, r2)) if e1 == "PEP" else ((e2, p2, r2), (e1, p1, r1))
            _, res_idx, _ = pep_ent
            cname, arm_idx, _ = linker_ent
            cinfo = CROSSLINK_COMPONENTS[cname]
            m_tok = monomers[res_idx - 1]
            allowed_anchors = tuple(cinfo.get("allowed_anchors", ("M", "C")))
            if m_tok.base_aa not in allowed_anchors or m_tok.nnaa_code is not None:
                allowed_desc = " or ".join("Met (SD)" if a == "M" else "Cys (SG)" for a in allowed_anchors)
                raise ValueError(
                    f"Crosslinker {cname} at position {res_idx} ({m_tok.raw}) requires {allowed_desc} anchor."
                )
            if m_tok.base_aa == "M":
                pep_atom = "SD"
                sulfonium_residues.add(res_idx)
            else:
                pep_atom = "SG"
            connections.append(
                {
                    "connection_id": f"{m_tok.base_aa.lower()}{res_idx}_{cname.lower()}_arm{arm_idx}",
                    "peptide_residue": res_idx,
                    "peptide_atom": pep_atom,
                    "component_id": cname,
                    "reactive_group_index": arm_idx,
                    "leaving_element": cinfo["leaving_element"],
                    "bond_order": 1,
                    "stereochemistry": "unspecified",
                }
            )

    if head_to_tail:
        if n_terminus != "free" or c_terminus != "free":
            raise ValueError("Head-to-tail cyclic topology requires uncapped N and C termini.")
        connections.insert(
            0,
            {
                "connection_id": f"head_to_tail_1_{N}",
                "atom1": "PEP:1:N",
                "atom2": f"PEP:{N}:C",
                "bond_order": 1,
            },
        )

    lactam_flat = {p for pair in lactam_pairs for p in pair}
    disulfide_flat = {p for pair in disulfide_pairs for p in pair}
    thioether_cys_flat = {c_pos for _, c_pos in thioether_pairs}
    total_charge = 0

    if not head_to_tail:
        if n_terminus == "free":
            n_pka = 8.0
            if abs(pH - n_pka) < 1.0:
                microstate_sensitive.append({"site": "N_terminus", "residue": 1, "pKa": n_pka, "pH": pH})
            if pH <= n_pka:
                total_charge += 1
                charge_states.append({"residue": 1, "atom_name": "N", "formal_charge": 1, "basis": f"protonated N-terminus at pH {pH}"})
        if c_terminus == "free":
            c_pka = 3.1
            if abs(pH - c_pka) < 1.0:
                microstate_sensitive.append({"site": "C_terminus", "residue": N, "pKa": c_pka, "pH": pH})
            if pH >= c_pka:
                total_charge -= 1
                charge_states.append({"residue": N, "atom_name": "OXT", "formal_charge": -1, "basis": f"deprotonated C-terminus at pH {pH}"})

    for m in monomers:
        if m.index in sulfonium_residues:
            total_charge += 1
            charge_states.append(
                {
                    "atom": f"PEP:{m.index}:SD",
                    "formal_charge": 1,
                    "explicit_hydrogens": 0,
                    "basis": "alkylated sulfonium product",
                }
            )
            continue
        if m.index in lactam_flat or m.index in disulfide_flat or m.index in thioether_cys_flat:
            continue

        if m.nnaa_code is not None:
            nnaa_info = NNAA_MONOMERS[m.nnaa_code]
            pka = nnaa_info.get("pka")
            ion_kind = nnaa_info.get("ionizable")
            if pka is not None:
                if abs(pH - pka) < 1.0:
                    microstate_sensitive.append({"site": m.nnaa_code, "residue": m.index, "pKa": pka, "pH": pH})
                if ion_kind == "base" and pH <= pka:
                    total_charge += 1
                    charge_states.append({"residue": m.index, "group": f"{m.nnaa_code}_sidechain", "formal_charge": 1, "basis": f"dominant at pH {pH}"})
                elif ion_kind == "acid" and pH >= pka:
                    total_charge -= 1
                    charge_states.append({"residue": m.index, "group": f"{m.nnaa_code}_sidechain", "formal_charge": -1, "basis": f"dominant at pH {pH}"})
            continue

        info = CANONICAL_AA[m.base_aa]
        pka = info.get("pka")
        if pka is not None and abs(pH - pka) < 1.0:
            microstate_sensitive.append({"site": f"{m.base_aa}{m.index}", "residue": m.index, "pKa": pka, "pH": pH})

        if m.base_aa == "R":
            if pH <= pka:
                total_charge += 1
                charge_states.append(
                    {
                        "residue": m.index,
                        "group": "arginine_sidechain",
                        "formal_charge": 1,
                        "hydrogen_delta": 1,
                        "basis": f"dominant state at pH {pH}",
                    }
                )
        elif m.base_aa == "K":
            if pH <= pka:
                total_charge += 1
                charge_states.append(
                    {
                        "residue": m.index,
                        "atom_name": "NZ",
                        "formal_charge": 1,
                        "hydrogen_delta": 1,
                        "basis": f"dominant state at pH {pH}",
                    }
                )
        elif m.base_aa == "H":
            if pH < pka:
                total_charge += 1
                charge_states.append(
                    {
                        "residue": m.index,
                        "atom_name": "ND1",
                        "formal_charge": 1,
                        "hydrogen_delta": 1,
                        "basis": f"imidazolium protonated at pH {pH} < {pka}",
                    }
                )
        elif m.base_aa == "D":
            if pH >= pka:
                total_charge -= 1
                charge_states.append(
                    {
                        "residue": m.index,
                        "atom_name": "OD2",
                        "formal_charge": -1,
                        "hydrogen_delta": -1,
                        "basis": f"dominant state at pH {pH}",
                    }
                )
        elif m.base_aa == "E":
            if pH >= pka:
                total_charge -= 1
                charge_states.append(
                    {
                        "residue": m.index,
                        "atom_name": "OE2",
                        "formal_charge": -1,
                        "hydrogen_delta": -1,
                        "basis": f"dominant state at pH {pH}",
                    }
                )
        elif m.base_aa in {"C", "Y"} and pH > pka:
            total_charge -= 1
            charge_states.append(
                {
                    "residue": m.index,
                    "atom_name": "SG" if m.base_aa == "C" else "OH",
                    "formal_charge": -1,
                    "hydrogen_delta": -1,
                    "basis": f"deprotonated at alkaline pH {pH}",
                }
            )

    if any(CROSSLINK_COMPONENTS[c]["arms"] >= 3 for c, _ in linker_specs):
        topology_class = "crosslinked_bicyclic"
    elif rcm_pairs and (len(rcm_pairs) >= 2 or linker_specs or disulfide_pairs or lactam_pairs):
        topology_class = "multi_stapled_bicyclic"
    elif rcm_pairs:
        topology_class = "hydrocarbon_stapled_cyclic"
    elif linker_specs:
        explicit_topos = [CROSSLINK_COMPONENTS[c].get("topology_class") for c, _ in linker_specs if CROSSLINK_COMPONENTS[c].get("topology_class")]
        topology_class = explicit_topos[0] if len(linker_specs) == 1 and explicit_topos else "crosslinked_monocyclic"
    elif head_to_tail:
        topology_class = "head_to_tail_cyclic"
    elif disulfide_pairs:
        topology_class = "disulfide_cyclic"
    elif thioether_pairs:
        topology_class = "thioether_lariat_cyclic" if any(c < N for _, c in thioether_pairs) else "thioether_cyclic"
    elif lactam_pairs:
        topology_class = "lactam_cyclic"
    else:
        topology_class = "linear"

    has_d = any(m.stereo == "D" for m in monomers)
    has_l = any(m.stereo == "L" for m in monomers)
    stereo_mode = "mixed_LD" if (has_d and has_l) else ("all_D" if has_d else "standard_L")
    base_sequence = "".join(m.base_aa for m in monomers)

    canonical_biln, canonical_helm = _format_canonical_notations(
        monomers=monomers,
        n_terminus=n_terminus,
        c_terminus=c_terminus,
        head_to_tail=head_to_tail,
        disulfide_pairs=disulfide_pairs,
        lactam_pairs=lactam_pairs,
        thioether_pairs=thioether_pairs,
        rcm_pairs=rcm_pairs,
        rcm_stereos=rcm_stereo_map,
        linker_specs=linker_specs,
        anchor_groups=anchor_groups,
    )

    chemical_spec: dict[str, Any] = {
        "sequence": base_sequence,
        "canonical_biln": canonical_biln,
        "canonical_helm": canonical_helm,
        "residue_stereochemistry": stereo_mode,
        "noncanonical_monomers": [
            {"residue": m.index, "token": m.raw, "stereo": m.stereo, "n_methyl": m.n_methyl, "nnaa_code": m.nnaa_code}
            for m in monomers
            if m.stereo == "D" or m.n_methyl or m.nnaa_code is not None
        ],
        "n_terminus": n_terminus,
        "c_terminus": c_terminus,
        "components": components,
        "connections": connections,
        "charge_states": charge_states,
        "total_charge": total_charge,
        "uhf": 0,
        "pH": float(pH),
        "experimental_conditions": experimental_conditions or {"pH": float(pH)},
        "expected_components": 1,
    }
    # Explicitly distinguish Hyp from the earlier 4S assignment in cached
    # identities, including when the optional RDKit verification is disabled.
    for entry in chemical_spec["noncanonical_monomers"]:
        if entry["nnaa_code"] == "Hyp":
            entry["sidechain_stereochemistry"] = "4R"
    chem_hash = _canonical_digest(chemical_spec)

    iso_smiles = None
    formula = None
    exact_mass = None
    rdkit_ok = False
    if verify_rdkit:
        try:
            iso_smiles, formula, exact_mass, rdkit_charge = build_rdkit_smiles_from_compiled(
                monomers=monomers,
                n_terminus=n_terminus,
                c_terminus=c_terminus,
                head_to_tail=head_to_tail,
                disulfide_pairs=disulfide_pairs,
                lactam_pairs=lactam_pairs,
                thioether_pairs=thioether_pairs,
                rcm_pairs=rcm_pairs,
                rcm_stereos=rcm_stereo_map,
                linker_specs=linker_specs,
                anchor_groups=anchor_groups,
                pH=pH,
            )
            if rdkit_charge != total_charge:
                raise ValueError(f"Formal charge mismatch between spec ({total_charge}) and RDKit graph ({rdkit_charge})")
            rdkit_ok = True
        except ImportError:
            warnings.append("RDKit not installed in current Python interpreter; skipped atomistic graph verification.")

    return CompiledPeptide(
        notation_kind=notation_kind,
        canonical_biln=canonical_biln,
        canonical_helm=canonical_helm,
        base_sequence=base_sequence,
        length=N,
        n_terminus=n_terminus,
        c_terminus=c_terminus,
        topology_class=topology_class,
        monomers=monomers,
        total_charge=total_charge,
        microstate_sensitive_sites=microstate_sensitive,
        chemical_spec=chemical_spec,
        chemical_hash=chem_hash,
        isomeric_smiles=iso_smiles,
        molecular_formula=formula,
        exact_mass=exact_mass,
        rdkit_verified=rdkit_ok,
        warnings=warnings,
    )


def _format_canonical_notations(
    *,
    monomers: list[MonomerToken],
    n_terminus: str,
    c_terminus: str,
    head_to_tail: bool,
    disulfide_pairs: list[tuple[int, int]],
    lactam_pairs: list[tuple[int, int]],
    thioether_pairs: list[tuple[int, int]] = (),
    rcm_pairs: list[tuple[int, int]] = (),
    rcm_stereos: dict[tuple[int, int], str] | None = None,
    linker_specs: list[tuple[str, list[tuple[int, int]]]],
    anchor_groups: dict[int, list[tuple[str, int, int]]],
) -> tuple[str, str]:
    N = len(monomers)
    res_anchors: dict[int, list[str]] = {}
    comp_parts: list[str] = []
    helm_conns: list[str] = []
    offset = 1 if n_terminus in {"acetylated", "chloroacetylated"} else 0
    gid_counter = 1

    if head_to_tail:
        res_anchors.setdefault(1, []).append(f"({gid_counter},1)")
        res_anchors.setdefault(N, []).append(f"({gid_counter},2)")
        helm_conns.append(f"PEPTIDE1,PEPTIDE1,{1 + offset}:R1-{N + offset}:R2")
        gid_counter += 1

    for lo, hi in sorted(disulfide_pairs):
        res_anchors.setdefault(lo, []).append(f"({gid_counter},3)")
        res_anchors.setdefault(hi, []).append(f"({gid_counter},3)")
        helm_conns.append(f"PEPTIDE1,PEPTIDE1,{lo + offset}:R3-{hi + offset}:R3")
        gid_counter += 1

    for lo, hi in sorted(rcm_pairs):
        res_anchors.setdefault(lo, []).append(f"({gid_counter},3)")
        res_anchors.setdefault(hi, []).append(f"({gid_counter},3)")
        helm_conns.append(f"PEPTIDE1,PEPTIDE1,{lo + offset}:R3-{hi + offset}:R3")
        gid_counter += 1

    for k_pos, de_pos in sorted(lactam_pairs):
        res_anchors.setdefault(k_pos, []).append(f"({gid_counter},3)")
        res_anchors.setdefault(de_pos, []).append(f"({gid_counter},3)")
        helm_conns.append(f"PEPTIDE1,PEPTIDE1,{k_pos + offset}:R3-{de_pos + offset}:R3")
        gid_counter += 1

    for n_pos, cys_pos in sorted(thioether_pairs):
        res_anchors.setdefault(n_pos, []).append(f"({gid_counter},1)")
        res_anchors.setdefault(cys_pos, []).append(f"({gid_counter},3)")
        helm_conns.append(f"PEPTIDE1,PEPTIDE1,1:R1-{cys_pos + offset}:R3")
        gid_counter += 1

    helm_chems: list[str] = []
    for chem_idx, (cname, c_anchors) in enumerate(linker_specs, start=1):
        chem_id = f"CHEM{chem_idx}"
        helm_chems.append(f"{chem_id}{{[{cname}]}}")
        arm_to_res: dict[int, int] = {}
        for old_gid, arm_idx in sorted(c_anchors, key=lambda x: x[1]):
            for ent, pos, _ in anchor_groups[old_gid]:
                if ent == "PEP":
                    arm_to_res[arm_idx] = pos
        c_tags: list[str] = []
        for arm_idx in sorted(arm_to_res):
            pos = arm_to_res[arm_idx]
            res_anchors.setdefault(pos, []).append(f"({gid_counter},3)")
            c_tags.append(f"({gid_counter},{arm_idx})")
            helm_conns.append(f"PEPTIDE1,{chem_id},{pos + offset}:R3-1:R{arm_idx}")
            gid_counter += 1
        comp_parts.append(cname + "".join(c_tags))

    biln_tokens: list[str] = []
    helm_tokens: list[str] = []
    if n_terminus == "acetylated":
        biln_tokens.append("ac")
        helm_tokens.append("[ac]")
    elif n_terminus == "chloroacetylated":
        biln_tokens.append("clac")
        helm_tokens.append("[clac]")
    for m in monomers:
        base_tok = m.raw
        biln_tokens.append(base_tok + "".join(res_anchors.get(m.index, [])))
        helm_tokens.append(base_tok if len(base_tok) == 1 else f"[{base_tok}]")
    if c_terminus == "primary_amide":
        biln_tokens.append("nh2")
        helm_tokens.append("[am]")

    biln_chain = "-".join(biln_tokens)
    canonical_biln = ".".join([biln_chain, *comp_parts]) if comp_parts else biln_chain
    polymers_section = "|".join([f"PEPTIDE1{{{'.'.join(helm_tokens)}}}", *helm_chems])
    conn_section = "|".join(helm_conns)
    explicit_rcm = {
        f"{lo}-{hi}": stereo
        for (lo, hi), stereo in sorted((rcm_stereos or {}).items())
        if stereo in {"E", "Z"}
    }
    ext_section = json.dumps({"rcm_stereo": explicit_rcm}, separators=(",", ":")) if explicit_rcm else ""
    canonical_helm = f"{polymers_section}${conn_section}$${ext_section}$V2.0"
    return canonical_biln, canonical_helm


def build_rdkit_smiles_from_compiled(
    *,
    monomers: list[MonomerToken],
    n_terminus: str,
    c_terminus: str,
    head_to_tail: bool,
    disulfide_pairs: list[tuple[int, int]],
    lactam_pairs: list[tuple[int, int]],
    thioether_pairs: list[tuple[int, int]] = (),
    rcm_pairs: list[tuple[int, int]] = (),
    rcm_stereos: dict[tuple[int, int], str] | None = None,
    linker_specs: list[tuple[str, list[tuple[int, int]]]],
    anchor_groups: dict[int, list[tuple[str, int, int]]],
    pH: float = 7.4,
) -> tuple[str, str, float, int]:
    """Build exact 2D RDKit molecule with chirality, protonation, and macrocycle/bicycle closures."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors

    N = len(monomers)
    next_ring = 10

    def alloc_ring() -> str:
        nonlocal next_ring
        tag = f"%{next_ring}" if next_ring >= 10 else str(next_ring)
        next_ring += 1
        return tag

    h2t_tag = alloc_ring() if head_to_tail else ""
    disulfide_tags: dict[int, str] = {}
    for lo, hi in disulfide_pairs:
        t = alloc_ring()
        disulfide_tags[lo] = t
        disulfide_tags[hi] = t

    lactam_tags: dict[int, str] = {}
    for k_pos, de_pos in lactam_pairs:
        t = alloc_ring()
        lactam_tags[k_pos] = t
        lactam_tags[de_pos] = t

    thioether_n_tag = ""
    thioether_cys_tags: dict[int, str] = {}
    for _, cys_pos in thioether_pairs:
        t = alloc_ring()
        thioether_n_tag = t
        thioether_cys_tags[cys_pos] = t

    rcm_tags: dict[int, tuple[str, str]] = {}
    stereo_lookup = rcm_stereos or {}
    for lo, hi in rcm_pairs:
        t = alloc_ring()
        geom = stereo_lookup.get((lo, hi), "unspecified")
        if geom == "Z":
            rcm_tags[lo] = (t, "/")
            rcm_tags[hi] = (t, "/")
        elif geom == "E":
            rcm_tags[lo] = (t, "/")
            rcm_tags[hi] = (t, "\\")
        else:
            rcm_tags[lo] = (t, "")
            rcm_tags[hi] = (t, "")

    linker_arm_tags: dict[int, str] = {}
    linker_smiles_fragments: list[str] = []
    sulfonium_set: set[int] = set()

    for cname, c_anchors in linker_specs:
        arm_tags: dict[int, str] = {}
        for old_gid, arm_idx in sorted(c_anchors, key=lambda x: x[1]):
            for ent, pos, _ in anchor_groups[old_gid]:
                if ent == "PEP":
                    t = alloc_ring()
                    linker_arm_tags[pos] = t
                    arm_tags[arm_idx] = t
                    if monomers[pos - 1].base_aa == "M":
                        sulfonium_set.add(pos)
        if cname == "TBMB":
            linker_smiles_fragments.append(f"c1(C{arm_tags[1]})cc(C{arm_tags[2]})cc(C{arm_tags[3]})c1")
        elif cname == "TATA":
            linker_smiles_fragments.append(
                f"O=C(CC{arm_tags[1]})N1CN(C(=O)CC{arm_tags[2]})CN(C(=O)CC{arm_tags[3]})C1"
            )
        elif cname == "DBMB":
            linker_smiles_fragments.append(f"c1(C{arm_tags[1]})cccc(C{arm_tags[2]})c1")
        elif cname == "DCA":
            linker_smiles_fragments.append(f"O=C(C{arm_tags[1]})C{arm_tags[2]}")
        elif cname == "BTA":
            linker_smiles_fragments.append(f"C{arm_tags[1]}{arm_tags[2]}")
        elif cname == "HFB":
            linker_smiles_fragments.append(f"c1{arm_tags[1]}c(F)c(F)c{arm_tags[2]}c(F)c1F")
        elif cname == "DFB":
            linker_smiles_fragments.append(
                f"c1{arm_tags[1]}c(F)c(F)c(-c2c(F)c(F)c{arm_tags[2]}c(F)c2F)c(F)c1F"
            )

    res_smiles: list[str] = []
    for m in monomers:
        is_first = m.index == 1
        is_last = m.index == N
        nnaa_meta = NNAA_MONOMERS.get(m.nnaa_code or "", {})

        if m.nnaa_code == "Hyp" or (m.nnaa_code is None and m.base_aa == "P"):
            p_ring = alloc_ring()
            ca_chir = "[C@@H]" if m.stereo != "D" else "[C@H]"
            if is_first and not head_to_tail and n_terminus == "free":
                n_str = f"[NH2+]{p_ring}" if pH <= 8.0 else f"N{p_ring}"
            elif is_first and not head_to_tail and n_terminus == "acetylated":
                n_str = f"CC(=O)N{p_ring}"
            elif is_first and not head_to_tail and n_terminus == "chloroacetylated":
                cap_prefix = f"C{thioether_n_tag}C(=O)" if thioether_n_tag else "ClCC(=O)"
                n_str = f"{cap_prefix}N{p_ring}"
            elif is_first and head_to_tail:
                n_str = f"N{h2t_tag}{p_ring}"
            else:
                n_str = f"N{p_ring}"
            if m.nnaa_code == "Hyp":
                # Traversal runs from C2 to C5, opposite the bundled Hyp template.
                core = f"{n_str}{ca_chir}(C[C@@H](O)C{p_ring})"
            else:
                core = f"{n_str}{ca_chir}(CCC{p_ring})"
        elif nnaa_meta.get("is_peptoid"):
            pka = nnaa_meta.get("pka")
            ion_kind = nnaa_meta.get("ionizable")
            if pka is not None and ion_kind == "base":
                r_sub = nnaa_meta["n_substituent"] if pH <= pka else nnaa_meta["n_substituent_neutral"]
            elif pka is not None and ion_kind == "acid":
                r_sub = nnaa_meta["n_substituent"] if pH >= pka else nnaa_meta["n_substituent_neutral"]
            else:
                r_sub = nnaa_meta["n_substituent"]
            if is_first and not head_to_tail:
                if n_terminus == "acetylated":
                    n_str = f"CC(=O)N({r_sub})"
                elif n_terminus == "chloroacetylated":
                    cap_prefix = f"C{thioether_n_tag}C(=O)" if thioether_n_tag else "ClCC(=O)"
                    n_str = f"{cap_prefix}N({r_sub})"
                else:
                    n_str = f"[NH2+]({r_sub})" if pH <= 8.0 else f"N({r_sub})"
            elif is_first and head_to_tail:
                n_str = f"N{h2t_tag}({r_sub})"
            else:
                n_str = f"N({r_sub})"
            core = f"{n_str}C"
        else:
            me_branch = "(C)" if m.n_methyl else ""
            if is_first and not head_to_tail:
                if n_terminus == "acetylated":
                    n_str = f"CC(=O)N{me_branch}"
                elif n_terminus == "chloroacetylated":
                    cap_prefix = f"C{thioether_n_tag}C(=O)" if thioether_n_tag else "ClCC(=O)"
                    n_str = f"{cap_prefix}N{me_branch}"
                else:
                    if pH <= 8.0:
                        n_str = "[NH2+](C)" if m.n_methyl else "[NH3+]"
                    else:
                        n_str = "N(C)" if m.n_methyl else "N"
            elif is_first and head_to_tail:
                n_str = f"N{h2t_tag}{me_branch}"
            else:
                n_str = f"N{me_branch}"

            ca_str = _residue_ca_smiles(
                m=m,
                pH=pH,
                disulfide_tag=disulfide_tags.get(m.index),
                lactam_tag=lactam_tags.get(m.index),
                linker_tag=linker_arm_tags.get(m.index) or thioether_cys_tags.get(m.index),
                rcm_tag=rcm_tags.get(m.index),
                is_sulfonium=(m.index in sulfonium_set),
            )
            core = f"{n_str}{ca_str}"

        if is_last and head_to_tail:
            c_str = f"C{h2t_tag}(=O)"
        elif is_last and c_terminus == "primary_amide":
            c_str = "C(=O)N"
        elif is_last and c_terminus == "free":
            c_str = "C(=O)[O-]" if pH >= 3.1 else "C(=O)O"
        else:
            c_str = "C(=O)"

        res_smiles.append(core + c_str)

    full_smiles = "".join(res_smiles)
    if linker_smiles_fragments:
        full_smiles = ".".join([full_smiles, *linker_smiles_fragments])

    mol = Chem.MolFromSmiles(full_smiles, sanitize=True)
    if mol is None:
        raise ValueError(f"RDKit failed to sanitize compiled peptide SMILES: {full_smiles}")
    if len(Chem.GetMolFrags(mol)) != 1:
        raise ValueError("Compiled peptide graph is disconnected.")

    iso = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    formula = rdMolDescriptors.CalcMolFormula(mol)
    exact_mw = round(float(Descriptors.ExactMolWt(mol)), 6)
    charge = int(Chem.GetFormalCharge(mol))
    return iso, formula, exact_mw, charge


def _residue_ca_smiles(
    *,
    m: MonomerToken,
    pH: float,
    disulfide_tag: str | None,
    lactam_tag: str | None,
    linker_tag: str | None,
    rcm_tag: tuple[str, str] | None = None,
    is_sulfonium: bool,
) -> str:
    chir = "[C@@H]" if m.stereo != "D" else "[C@H]"
    if m.nnaa_code is not None:
        nnaa_meta = NNAA_MONOMERS[m.nnaa_code]
        if nnaa_meta.get("staple_olefin"):
            if rcm_tag is not None:
                tag, slash = rcm_tag
                return f"{nnaa_meta['rcm_prefix']}{slash}C={tag})"
            return str(nnaa_meta["ca"])
        if m.nnaa_code == "Aib":
            return "C(C)(C)"
        if m.nnaa_code == "Nle":
            return f"{chir}(CCCC)"
        if m.nnaa_code == "Orn":
            return f"{chir}(CCC[NH3+])" if pH <= 10.76 else f"{chir}(CCCN)"
        if m.nnaa_code == "Dab":
            return f"{chir}(CC[NH3+])" if pH <= 9.70 else f"{chir}(CCN)"
        if m.nnaa_code == "Cha":
            return f"{chir}(CC1CCCCC1)"
        if m.nnaa_code == "Nal":
            return f"{chir}(Cc1ccc2ccccc2c1)"
        if m.nnaa_code == "hSer":
            return f"{chir}(CCO)"
        if m.nnaa_code == "bAla":
            return "CC"
        if m.nnaa_code == "b3hAla":
            return "[C@@H](C)C"
        if m.nnaa_code == "b3hPhe":
            return "[C@@H](Cc1ccccc1)C"
        if m.nnaa_code == "b3hLys":
            return "[C@@H](CCCC[NH3+])C" if pH <= 10.53 else "[C@@H](CCCCN)C"
        if m.nnaa_code == "b3hGlu":
            return "[C@@H](CCC(=O)[O-])C" if pH >= 4.25 else "[C@@H](CCC(=O)O)C"

    aa = m.base_aa
    if aa == "G":
        return "C"
    if aa == "M":
        if is_sulfonium and linker_tag:
            return f"{chir}(CC[S+](C){linker_tag})"
        return f"{chir}(CCSC)"
    if aa == "C":
        if disulfide_tag:
            return f"{chir}(CS{disulfide_tag})"
        if linker_tag:
            return f"{chir}(CS{linker_tag})"
        return f"{chir}(C[S-])" if pH > 8.18 else f"{chir}(CS)"
    if aa == "K":
        if lactam_tag:
            return f"{chir}(CCCCN{lactam_tag})"
        return f"{chir}(CCCC[NH3+])" if pH <= 10.53 else f"{chir}(CCCCN)"
    if aa == "D":
        if lactam_tag:
            return f"{chir}(CC{lactam_tag}(=O))"
        return f"{chir}(CC(=O)[O-])" if pH >= 3.65 else f"{chir}(CC(=O)O)"
    if aa == "E":
        if lactam_tag:
            return f"{chir}(CCC{lactam_tag}(=O))"
        return f"{chir}(CCC(=O)[O-])" if pH >= 4.25 else f"{chir}(CCC(=O)O)"
    if aa == "R":
        return f"{chir}(CCCNC(=[NH2+])N)" if pH <= 12.48 else f"{chir}(CCCNC(=N)N)"
    if aa == "H":
        return f"{chir}(Cc1c[nH+]c[nH]1)" if pH < 6.00 else f"{chir}(Cc1c[nH]cn1)"
    if aa == "Y":
        return f"{chir}(Cc1ccc([O-])cc1)" if pH > 10.07 else f"{chir}(Cc1ccc(O)cc1)"

    info = CANONICAL_AA[aa]
    return info["ca_d"] if m.stereo == "D" else info["ca_l"]
