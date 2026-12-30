"""Reviewed-schema AMBER/RESP parameter bundles & RDKit 3D geometry verifier for stapled, thioacetal & peptoid peptides.

Covers Bounty #3 non-canonical peptide modalities:
1. All-hydrocarbon ring-closing metathesis (RCM) stapled peptides (`RCM_S5_S5` i,i+4; `RCM_R8_S5` i,i+7)
2. Cysteine-selective crosslinkers:
   - `DCA_CYS2` (1,3-dichloroacetone ketone bis-thioether)
   - `BTA_CYS2` (methylene bis-thioacetal Cys-S-CH2-S-Cys)
   - `HFB_CYS2` (hexafluorobenzene 1,4-perfluoroaryl staple)
   - `DFB_CYS2` (decafluorobiphenyl 4,4'-perfluoroaryl staple)
3. Non-canonical backbones:
   - `BETA_BACKBONE` (beta-alanine and beta3-homo-amino acids)
   - `PEPTOID_BACKBONE` (N-substituted glycine peptoids with tertiary-amide cis/trans omega torsion parameters)

Scientific provenance invariant (matching `peppilot.engines.tbmb_parameter_source`):
Exported AMBER `.frcmod`, partial-charge templates, and `source_manifest.yaml` bundles carry
`approved: false` until multi-conformer HF/6-31G* RESP & bonded torsion QM scans are signed off.
All partial-charge templates are audited for exact integer formal-charge conservation (|sum(q) - Q| <= 1e-4 e).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any


from .notation import (
    BETA_AA_MONOMERS,
    PEPTOID_MONOMERS,
    CompiledPeptide,
    parse_notation,
)

SCHEMA_VERSION = 1

# ---------------------------------------------------------------------------
# Authoritative Parameter Bundle Registry (AMBER ff14SB boundary + GAFF2 core)
# ---------------------------------------------------------------------------
CROSSLINKER_PARAMETER_BUNDLES: dict[str, dict[str, Any]] = {
    "RCM_S5_S5": {
        "bundle_id": "RCM_S5_S5",
        "modality": "hydrocarbon_stapled_cyclic",
        "description": "All-hydrocarbon i,i+4 (S5,S5) 8-carbon RCM olefin staple -(CH2)3-CH=CH-(CH2)3-.",
        "literature_reference": "Schafmeister et al., JACS 2000; Walensky et al., Science 2004",
        "backbone_forcefield": "ff14SB",
        "crosslink_forcefield": "gaff2_provisional",
        "review_status": "provisional_literature_ff14sb_gaff2_requires_qm_resp_review",
        "approved": False,
        "required_smarts": [
            {"name": "rcm_internal_alkene", "smarts": "[CX4H2]-[CH]=[CH]-[CX4H2]"},
            {"name": "alpha_methyl_quaternary_ca", "smarts": "[NX3]-[CX4](-[CH3])(-[CH2]-[CH2]-[CH2]-[CH]=[CH])-[CX3](=[OX1])"},
        ],
        "monitored_bond_smarts": [
            {"name": "rcm_olefin_cc", "smarts": "[CH]=[CH]", "min_angstrom": 1.28, "max_angstrom": 1.40, "equilibrium_angstrom": 1.335},
            {"name": "allylic_c_c", "smarts": "[CH2]-[CH]=[CH]", "atom_pair": (0, 1), "min_angstrom": 1.44, "max_angstrom": 1.57, "equilibrium_angstrom": 1.505},
        ],
        "geometry_bounds": {
            "expected_spacing": [3, 4],
            "bridge_carbons": 8,
            "ca_ca_target_angstrom": [5.5, 7.2],
            "min_nonbonded_angstrom": 1.85,
            "max_covalent_bond_angstrom": 2.35,
            "min_covalent_bond_angstrom": 0.90,
        },
        "amber_frcmod": {
            "remark": "Provisional ff14SB/GAFF2 RCM S5-S5 hydrocarbon olefin staple parameters (unapproved pending QM/RESP)",
            "mass": [
                ("c2", 12.01, 0.360, "sp2 alkene carbon in RCM staple"),
                ("c3", 12.01, 0.360, "sp3 aliphatic carbon in RCM staple"),
                ("ha", 1.008, 0.135, "alkene hydrogen"),
                ("hc", 1.008, 0.135, "aliphatic hydrogen"),
            ],
            "bond": [
                ("c2-c2", 589.7, 1.335, "RCM internal C=C double bond"),
                ("c2-c3", 328.3, 1.505, "allylic C_sp2-C_sp3 bond"),
                ("c3-c3", 303.1, 1.535, "aliphatic staple tether C-C"),
                ("CT-c3", 303.1, 1.535, "ff14SB CA to staple CB boundary"),
            ],
            "angle": [
                ("c2-c2-c3", 64.4, 123.4, "internal alkene C=C-C angle"),
                ("c2-c3-c3", 63.6, 111.8, "allylic C=C-C-C angle"),
                ("c3-c3-c3", 63.2, 110.6, "aliphatic tether C-C-C angle"),
                ("CT-c3-c3", 63.2, 111.2, "CA-CB-CG boundary angle"),
            ],
            "dihe": [
                ("c3-c2-c2-c3", 4, 26.60, 180.0, 2.0, "RCM alkene planarity barrier"),
                ("c2-c3-c3-c3", 1, 0.18, 0.0, 3.0, "allylic tether torsion"),
                ("CT-c3-c3-c3", 1, 0.16, 0.0, 3.0, "staple proximal tether torsion"),
            ],
            "improper": [
                ("c3-ha-c2-c2", 1.1, 180.0, 2.0, "sp2 alkene CH out-of-plane"),
            ],
        },
        "residue_templates": {
            "S5L": {
                "formal_charge": 0,
                "description": "Stapled (S)-2-(4'-pentenyl)alanine half-residue (C_alpha + CH3 + (CH2)3-CH=)",
                "atoms": [
                    {"name": "N", "type": "N", "charge": -0.4157},
                    {"name": "H", "type": "H", "charge": 0.2719},
                    {"name": "CA", "type": "CX", "charge": 0.0380},
                    {"name": "C", "type": "C", "charge": 0.5973},
                    {"name": "O", "type": "O", "charge": -0.5679},
                    {"name": "CB1", "type": "c3", "charge": -0.1825},
                    {"name": "HB11", "type": "hc", "charge": 0.0603},
                    {"name": "HB12", "type": "hc", "charge": 0.0603},
                    {"name": "HB13", "type": "hc", "charge": 0.0603},
                    {"name": "CB2", "type": "c3", "charge": -0.0240},
                    {"name": "HB21", "type": "hc", "charge": 0.0360},
                    {"name": "HB22", "type": "hc", "charge": 0.0360},
                    {"name": "CG", "type": "c3", "charge": -0.0720},
                    {"name": "HG1", "type": "hc", "charge": 0.0360},
                    {"name": "HG2", "type": "hc", "charge": 0.0360},
                    {"name": "CD", "type": "c3", "charge": -0.0540},
                    {"name": "HD1", "type": "hc", "charge": 0.0410},
                    {"name": "HD2", "type": "hc", "charge": 0.0410},
                    {"name": "CE", "type": "c2", "charge": -0.1180},
                    {"name": "HE", "type": "ha", "charge": 0.1200},
                ],
            },
        },
    },
    "RCM_R8_S5": {
        "bundle_id": "RCM_R8_S5",
        "modality": "hydrocarbon_stapled_cyclic",
        "description": "All-hydrocarbon i,i+7 (R8,S5) 11-carbon RCM olefin staple -(CH2)6-CH=CH-(CH2)3-.",
        "literature_reference": "Verdine & Hilinski, Methods Enzymol. 2012",
        "backbone_forcefield": "ff14SB",
        "crosslink_forcefield": "gaff2_provisional",
        "review_status": "provisional_literature_ff14sb_gaff2_requires_qm_resp_review",
        "approved": False,
        "required_smarts": [
            {"name": "rcm_internal_alkene", "smarts": "[CX4H2]-[CH]=[CH]-[CX4H2]"},
            {"name": "octenyl_chain_tether", "smarts": "[CX4H2]-[CX4H2]-[CX4H2]-[CX4H2]-[CX4H2]-[CX4H2]-[CH]=[CH]"},
        ],
        "monitored_bond_smarts": [
            {"name": "rcm_olefin_cc", "smarts": "[CH]=[CH]", "min_angstrom": 1.28, "max_angstrom": 1.40, "equilibrium_angstrom": 1.335},
            {"name": "allylic_c_c", "smarts": "[CH2]-[CH]=[CH]", "atom_pair": (0, 1), "min_angstrom": 1.44, "max_angstrom": 1.57, "equilibrium_angstrom": 1.505},
        ],
        "geometry_bounds": {
            "expected_spacing": [7],
            "bridge_carbons": 11,
            "ca_ca_target_angstrom": [9.2, 11.8],
            "min_nonbonded_angstrom": 1.85,
            "max_covalent_bond_angstrom": 2.35,
            "min_covalent_bond_angstrom": 0.90,
        },
        "amber_frcmod": {
            "remark": "Provisional ff14SB/GAFF2 RCM R8-S5 (i,i+7) 11-carbon hydrocarbon staple parameters",
            "mass": [
                ("c2", 12.01, 0.360, "sp2 alkene carbon"),
                ("c3", 12.01, 0.360, "sp3 tether carbon"),
                ("ha", 1.008, 0.135, "alkene hydrogen"),
                ("hc", 1.008, 0.135, "aliphatic hydrogen"),
            ],
            "bond": [
                ("c2-c2", 589.7, 1.335, "RCM internal C=C double bond"),
                ("c2-c3", 328.3, 1.505, "allylic C_sp2-C_sp3 bond"),
                ("c3-c3", 303.1, 1.535, "octenyl/pentenyl tether C-C"),
                ("CT-c3", 303.1, 1.535, "ff14SB CA to staple CB boundary"),
            ],
            "angle": [
                ("c2-c2-c3", 64.4, 123.4, "internal alkene C=C-C angle"),
                ("c2-c3-c3", 63.6, 111.8, "allylic C=C-C-C angle"),
                ("c3-c3-c3", 63.2, 110.6, "aliphatic tether C-C-C angle"),
            ],
            "dihe": [
                ("c3-c2-c2-c3", 4, 26.60, 180.0, 2.0, "RCM alkene planarity barrier"),
                ("c3-c3-c3-c3", 1, 0.18, 0.0, 3.0, "long-chain aliphatic torsion"),
            ],
            "improper": [
                ("c3-ha-c2-c2", 1.1, 180.0, 2.0, "sp2 alkene CH out-of-plane"),
            ],
        },
        "residue_templates": {
            "R8L": {
                "formal_charge": 0,
                "description": "Stapled (R)-2-(7'-octenyl)alanine half-residue (C_alpha + CH3 + (CH2)6-CH=)",
                "atoms": [
                    {"name": "N", "type": "N", "charge": -0.4157},
                    {"name": "H", "type": "H", "charge": 0.2719},
                    {"name": "CA", "type": "CX", "charge": 0.0380},
                    {"name": "C", "type": "C", "charge": 0.5973},
                    {"name": "O", "type": "O", "charge": -0.5679},
                    {"name": "CB1", "type": "c3", "charge": -0.1825},
                    {"name": "HB11", "type": "hc", "charge": 0.0603},
                    {"name": "HB12", "type": "hc", "charge": 0.0603},
                    {"name": "HB13", "type": "hc", "charge": 0.0603},
                    {"name": "CB2", "type": "c3", "charge": -0.0240},
                    {"name": "HB21", "type": "hc", "charge": 0.0360},
                    {"name": "HB22", "type": "hc", "charge": 0.0360},
                    {"name": "CG", "type": "c3", "charge": -0.0720},
                    {"name": "HG1", "type": "hc", "charge": 0.0360},
                    {"name": "HG2", "type": "hc", "charge": 0.0360},
                    {"name": "CD", "type": "c3", "charge": -0.0720},
                    {"name": "HD1", "type": "hc", "charge": 0.0360},
                    {"name": "HD2", "type": "hc", "charge": 0.0360},
                    {"name": "CE1", "type": "c3", "charge": -0.0720},
                    {"name": "HE11", "type": "hc", "charge": 0.0360},
                    {"name": "HE12", "type": "hc", "charge": 0.0360},
                    {"name": "CZ", "type": "c3", "charge": -0.0720},
                    {"name": "HZ1", "type": "hc", "charge": 0.0360},
                    {"name": "HZ2", "type": "hc", "charge": 0.0360},
                    {"name": "CH", "type": "c3", "charge": -0.0540},
                    {"name": "HH1", "type": "hc", "charge": 0.0410},
                    {"name": "HH2", "type": "hc", "charge": 0.0410},
                    {"name": "CI", "type": "c2", "charge": -0.1180},
                    {"name": "HI", "type": "ha", "charge": 0.1200},
                ],
            },
        },
    },
    "DCA_CYS2": {
        "bundle_id": "DCA_CYS2",
        "modality": "dichloroacetone_stapled_cyclic",
        "description": "1,3-Dichloroacetone bis-thioether cysteine staple Cys-S-CH2-C(=O)-CH2-S-Cys.",
        "literature_reference": "Assem et al., Angew. Chem. Int. Ed. 2015",
        "backbone_forcefield": "ff14SB",
        "crosslink_forcefield": "gaff2_provisional",
        "review_status": "provisional_literature_ff14sb_gaff2_requires_qm_resp_review",
        "approved": False,
        "required_smarts": [
            {"name": "dca_ketone_bis_thioether", "smarts": "[SX2]-[CH2]-[CX3](=[OX1])-[CH2]-[SX2]"},
        ],
        "monitored_bond_smarts": [
            {"name": "thioether_c_s", "smarts": "[CH2]-[SX2]", "min_angstrom": 1.73, "max_angstrom": 1.92, "equilibrium_angstrom": 1.818},
            {"name": "ketone_c_o", "smarts": "[SX2]-[CH2]-[CX3](=[OX1])-[CH2]-[SX2]", "atom_pair": (2, 3), "min_angstrom": 1.16, "max_angstrom": 1.28, "equilibrium_angstrom": 1.218},
        ],
        "geometry_bounds": {
            "ca_ca_target_angstrom": [5.0, 9.0],
            "min_nonbonded_angstrom": 1.85,
            "max_covalent_bond_angstrom": 2.35,
            "min_covalent_bond_angstrom": 0.90,
        },
        "amber_frcmod": {
            "remark": "Provisional ff14SB/GAFF2 1,3-dichloroacetone Cys-S-CH2-CO-CH2-S-Cys staple parameters",
            "mass": [
                ("ss", 32.06, 2.900, "thioether sulfur"),
                ("c", 12.01, 0.360, "ketone carbonyl carbon"),
                ("o", 16.00, 0.434, "ketone carbonyl oxygen"),
                ("c3", 12.01, 0.360, "alpha-ketothioether methylene"),
                ("h1", 1.008, 0.135, "alpha-sulfur/carbonyl hydrogen"),
            ],
            "bond": [
                ("ss-c3", 237.0, 1.818, "Cys SG to DCA methylene C-S"),
                ("c-c3", 328.0, 1.515, "ketone C(=O)-CH2 bond"),
                ("c-o", 648.0, 1.218, "acetone ketone C=O bond"),
            ],
            "angle": [
                ("c3-ss-c3", 62.0, 99.8, "thioether C-S-C angle"),
                ("ss-c3-c", 66.5, 113.2, "S-CH2-C(=O) angle"),
                ("c3-c-c3", 63.8, 116.5, "CH2-C(=O)-CH2 ketone angle"),
                ("c3-c-o", 68.0, 121.7, "CH2-C=O angle"),
            ],
            "dihe": [
                ("c3-ss-c3-c", 1, 0.33, 0.0, 3.0, "thioether C-S rotation"),
                ("ss-c3-c-o", 2, 0.45, 180.0, 2.0, "S-CH2-C=O planar preference"),
            ],
            "improper": [
                ("c3-c3-c-o", 10.5, 180.0, 2.0, "ketone carbonyl planarity"),
            ],
        },
        "residue_templates": {
            "DCA": {
                "formal_charge": 0,
                "description": "1,3-Bis(methylene)acetone crosslinker core -CH2-C(=O)-CH2- bridging two CYD SG atoms",
                "atoms": [
                    {"name": "C1", "type": "c3", "charge": -0.1400},
                    {"name": "H11", "type": "h1", "charge": 0.1150},
                    {"name": "H12", "type": "h1", "charge": 0.1150},
                    {"name": "C2", "type": "c", "charge": 0.3400},
                    {"name": "O2", "type": "o", "charge": -0.5200},
                    {"name": "C3", "type": "c3", "charge": -0.1400},
                    {"name": "H31", "type": "h1", "charge": 0.1150},
                    {"name": "H32", "type": "h1", "charge": 0.1150},
                ],
            },
        },
    },
    "BTA_CYS2": {
        "bundle_id": "BTA_CYS2",
        "modality": "thioacetal_stapled_cyclic",
        "description": "Methylene bis-thioacetal Cys-S-CH2-S-Cys reduction-resistant disulfide mimetic.",
        "literature_reference": "Kourra & Cramer, Chem. Sci. 2016",
        "backbone_forcefield": "ff14SB",
        "crosslink_forcefield": "gaff2_provisional",
        "review_status": "provisional_literature_ff14sb_gaff2_requires_qm_resp_review",
        "approved": False,
        "required_smarts": [
            {"name": "methylene_bis_thioacetal", "smarts": "[CX4H2]-[SX2]-[CH2]-[SX2]-[CX4H2]"},
        ],
        "monitored_bond_smarts": [
            {"name": "thioacetal_c_s", "smarts": "[SX2]-[CH2]-[SX2]", "atom_pair": (0, 1), "min_angstrom": 1.73, "max_angstrom": 1.92, "equilibrium_angstrom": 1.815},
        ],
        "geometry_bounds": {
            "ca_ca_target_angstrom": [4.2, 6.8],
            "min_nonbonded_angstrom": 1.85,
            "max_covalent_bond_angstrom": 2.35,
            "min_covalent_bond_angstrom": 0.90,
        },
        "amber_frcmod": {
            "remark": "Provisional ff14SB/GAFF2 methylene bis-thioacetal (Cys-S-CH2-S-Cys) parameters",
            "mass": [
                ("ss", 32.06, 2.900, "thioacetal sulfur"),
                ("c3", 12.01, 0.360, "acetal methylene carbon"),
                ("h2", 1.008, 0.135, "acetal methylene hydrogen (2 heteroatoms)"),
            ],
            "bond": [
                ("ss-c3", 238.5, 1.815, "thioacetal S-CH2 bond"),
            ],
            "angle": [
                ("ss-c3-ss", 71.0, 112.5, "anomeric S-CH2-S thioacetal angle"),
                ("c3-ss-c3", 62.5, 100.4, "CB-SG-CH2 angle"),
            ],
            "dihe": [
                ("c3-ss-c3-ss", 1, 0.85, 0.0, 3.0, "thioacetal anomeric gauche effect"),
                ("c3-ss-c3-ss", 2, 0.55, 180.0, 2.0, "thioacetal 2-fold barrier"),
            ],
            "improper": [],
        },
        "residue_templates": {
            "BTA": {
                "formal_charge": 0,
                "description": "Methylene thioacetal bridge -CH2- linking two CYB SG atoms",
                "atoms": [
                    {"name": "CM", "type": "c3", "charge": -0.2600},
                    {"name": "HM1", "type": "h2", "charge": 0.1300},
                    {"name": "HM2", "type": "h2", "charge": 0.1300},
                ],
            },
        },
    },
    "HFB_CYS2": {
        "bundle_id": "HFB_CYS2",
        "modality": "perfluoroaryl_stapled_cyclic",
        "description": "Hexafluorobenzene 1,4-bis(cysteinyl)-tetrafluorobenzene perfluoroaryl staple.",
        "literature_reference": "Spokoyny et al., JACS 2013",
        "backbone_forcefield": "ff14SB",
        "crosslink_forcefield": "gaff2_provisional",
        "review_status": "provisional_literature_ff14sb_gaff2_requires_qm_resp_review",
        "approved": False,
        "required_smarts": [
            {"name": "para_tetrafluoroaryl_bis_thioether", "smarts": "[SX2]-c1c(F)c(F)c(-[SX2])c(F)c1F"},
        ],
        "monitored_bond_smarts": [
            {"name": "aryl_c_s", "smarts": "[SX2]-c1ccccc1", "atom_pair": (0, 1), "min_angstrom": 1.68, "max_angstrom": 1.88, "equilibrium_angstrom": 1.775},
            {"name": "aryl_c_f", "smarts": "c-F", "min_angstrom": 1.28, "max_angstrom": 1.42, "equilibrium_angstrom": 1.345},
        ],
        "geometry_bounds": {
            "ca_ca_target_angstrom": [7.5, 11.5],
            "min_nonbonded_angstrom": 1.85,
            "max_covalent_bond_angstrom": 2.35,
            "min_covalent_bond_angstrom": 0.90,
        },
        "amber_frcmod": {
            "remark": "Provisional ff14SB/GAFF2 1,4-tetrafluorobenzene perfluoroaryl Cys staple parameters",
            "mass": [
                ("ca", 12.01, 0.360, "perfluoroaryl aromatic carbon"),
                ("f", 19.00, 0.320, "aryl fluorine"),
                ("ss", 32.06, 2.900, "aryl-thioether sulfur"),
            ],
            "bond": [
                ("ca-ss", 275.0, 1.775, "perfluoroaryl C_ar-S bond"),
                ("ca-f", 363.8, 1.345, "perfluoroaryl C_ar-F bond"),
                ("ca-ca", 478.4, 1.390, "tetrafluorobenzene ring C-C"),
            ],
            "angle": [
                ("c3-ss-ca", 63.0, 102.5, "Cys CB-SG-C_ar angle"),
                ("ca-ca-ss", 65.5, 120.0, "aryl C-C-S angle"),
                ("ca-ca-f", 68.5, 120.0, "aryl C-C-F angle"),
            ],
            "dihe": [
                ("ca-ca-ss-c3", 2, 1.15, 180.0, 2.0, "aryl-S conjugation torsion"),
            ],
            "improper": [
                ("ca-ca-ca-f", 1.1, 180.0, 2.0, "aryl F planarity"),
                ("ca-ca-ca-ss", 1.1, 180.0, 2.0, "aryl S planarity"),
            ],
        },
        "residue_templates": {
            "HFB": {
                "formal_charge": 0,
                "description": "1,4-Tetrafluorophenylene core bridging two Cys SG atoms",
                "atoms": [
                    {"name": "C1", "type": "ca", "charge": 0.0400},
                    {"name": "C2", "type": "ca", "charge": 0.1400},
                    {"name": "F2", "type": "f", "charge": -0.1600},
                    {"name": "C3", "type": "ca", "charge": 0.1400},
                    {"name": "F3", "type": "f", "charge": -0.1600},
                    {"name": "C4", "type": "ca", "charge": 0.0400},
                    {"name": "C5", "type": "ca", "charge": 0.1400},
                    {"name": "F5", "type": "f", "charge": -0.1600},
                    {"name": "C6", "type": "ca", "charge": 0.1400},
                    {"name": "F6", "type": "f", "charge": -0.1600},
                ],
            },
        },
    },
    "DFB_CYS2": {
        "bundle_id": "DFB_CYS2",
        "modality": "perfluoroaryl_stapled_cyclic",
        "description": "Decafluorobiphenyl 4,4'-bis(cysteinyl)-octafluorobiphenyl long-span perfluoroaryl staple.",
        "literature_reference": "Zhang et al., Angew. Chem. Int. Ed. 2013",
        "backbone_forcefield": "ff14SB",
        "crosslink_forcefield": "gaff2_provisional",
        "review_status": "provisional_literature_ff14sb_gaff2_requires_qm_resp_review",
        "approved": False,
        "required_smarts": [
            {"name": "octafluorobiphenyl_bis_thioether", "smarts": "[SX2]-c1c(F)c(F)c(-c2c(F)c(F)c(-[SX2])c(F)c2F)c(F)c1F"},
        ],
        "monitored_bond_smarts": [
            {"name": "aryl_c_s", "smarts": "[SX2]-c1ccccc1", "atom_pair": (0, 1), "min_angstrom": 1.68, "max_angstrom": 1.88, "equilibrium_angstrom": 1.775},
            {"name": "aryl_c_f", "smarts": "c-F", "min_angstrom": 1.28, "max_angstrom": 1.42, "equilibrium_angstrom": 1.345},
            {"name": "biphenyl_bridge_cc", "smarts": "[c;r6](-[c;r6](:c(F)):c(F))(:c(F)):c(F)", "atom_pair": (0, 1), "min_angstrom": 1.42, "max_angstrom": 1.56, "equilibrium_angstrom": 1.487},
        ],
        "geometry_bounds": {
            "ca_ca_target_angstrom": [10.0, 15.5],
            "min_nonbonded_angstrom": 1.85,
            "max_covalent_bond_angstrom": 2.35,
            "min_covalent_bond_angstrom": 0.90,
        },
        "amber_frcmod": {
            "remark": "Provisional ff14SB/GAFF2 4,4'-octafluorobiphenyl perfluoroaryl Cys staple parameters",
            "mass": [
                ("ca", 12.01, 0.360, "perfluorobiphenyl aromatic carbon"),
                ("f", 19.00, 0.320, "aryl fluorine"),
                ("ss", 32.06, 2.900, "aryl-thioether sulfur"),
            ],
            "bond": [
                ("ca-ss", 275.0, 1.775, "perfluoroaryl C_ar-S bond"),
                ("ca-f", 363.8, 1.345, "perfluoroaryl C_ar-F bond"),
                ("ca-ca", 478.4, 1.390, "biphenyl aromatic C-C"),
            ],
            "angle": [
                ("c3-ss-ca", 63.0, 102.5, "Cys CB-SG-C_ar angle"),
                ("ca-ca-ca", 67.2, 120.0, "biphenyl ring/bridge angle"),
                ("ca-ca-f", 68.5, 120.0, "aryl C-C-F angle"),
            ],
            "dihe": [
                ("ca-ca-ca-ca", 4, 2.20, 180.0, 2.0, "ortho-F hindered biphenyl twist torsion"),
                ("ca-ca-ss-c3", 2, 1.15, 180.0, 2.0, "aryl-S conjugation torsion"),
            ],
            "improper": [
                ("ca-ca-ca-f", 1.1, 180.0, 2.0, "aryl F planarity"),
                ("ca-ca-ca-ss", 1.1, 180.0, 2.0, "aryl S planarity"),
            ],
        },
        "residue_templates": {
            "DFB": {
                "formal_charge": 0,
                "description": "4,4'-Octafluorobiphenyl core bridging two Cys SG atoms",
                "atoms": [
                    {"name": "C1", "type": "ca", "charge": 0.0400},
                    {"name": "C2", "type": "ca", "charge": 0.1450},
                    {"name": "F2", "type": "f", "charge": -0.1650},
                    {"name": "C3", "type": "ca", "charge": 0.1450},
                    {"name": "F3", "type": "f", "charge": -0.1650},
                    {"name": "C4", "type": "ca", "charge": 0.0400},
                    {"name": "C5", "type": "ca", "charge": 0.1450},
                    {"name": "F5", "type": "f", "charge": -0.1650},
                    {"name": "C6", "type": "ca", "charge": 0.1450},
                    {"name": "F6", "type": "f", "charge": -0.1650},
                    {"name": "C1P", "type": "ca", "charge": 0.0400},
                    {"name": "C2P", "type": "ca", "charge": 0.1450},
                    {"name": "F2P", "type": "f", "charge": -0.1650},
                    {"name": "C3P", "type": "ca", "charge": 0.1450},
                    {"name": "F3P", "type": "f", "charge": -0.1650},
                    {"name": "C4P", "type": "ca", "charge": 0.0400},
                    {"name": "C5P", "type": "ca", "charge": 0.1450},
                    {"name": "F5P", "type": "f", "charge": -0.1650},
                    {"name": "C6P", "type": "ca", "charge": 0.1450},
                    {"name": "F6P", "type": "f", "charge": -0.1650},
                ],
            },
        },
    },
    "BETA_BACKBONE": {
        "bundle_id": "BETA_BACKBONE",
        "modality": "beta_amino_acid_backbone",
        "description": "Beta-amino acid backbone (bAla, b3hAla, b3hPhe, b3hLys, b3hGlu) with N-CB-CA-C theta torsion.",
        "literature_reference": "Seebach et al., Chem. Biodivers. 2004; Gellman, Acc. Chem. Res. 1998",
        "backbone_forcefield": "ff14SB",
        "crosslink_forcefield": "ff14SB_beta_provisional",
        "review_status": "provisional_literature_ff14sb_gaff2_requires_qm_resp_review",
        "approved": False,
        "required_smarts": [
            {"name": "beta_peptide_backbone", "smarts": "[NX3,NX4+]-[CX4]-[CX4H2]-[CX3](=[OX1])"},
        ],
        "monitored_bond_smarts": [
            {"name": "beta_ca_cb", "smarts": "[NX3,NX4+]-[CX4]-[CX4H2]-[CX3](=[OX1])", "atom_pair": (1, 2), "min_angstrom": 1.46, "max_angstrom": 1.60, "equilibrium_angstrom": 1.530},
        ],
        "geometry_bounds": {
            "min_nonbonded_angstrom": 1.85,
            "max_covalent_bond_angstrom": 2.35,
            "min_covalent_bond_angstrom": 0.90,
        },
        "amber_frcmod": {
            "remark": "Provisional ff14SB-compatible beta-amino acid N-CB-CA-C theta torsion parameters",
            "mass": [],
            "bond": [
                ("CT-CT", 310.0, 1.526, "beta-backbone CB-CA single bond"),
            ],
            "angle": [
                ("N -CT-CT", 66.0, 110.5, "beta-backbone N-CB-CA angle"),
                ("CT-CT-C ", 63.0, 111.1, "beta-backbone CB-CA-C angle"),
            ],
            "dihe": [
                ("N -CT-CT-C ", 1, 0.80, 180.0, 2.0, "beta-peptide theta backbone torsion"),
                ("N -CT-CT-C ", 1, 0.35, 0.0, 3.0, "beta-peptide theta 3-fold term"),
            ],
            "improper": [
                ("CT-N -C -O ", 10.5, 180.0, 2.0, "amide carbonyl planarity"),
            ],
        },
        "residue_templates": {
            "BAL": {
                "formal_charge": 0,
                "description": "beta-Alanine internal residue -NH-CH2-CH2-C(=O)-",
                "atoms": [
                    {"name": "N", "type": "N", "charge": -0.4157},
                    {"name": "H", "type": "H", "charge": 0.2719},
                    {"name": "CB", "type": "CT", "charge": 0.0320},
                    {"name": "HB1", "type": "H1", "charge": 0.0560},
                    {"name": "HB2", "type": "H1", "charge": 0.0560},
                    {"name": "CA", "type": "CT", "charge": -0.0896},
                    {"name": "HA1", "type": "HC", "charge": 0.0300},
                    {"name": "HA2", "type": "HC", "charge": 0.0300},
                    {"name": "C", "type": "C", "charge": 0.5973},
                    {"name": "O", "type": "O", "charge": -0.5679},
                ],
            },
        },
    },
    "PEPTOID_BACKBONE": {
        "bundle_id": "PEPTOID_BACKBONE",
        "modality": "peptoid_backbone",
        "description": "N-substituted glycine peptoid backbone (Sar, Nphe, Nleu, Nlys, Nglu, Nspe) with cis/trans tertiary-amide omega profile.",
        "literature_reference": "Mirijanian et al., J. Comput. Chem. 2014 (MFTOID); Weiser & Santini, J. Comput. Chem. 2019",
        "backbone_forcefield": "ff14SB",
        "crosslink_forcefield": "mftoid_gaff2_provisional",
        "review_status": "provisional_literature_ff14sb_gaff2_requires_qm_resp_review",
        "approved": False,
        "required_smarts": [
            {"name": "peptoid_tertiary_amide_glycine", "smarts": "[NX3,NX4+;!$(N=*)](-[#6])-[CH2]-[CX3](=[OX1])"},
        ],
        "monitored_bond_smarts": [
            {"name": "peptoid_n_sub_c", "smarts": "[NX3,NX4+](-[CX4])-[CH2]-[CX3](=[OX1])", "atom_pair": (0, 1), "min_angstrom": 1.38, "max_angstrom": 1.54, "equilibrium_angstrom": 1.460},
            {"name": "peptoid_n_ca", "smarts": "[NX3,NX4+](-[CX4])-[CH2]-[CX3](=[OX1])", "atom_pair": (0, 2), "min_angstrom": 1.38, "max_angstrom": 1.54, "equilibrium_angstrom": 1.455},
        ],
        "geometry_bounds": {
            "allow_cis_tertiary_amide": True,
            "min_nonbonded_angstrom": 1.85,
            "max_covalent_bond_angstrom": 2.35,
            "min_covalent_bond_angstrom": 0.90,
        },
        "amber_frcmod": {
            "remark": "Provisional ff14SB/MFTOID peptoid tertiary-amide backbone parameters (cis/trans omega calibrated)",
            "mass": [],
            "bond": [
                ("N -CT", 337.0, 1.455, "peptoid tertiary N-CA and N-C_sidechain bond"),
            ],
            "angle": [
                ("C -N -CT", 50.0, 121.0, "peptoid C(=O)-N-CA / C(=O)-N-R angle"),
                ("CT-N -CT", 50.0, 117.5, "peptoid CA-N-R tertiary amide angle"),
            ],
            "dihe": [
                ("CT-C -N -CT", 2, 1.85, 180.0, 2.0, "peptoid tertiary amide omega cis/trans barrier"),
                ("O -C -N -CT", 2, 2.20, 180.0, 2.0, "peptoid carbonyl-N planarity"),
            ],
            "improper": [
                ("C -CT-N -CT", 1.1, 180.0, 2.0, "tertiary amide nitrogen planarity"),
            ],
        },
        "residue_templates": {
            "SAR": {
                "formal_charge": 0,
                "description": "Sarcosine (N-methylglycine) internal peptoid residue -N(CH3)-CH2-C(=O)-",
                "atoms": [
                    {"name": "N", "type": "N", "charge": -0.2548},
                    {"name": "CN", "type": "CT", "charge": -0.1420},
                    {"name": "HN1", "type": "H1", "charge": 0.0880},
                    {"name": "HN2", "type": "H1", "charge": 0.0880},
                    {"name": "HN3", "type": "H1", "charge": 0.0880},
                    {"name": "CA", "type": "CT", "charge": -0.0286},
                    {"name": "HA1", "type": "H1", "charge": 0.0660},
                    {"name": "HA2", "type": "H1", "charge": 0.0660},
                    {"name": "C", "type": "C", "charge": 0.5973},
                    {"name": "O", "type": "O", "charge": -0.5679},
                ],
            },
        },
    },
}


def list_parameter_bundles() -> dict[str, Any]:
    """List all registered non-canonical crosslinker & backbone parameter bundles."""
    return {
        "schema_version": SCHEMA_VERSION,
        "bundle_count": len(CROSSLINKER_PARAMETER_BUNDLES),
        "bundles": [
            {
                "bundle_id": bid,
                "modality": b["modality"],
                "description": b["description"],
                "backbone_forcefield": b["backbone_forcefield"],
                "crosslink_forcefield": b["crosslink_forcefield"],
                "review_status": b["review_status"],
                "approved": b["approved"],
                "residue_templates": sorted(b["residue_templates"]),
            }
            for bid, b in CROSSLINKER_PARAMETER_BUNDLES.items()
        ],
    }


def get_parameter_bundle(bundle_id: str) -> dict[str, Any]:
    """Return a deep copy of a registered parameter bundle or fail closed."""
    key = bundle_id.strip().upper()
    if key not in CROSSLINKER_PARAMETER_BUNDLES:
        raise ValueError(
            f"Unknown parameter bundle {bundle_id!r}. Registered: {sorted(CROSSLINKER_PARAMETER_BUNDLES)}"
        )
    return json.loads(json.dumps(CROSSLINKER_PARAMETER_BUNDLES[key]))


def infer_parameter_bundles_for_peptide(compiled: CompiledPeptide) -> list[str]:
    """Determine which Bounty #3 parameter bundles apply to a compiled peptide topology."""
    selected: list[str] = []
    comp_ids = {str(c.get("component_id", "")).upper() for c in compiled.chemical_spec.get("components", [])}
    if "DCA" in comp_ids:
        selected.append("DCA_CYS2")
    if "BTA" in comp_ids:
        selected.append("BTA_CYS2")
    if "HFB" in comp_ids:
        selected.append("HFB_CYS2")
    if "DFB" in comp_ids:
        selected.append("DFB_CYS2")

    for conn in compiled.chemical_spec.get("connections", []):
        cid = str(conn.get("connection_id", ""))
        if cid.startswith("rcm_olefin_"):
            bridge_c = int(conn.get("bridge_carbons", 8))
            bid = "RCM_R8_S5" if bridge_c >= 11 else "RCM_S5_S5"
            if bid not in selected:
                selected.append(bid)

    if any(m.nnaa_code in BETA_AA_MONOMERS for m in compiled.monomers):
        selected.append("BETA_BACKBONE")
    if any(m.nnaa_code in PEPTOID_MONOMERS for m in compiled.monomers):
        selected.append("PEPTOID_BACKBONE")
    return selected


def audit_bundle_charge_conservation(bundle_id: str, *, tol: float = 1e-4) -> dict[str, Any]:
    """Verify every residue template in a parameter bundle sums to its exact formal integer charge."""
    bundle = get_parameter_bundle(bundle_id)
    results: dict[str, Any] = {}
    all_ok = True
    for res_name, tpl in bundle["residue_templates"].items():
        q_sum = sum(float(a["charge"]) for a in tpl["atoms"])
        q_expected = float(tpl["formal_charge"])
        residual = abs(q_sum - q_expected)
        ok = residual <= tol
        if not ok:
            all_ok = False
        results[res_name] = {
            "atom_count": len(tpl["atoms"]),
            "expected_formal_charge": q_expected,
            "partial_charge_sum": round(q_sum, 6),
            "abs_residual_e": round(residual, 6),
            "passed": ok,
        }
    return {
        "bundle_id": bundle["bundle_id"],
        "tolerance_e": tol,
        "passed": all_ok,
        "residues": results,
    }


def render_amber_frcmod(bundle_id: str) -> str:
    """Render an AMBER-formatted `.frcmod` parameter file for the specified bundle."""
    bundle = get_parameter_bundle(bundle_id)
    spec = bundle["amber_frcmod"]
    lines: list[str] = [spec["remark"], "MASS"]
    for atype, mass, pol, note in spec.get("mass", []):
        lines.append(f"{atype:<2s} {mass:8.3f} {pol:8.3f}   # {note}")
    lines.append("")
    lines.append("BOND")
    for pair, k, r0, note in spec.get("bond", []):
        lines.append(f"{pair:<5s} {k:7.2f} {r0:7.3f}   # {note}")
    lines.append("")
    lines.append("ANGLE")
    for triple, k, th0, note in spec.get("angle", []):
        lines.append(f"{triple:<8s} {k:7.2f} {th0:7.2f}   # {note}")
    lines.append("")
    lines.append("DIHE")
    for quad, idivf, pk, phase, pn, note in spec.get("dihe", []):
        lines.append(f"{quad:<11s} {idivf:2d} {pk:7.3f} {phase:7.2f} {pn:5.1f}   # {note}")
    lines.append("")
    lines.append("IMPROPER")
    for quad, pk, phase, pn, note in spec.get("improper", []):
        lines.append(f"{quad:<11s} {pk:7.3f} {phase:7.2f} {pn:5.1f}   # {note}")
    lines.append("")
    lines.append("NONBON")
    lines.append("")
    return "\n".join(lines)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def export_amber_parameter_bundle(bundle_id: str, output_dir: str | Path) -> dict[str, Any]:
    """Write auditable `.frcmod`, charge-checked residue JSON, and SHA-256 `source_manifest.yaml`."""
    import yaml
    bundle = get_parameter_bundle(bundle_id)
    charge_audit = audit_bundle_charge_conservation(bundle_id)
    if not charge_audit["passed"]:
        raise ValueError(f"Bundle {bundle_id} failed formal charge conservation audit: {charge_audit}")

    out_p = Path(output_dir).expanduser().resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    stem = bundle["bundle_id"].lower()

    frcmod_path = out_p / f"{stem}.frcmod"
    frcmod_text = render_amber_frcmod(bundle_id)
    frcmod_path.write_text(frcmod_text, encoding="utf-8")

    charges_path = out_p / f"{stem}_residue_charges.json"
    charges_payload = {
        "schema_version": SCHEMA_VERSION,
        "bundle_id": bundle["bundle_id"],
        "backbone_forcefield": bundle["backbone_forcefield"],
        "crosslink_forcefield": bundle["crosslink_forcefield"],
        "review_status": bundle["review_status"],
        "approved": False,
        "charge_conservation_audit": charge_audit,
        "residue_templates": bundle["residue_templates"],
    }
    charges_bytes = (json.dumps(charges_payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    charges_path.write_bytes(charges_bytes)

    manifest_path = out_p / "source_manifest.yaml"
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "bundle_id": bundle["bundle_id"],
        "modality": bundle["modality"],
        "literature_reference": bundle["literature_reference"],
        "backbone_forcefield": bundle["backbone_forcefield"],
        "crosslink_forcefield": bundle["crosslink_forcefield"],
        "review_status": bundle["review_status"],
        "approved": False,
        "artifacts": {
            "frcmod": {"file": frcmod_path.name, "sha256": _sha256_bytes(frcmod_text.encode("utf-8"))},
            "residue_charges": {"file": charges_path.name, "sha256": _sha256_bytes(charges_bytes)},
        },
        "charge_conservation_passed": True,
    }
    manifest_text = yaml.safe_dump(manifest, sort_keys=False)
    manifest_path.write_text(manifest_text, encoding="utf-8")

    return {
        "status": "ok",
        "bundle_id": bundle["bundle_id"],
        "approved": False,
        "frcmod_path": str(frcmod_path),
        "residue_charges_path": str(charges_path),
        "source_manifest_path": str(manifest_path),
        "frcmod_sha256": manifest["artifacts"]["frcmod"]["sha256"],
        "residue_charges_sha256": manifest["artifacts"]["residue_charges"]["sha256"],
        "charge_audit": charge_audit,
    }


def _dist3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def verify_crosslinked_3d_geometry(
    notation_or_compiled: str | CompiledPeptide,
    *,
    pH: float = 7.4,
    seed: int = 42,
    num_confs: int = 4,
    max_iters: int = 400,
) -> dict[str, Any]:
    """Verify SMARTS topology, 3D ETKDGv3+MMFF94s conformer geometry, bond lengths & clash bounds."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    comp = (
        notation_or_compiled
        if isinstance(notation_or_compiled, CompiledPeptide)
        else parse_notation(notation_or_compiled, pH=pH, verify_rdkit=True)
    )
    if not comp.isomeric_smiles:
        raise ValueError("Compiled peptide is missing RDKit isomeric_smiles; compile with verify_rdkit=True.")

    mol = Chem.MolFromSmiles(comp.isomeric_smiles)
    if mol is None:
        raise ValueError("Failed to reconstruct RDKit Mol from compiled isomeric_smiles.")

    bundle_ids = infer_parameter_bundles_for_peptide(comp)
    smarts_checks: list[dict[str, Any]] = []
    failures: list[str] = []

    for bid in bundle_ids:
        b = CROSSLINKER_PARAMETER_BUNDLES[bid]
        for rule in b.get("required_smarts", []):
            pat = Chem.MolFromSmarts(rule["smarts"])
            if pat is None:
                raise ValueError(f"Invalid bundle SMARTS in {bid}: {rule['smarts']}")
            matches = mol.GetSubstructMatches(pat)
            ok = len(matches) > 0
            smarts_checks.append(
                {"bundle_id": bid, "name": rule["name"], "smarts": rule["smarts"], "match_count": len(matches), "passed": ok}
            )
            if not ok:
                failures.append(f"missing_required_smarts:{bid}:{rule['name']}")

    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.useMacrocycleTorsions = True
    params.useRandomCoords = True
    params.maxIterations = 500
    cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=max(1, int(num_confs)), params=params))
    if not cids:
        raise ValueError(f"ETKDGv3 3D conformer embedding failed for {comp.canonical_biln}")

    best_cid = cids[0]
    best_energy = float("inf")
    ff_used = "MMFF94s"
    mmff_props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
    for cid in cids:
        if mmff_props is not None:
            ff = AllChem.MMFFGetMoleculeForceField(mol_h, mmff_props, confId=cid)
            if ff is not None:
                ff.Minimize(maxIts=int(max_iters))
                e_val = float(ff.CalcEnergy())
                if math.isfinite(e_val) and e_val < best_energy:
                    best_energy = e_val
                    best_cid = cid
                continue
        ff_used = "UFF"
        uff = AllChem.UFFGetMoleculeForceField(mol_h, confId=cid)
        if uff is not None:
            uff.Minimize(maxIts=int(max_iters))
            e_val = float(uff.CalcEnergy())
            if math.isfinite(e_val) and e_val < best_energy:
                best_energy = e_val
                best_cid = cid

    conf = mol_h.GetConformer(best_cid)
    heavy_indices = [a.GetIdx() for a in mol_h.GetAtoms() if a.GetAtomicNum() > 1]
    coords: dict[int, tuple[float, float, float]] = {}
    for idx in heavy_indices:
        p = conf.GetAtomPosition(idx)
        coords[idx] = (float(p.x), float(p.y), float(p.z))

    # Global covalent bond-length and 1-4+ steric clash check
    bonded_12_13: set[tuple[int, int]] = set()
    min_bond = 999.0
    max_bond = 0.0
    for bond in mol_h.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i in coords and j in coords:
            d = _dist3(coords[i], coords[j])
            min_bond = min(min_bond, d)
            max_bond = max(max_bond, d)
            bonded_12_13.add((min(i, j), max(i, j)))
            if d < 0.90 or d > 2.35:
                failures.append(f"covalent_bond_out_of_range:{i}-{j}:{d:.3f}A")

    for atom in mol_h.GetAtoms():
        if atom.GetAtomicNum() <= 1:
            continue
        nbrs = [nb.GetIdx() for nb in atom.GetNeighbors() if nb.GetAtomicNum() > 1]
        for a_i in range(len(nbrs)):
            for b_i in range(a_i + 1, len(nbrs)):
                bonded_12_13.add((min(nbrs[a_i], nbrs[b_i]), max(nbrs[a_i], nbrs[b_i])))

    min_nonbonded = 999.0
    for a_i in range(len(heavy_indices)):
        u = heavy_indices[a_i]
        for b_i in range(a_i + 1, len(heavy_indices)):
            v = heavy_indices[b_i]
            if (min(u, v), max(u, v)) in bonded_12_13:
                continue
            d = _dist3(coords[u], coords[v])
            min_nonbonded = min(min_nonbonded, d)
    if min_nonbonded < 1.85:
        failures.append(f"internal_steric_clash:{min_nonbonded:.3f}A<1.85A")

    # Crosslinker-specific monitored bond length measurements
    monitored_bonds: list[dict[str, Any]] = []
    for bid in bundle_ids:
        b = CROSSLINKER_PARAMETER_BUNDLES[bid]
        for bspec in b.get("monitored_bond_smarts", []):
            pat = Chem.MolFromSmarts(bspec["smarts"])
            if pat is None:
                continue
            matches = mol_h.GetSubstructMatches(pat, uniquify=False)
            a_i, a_j = bspec.get("atom_pair", (0, 1))
            seen_pairs: set[tuple[int, int]] = set()
            lengths: list[float] = []
            for m in matches:
                u, v = m[a_i], m[a_j]
                pair = (min(u, v), max(u, v))
                if pair in seen_pairs or u not in coords or v not in coords:
                    continue
                seen_pairs.add(pair)
                lengths.append(round(_dist3(coords[u], coords[v]), 4))
            lo_lim = float(bspec["min_angstrom"])
            hi_lim = float(bspec["max_angstrom"])
            ok = bool(lengths) and all(lo_lim <= lv <= hi_lim for lv in lengths)
            monitored_bonds.append(
                {
                    "bundle_id": bid,
                    "name": bspec["name"],
                    "measured_angstrom": lengths,
                    "allowed_range_angstrom": [lo_lim, hi_lim],
                    "equilibrium_angstrom": bspec.get("equilibrium_angstrom"),
                    "passed": ok,
                }
            )
            if not ok:
                failures.append(f"monitored_bond_violation:{bid}:{bspec['name']}:{lengths}")

    ring_sizes = sorted(len(r) for r in mol.GetRingInfo().AtomRings())
    macro_rings = [r for r in ring_sizes if r >= 12]
    e_per_heavy = round(best_energy / max(1, len(heavy_indices)), 4) if math.isfinite(best_energy) else None

    return {
        "status": "ok" if not failures else "failed",
        "passed": not failures,
        "canonical_biln": comp.canonical_biln,
        "topology_class": comp.topology_class,
        "inferred_parameter_bundles": bundle_ids,
        "forcefield": ff_used,
        "best_conformer_id": int(best_cid),
        "conformers_embedded": len(cids),
        "heavy_atom_count": len(heavy_indices),
        "energy_kcal_mol": round(best_energy, 3) if math.isfinite(best_energy) else None,
        "energy_per_heavy_atom_kcal_mol": e_per_heavy,
        "min_covalent_bond_angstrom": round(min_bond, 4),
        "max_covalent_bond_angstrom": round(max_bond, 4),
        "min_nonbonded_heavy_angstrom": round(min_nonbonded, 4),
        "macrocycle_ring_sizes": macro_rings,
        "smarts_checks": smarts_checks,
        "monitored_bonds": monitored_bonds,
        "failures": failures,
        "conformer_mol_block": Chem.MolToMolBlock(mol_h, confId=best_cid),
    }


__all__ = [
    "CROSSLINKER_PARAMETER_BUNDLES",
    "audit_bundle_charge_conservation",
    "export_amber_parameter_bundle",
    "get_parameter_bundle",
    "infer_parameter_bundles_for_peptide",
    "list_parameter_bundles",
    "render_amber_frcmod",
    "verify_crosslinked_3d_geometry",
]
