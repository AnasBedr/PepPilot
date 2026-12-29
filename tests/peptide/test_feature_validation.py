import pytest
from peppilot.jobs.feature_validation import uncertain_feature_coordinates, validate_feature_delivery

SOURCE = """ID   TEST_HUMAN              Reviewed;         4 AA.
AC   P00001;
FT   CHAIN           2..?
FT                   /note="Processed chain"
SQ   SEQUENCE   4 AA;  100 MW;  0000000000000000 CRC64;
     AAAA
//
"""
TABLE = "type,start,end,annotation\nCHAIN,2,2,Processed chain\n"


def test_uncertain_endpoint_cannot_become_exact():
    assert uncertain_feature_coordinates(SOURCE, TABLE)[0] is True
    assert uncertain_feature_coordinates(SOURCE, TABLE.replace("2,2,", "2,?,"))[0] is False
    assert uncertain_feature_coordinates(SOURCE.replace("2..?", "<2..4"), TABLE)[0] is True
    assert uncertain_feature_coordinates(SOURCE.replace("2..?", "2..4"), TABLE)[0] is None


def test_unmatched_or_unparseable_material_never_confirms_violation():
    assert uncertain_feature_coordinates(SOURCE, TABLE.replace("Processed chain", "Different chain"))[0] is None
    assert uncertain_feature_coordinates("not Swiss-Prot", TABLE)[0] is None
    assert uncertain_feature_coordinates(SOURCE, "unsupported,columns\n1,2")[0] is None


def test_feature_delivery_rejects_collapsed_uncertain_endpoints():
    with pytest.raises(ValueError, match="non-exact source end"):
        validate_feature_delivery({"source.txt": SOURCE}, {"regions.csv": TABLE})
    checks = validate_feature_delivery({"source.txt": SOURCE}, {"regions.csv": TABLE.replace("2,2,", "2,?,")})
    assert checks[0]["passed"] is True
