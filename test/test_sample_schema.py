import pytest

from omicsprism.sample_schema import parse_sample_name


def test_parse_sample_name_valid_examples():
    hs = parse_sample_name("HS04_R1")
    assert hs.variety == "H"
    assert hs.treatment == "S"
    assert hs.time == 4
    assert hs.replicate == 1
    assert hs.environment == "HS"

    jc = parse_sample_name("JC12_R2")
    assert jc.variety == "J"
    assert jc.treatment == "C"
    assert jc.time == 12
    assert jc.replicate == 2
    assert jc.environment == "JC"


def test_parse_sample_name_rejects_invalid_name():
    with pytest.raises(ValueError):
        parse_sample_name("bad_sample")
