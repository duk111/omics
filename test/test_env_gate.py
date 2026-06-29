from omicsprism.env_gate import assign_env_type


def test_assign_env_type_common_stable():
    env_type, score, _scores = assign_env_type({"HS": 1, "HC": 1, "JS": 1, "JC": 1})
    assert env_type == "common_stable"
    assert score > 0.9


def test_assign_env_type_salt_specific():
    env_type, _score, _scores = assign_env_type({"HS": 2, "HC": 0.1, "JS": 2, "JC": 0.1})
    assert env_type == "salt_specific"


def test_assign_env_type_tolerant_specific():
    env_type, _score, _scores = assign_env_type({"HS": 3, "HC": 0.1, "JS": 0.1, "JC": 0.0})
    assert env_type == "tolerant_specific"
