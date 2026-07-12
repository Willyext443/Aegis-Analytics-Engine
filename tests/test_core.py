from fusion_engine import severity, fuse
from data_utils import load_data

def test_severity():
    assert severity(0.9) == "Critical"
    assert severity(0.7) == "High"
    assert severity(0.4) == "Medium"
    assert severity(0.1) == "Normal"

def test_fusion():
    score, level = fuse(True, True, 0.9, 0.9)
    assert score > 0.8
    assert level in {"High", "Critical"}

def test_data_exists():
    assert not load_data("CSE-CIC-IDS2018", "network").empty
