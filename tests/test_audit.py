from pathlib import Path
from qamic_repo.audit import check

def test_packaged_aggregate_evidence():
    root=Path(__file__).resolve().parents[1]
    assert not check(root)
