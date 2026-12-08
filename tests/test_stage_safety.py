from qamic_repo.cli import main

def test_original_test_execution_is_blocked(tmp_path):
    assert main(["27","--project-root",str(tmp_path)])==2
