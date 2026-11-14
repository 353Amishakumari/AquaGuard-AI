from pathlib import Path

def test_required_project_directories_exist():
    root = Path(__file__).resolve().parents[1]
    assert (root / "configs").is_dir()
    assert (root / "data").is_dir()
    assert (root / "src").is_dir()
    assert (root / "app" / "Home.py").is_file()
