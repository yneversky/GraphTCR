from pathlib import Path


def test_scripts_exist():
    root = Path(__file__).resolve().parents[1]
    assert (root / "scripts" / "train_victim.py").exists()
    assert (root / "scripts" / "train_rectifier.py").exists()
    assert (root / "scripts" / "evaluate.py").exists()


def test_package_imports():
    import graphtcr  # noqa: F401
