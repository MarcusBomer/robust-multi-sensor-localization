from pathlib import Path

from scripts.package_anonymous_repo import build_anonymous_file_manifest


def test_anonymous_manifest_includes_review_files_and_excludes_raw_data(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "module.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "run.py").write_text("print('run')\n", encoding="utf-8")
    (tmp_path / "outputs").mkdir()
    (tmp_path / "outputs" / "result.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "REPRODUCIBILITY.md").write_text("# Repro\n", encoding="utf-8")
    (tmp_path / "00 raw data").mkdir()
    (tmp_path / "00 raw data" / "scan.bin").write_text("raw\n", encoding="utf-8")
    (tmp_path / "outputs" / "dataset").mkdir()
    (tmp_path / "outputs" / "dataset" / "scan.bin").write_text("raw\n", encoding="utf-8")
    (tmp_path / "uzh_tracking_area_run2.bag").write_text("bag\n", encoding="utf-8")

    files = build_anonymous_file_manifest(tmp_path)
    rel = {path.relative_to(tmp_path).as_posix() for path in files}

    assert "src/module.py" in rel
    assert "scripts/run.py" in rel
    assert "outputs/result.json" in rel
    assert "REPRODUCIBILITY.md" in rel
    assert "00 raw data/scan.bin" not in rel
    assert "outputs/dataset/scan.bin" not in rel
    assert "uzh_tracking_area_run2.bag" not in rel
