"""Offline end-to-end tests for fake pipeline execution and L4 vs A100 comparison report generation."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from main.scripts.benchmark import project_cu_per_chapter
from main.scripts.compare_runs import compare_run_dirs


def test_project_cu_per_chapter() -> None:
    # 12 panels taking 120s = 10s/panel -> 650s / 3600 * 4.82 = 0.87 CU
    assert project_cu_per_chapter(120.0, 12, 4.82, chapter_panels=65) == pytest.approx(0.87, abs=0.01)
    assert project_cu_per_chapter(0.0, 0, 4.82) == 0.0


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_fake_e2e_pipeline_and_compare_runs(sample_manga_zip: Path, tmp_path: Path) -> None:
    l4_dir = tmp_path / "l4"
    a100_dir = tmp_path / "a100"
    for run_id, out_dir in [("l4_fake", l4_dir), ("a100_fake", a100_dir)]:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "main.colab_remote_worker",
                "--input",
                str(sample_manga_zip),
                "--work-dir",
                str(out_dir),
                "--run-id",
                run_id,
                "--stages",
                "s1,s2,s3,s4,s5,s6a,s6b,s7,s8",
                "--output-tar",
                str(out_dir / "run_output.tar.gz"),
                "--fake",
            ],
            check=True,
        )
        assert (out_dir / "manifest.json").is_file()
        assert (out_dir / "voice_matrix.html").is_file()
        assert (out_dir / "episode_final.mp4").is_file()
        assert (out_dir / "eval_metrics.json").is_file()

    cmp_dir = tmp_path / "cmp"
    summary = compare_run_dirs(l4_dir, a100_dir, cmp_dir, render_grids=True)
    assert summary.is_file()
    text = summary.read_text(encoding="utf-8")
    assert "Projected CUs / 65-panel Chapter" in text
    assert (cmp_dir / "episode_l4_vs_a100.mp4").is_file()
