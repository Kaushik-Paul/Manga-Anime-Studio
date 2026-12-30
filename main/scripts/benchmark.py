"""Phase 0 CLI benchmark runner: dispatches a manga pack to Colab L4/A100 via ColabBridge.

Usage:
    uv run python -m main.scripts.benchmark --pack manga_testing/benchmark_12 --gpu L4
    uv run python -m main.scripts.benchmark --pack manga_testing/benchmark_12 --gpu A100 \\
        --dialogue-backend wan22_s2v_14b --action-backend wan22_i2v_a14b_lightx2v
    uv run python -m main.scripts.benchmark --pack manga_testing/benchmark_12 --fake --run-id smoke_fake
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path

from main.colab_bridge import ColabBridge
from main.config import load_settings
from main.contracts import load_manifest

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)

OUTPUT_ROOT = Path("output/benchmarks")


def _zip_directory(src_dir: Path, dest_zip: Path) -> Path:
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in sorted(src_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                zf.write(p, arcname=p.name)
    return dest_zip


def project_cu_per_chapter(
    wall_sec: float,
    panels_done: int,
    cu_per_hour: float,
    chapter_panels: int = 65,
    *,
    setup_sec: float = 0.0,
) -> float:
    """Project Compute Units for a full 65-panel chapter separating one-time setup from per-panel inference."""
    if panels_done <= 0 or wall_sec <= 0:
        return 0.0
    fixed = min(max(0.0, setup_sec), wall_sec)
    infer_total = max(0.0, wall_sec - fixed)
    chapter_sec = fixed + (infer_total / float(panels_done)) * chapter_panels
    return round((chapter_sec / 3600.0) * cu_per_hour, 3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pack", type=Path, required=True, help="Folder of test pages or ZIP/CBZ archive.")
    parser.add_argument("--gpu", type=str, default="L4", choices=("L4", "A100", "T4", "G4", "H100"))
    parser.add_argument("--attach-session", type=str, default="", help="Attach to an existing Colab session ID.")
    parser.add_argument(
        "--attach-server",
        action="store_true",
        help="Auto-discover and attach to an active Colab runtime started via Web UI.",
    )
    parser.add_argument("--run-id", type=str, default="")
    parser.add_argument("--stages", type=str, default="s1,s2,s3,s4,s5,s6a,s6b,s7,s8")
    parser.add_argument("--dialogue-backend", type=str, default="echomimic_v3_flash")
    parser.add_argument("--action-backend", type=str, default="wan22_ti2v_5b")
    parser.add_argument("--tts-backend", type=str, default="qwen3_tts_clone")
    parser.add_argument("--vlm-model", type=str, default="qwen25_vl_abliterated")
    parser.add_argument("--resolution-tier", type=str, default="720p", choices=("720p", "480p"))
    parser.add_argument("--ablation-bw", action="store_true")
    parser.add_argument("--allow-fallback", action="store_true", help="Allow A100 -> L4 fallback on capacity error.")
    parser.add_argument("--fake", action="store_true", help="Run offline CPU-only fake pipeline locally.")
    args = parser.parse_args()

    if not args.pack.exists():
        raise SystemExit(f"Benchmark pack not found: {args.pack}")

    cfg = load_settings()
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    run_id = args.run_id or f"{args.gpu.lower()}_{args.dialogue_backend}_{args.action_backend}_{stamp}"
    run_dir = OUTPUT_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    worker_args = [
        "--run-id",
        run_id,
        "--stages",
        args.stages,
        "--dialogue-backend",
        args.dialogue_backend,
        "--action-backend",
        args.action_backend,
        "--tts-backend",
        args.tts_backend,
        "--vlm-model",
        args.vlm_model,
        "--resolution-tier",
        args.resolution_tier,
    ]
    if args.ablation_bw:
        worker_args.append("--ablation-bw")

    if args.fake:
        cmd = [
            sys.executable,
            "-m",
            "main.colab_remote_worker",
            "--input",
            str(args.pack),
            "--work-dir",
            str(run_dir),
            "--output-tar",
            str(run_dir / "run_output.tar.gz"),
            "--fake",
            *worker_args,
        ]
        subprocess.run(cmd, check=True)
    else:
        bridge = ColabBridge(cfg)
        with tempfile.TemporaryDirectory(prefix="bench_pack_") as td:
            if args.pack.is_dir():
                upload_zip = _zip_directory(args.pack, Path(td) / "input_pack.zip")
            else:
                upload_zip = args.pack
            remote_tar = run_dir / "run_output.tar.gz"
            res = bridge.run_detached_worker(
                gpu=args.gpu,  # type: ignore[arg-type]
                worker_args=[
                    "--input",
                    "/content/input_pack.zip",
                    "--work-dir",
                    f"/content/run_work_{run_id}",
                    *worker_args,
                ],
                extra_uploads={upload_zip: "/content/input_pack.zip"},
                fetch_remote_files={"/content/run_output.tar.gz": remote_tar},
                allow_tier_fallback=args.allow_fallback,
                session_prefix="bench",
                attach_session_id=args.attach_session or None,
                attach_server=args.attach_server,
            )
            (run_dir / "remote_worker.log").write_text(res.log_tail, encoding="utf-8")
            if remote_tar.is_file():
                with tarfile.open(remote_tar, "r:gz") as tf:
                    tf.extractall(run_dir, filter="data")
            if res.exit_code != 0:
                raise SystemExit(
                    f"Remote benchmark run {run_id} exited with code {res.exit_code}. "
                    f"See {run_dir / 'remote_worker.log'}"
                )

    manifest_path = run_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = load_manifest(manifest_path)
        cu_rates = {"A100": cfg.cu_rate_a100, "G4": cfg.cu_rate_g4, "L4": cfg.cu_rate_l4}
        cu_rate = cu_rates.get(args.gpu, cfg.cu_rate_l4)
        total_wall = sum(t.wall_time_sec for t in manifest.telemetry)
        total_setup = sum(t.setup_time_sec for t in manifest.telemetry)
        proj_cu = project_cu_per_chapter(total_wall, len(manifest.panels), cu_rate, setup_sec=total_setup)
        log.info(
            "Benchmark %s complete: %d panels, total stage time %.1fs, projected %.2f CUs / 65-panel chapter (%s)",
            run_id,
            len(manifest.panels),
            total_wall,
            proj_cu,
            args.gpu,
        )


if __name__ == "__main__":
    main()
