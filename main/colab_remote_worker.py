"""Remote Colab GPU worker entrypoint with dead-man's switch and isolated stage execution.

Runs ON the Colab GPU VM. Dispatches each stage in its own isolated uv venv under
`/content/envs/<group>` so GPU VRAM and host RAM release cleanly at every stage boundary.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

from main.contracts import ChapterManifest, StageTelemetry, load_manifest, save_manifest_atomic

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)

HEARTBEAT_PATH = Path("/content/space_heartbeat.ts")
ENV_ROOT = Path(os.environ.get("ENV_ROOT", "/content/envs"))
STUDIO_ROOT = Path(os.environ.get("STUDIO_ROOT", "/content/studio"))

STAGE_TO_ENV: dict[str, tuple[str, str]] = {
    "s1": ("vision_prep", "main.pipeline.s1_layout"),
    "s2": ("vision_prep", "main.pipeline.s2_inpaint"),
    "s3": ("vision_prep", "main.pipeline.s3_colorize"),
    "s4": ("vlm_tts", "main.pipeline.s4_director"),
    "s5": ("vlm_tts", "main.pipeline.s5_voice"),
    "s6a": ("video_gen", "main.pipeline.s6a_dialogue_anim"),
    "s6b": ("video_gen", "main.pipeline.s6b_action_anim"),
    "s7": ("audio_post", "main.pipeline.s7_mastering"),
    "s8": ("audio_post", "main.pipeline.s8_eval"),
}


def _try_colab_unassign() -> None:
    try:
        from google.colab import runtime  # type: ignore[import-not-found]

        log.warning("Dead-man's switch triggering google.colab.runtime.unassign()...")
        runtime.unassign()
    except Exception as exc:
        log.warning("Could not call google.colab.runtime.unassign(): %s", exc)


class DeadManWatchdog:
    """Monitors `/content/space_heartbeat.ts`; self-unassigns VM if orchestrator disappears."""

    def __init__(self, idle_limit_sec: int = 600, check_every_sec: int = 30) -> None:
        self.idle_limit_sec = idle_limit_sec
        self.check_every_sec = check_every_sec
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        while not self._stop.wait(self.check_every_sec):
            if not HEARTBEAT_PATH.is_file():
                continue
            try:
                last_ts = float(HEARTBEAT_PATH.read_text(encoding="utf-8").strip())
            except ValueError:
                continue
            age = time.time() - last_ts
            if age > self.idle_limit_sec:
                log.error(
                    "Space heartbeat stale for %.0fs (> %ds). Triggering dead-man unassign.",
                    age,
                    self.idle_limit_sec,
                )
                _try_colab_unassign()
                os._exit(2)


def probe_hardware() -> tuple[str, float, float]:
    gpu_name, vram_gb = "CPU", 0.0
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip()
        if out:
            line = out.splitlines()[0]
            name_str, mem_mb = [x.strip() for x in line.split(",", 1)]
            gpu_name = name_str
            vram_gb = round(float(mem_mb) / 1024.0, 2)
    except Exception:
        pass
    sys_ram_gb = 0.0
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                sys_ram_gb = round(int(line.split()[1]) / (1024 * 1024), 2)
                break
    except Exception:
        pass
    return gpu_name, vram_gb, sys_ram_gb


def bootstrap_env_group(group: str) -> Path:
    script = STUDIO_ROOT / "main" / "worker_envs" / "bootstrap_remote.sh"
    subprocess.run(["bash", str(script), group], check=True)
    return ENV_ROOT / group / "bin" / "python"


def run_stage_subprocess(
    *,
    stage: str,
    manifest_path: Path,
    work_dir: Path,
    extra_args: list[str],
    run_id: str,
    use_current_python: bool = False,
) -> StageTelemetry:
    env_group, module_name = STAGE_TO_ENV[stage]
    py_bin = Path(sys.executable) if use_current_python else bootstrap_env_group(env_group)
    gpu_name, vram_gb, sys_ram_gb = probe_hardware()

    telemetry_out = work_dir / f"telemetry_{stage}.json"
    cmd = [
        str(py_bin),
        "-m",
        module_name,
        "--manifest",
        str(manifest_path),
        "--work-dir",
        str(work_dir),
        "--telemetry-out",
        str(telemetry_out),
        *extra_args,
    ]
    log.info("Running stage %s via %s: %s", stage, py_bin, " ".join(cmd))
    t0 = time.perf_counter()
    env = {
        **os.environ,
        "PYTHONPATH": str(STUDIO_ROOT),
        "PYTHONUNBUFFERED": "1",
        "MPLBACKEND": "Agg",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    subprocess.run(cmd, env=env, check=True)
    wall = round(time.perf_counter() - t0, 2)

    stage_meta = json.loads(telemetry_out.read_text(encoding="utf-8")) if telemetry_out.is_file() else {}
    manifest = load_manifest(manifest_path)
    telem = StageTelemetry(
        run_id=run_id,
        gpu_name=stage_meta.get("gpu_name", gpu_name),
        vram_total_gb=float(stage_meta.get("vram_total_gb", vram_gb)),
        sys_ram_total_gb=float(stage_meta.get("sys_ram_total_gb", sys_ram_gb)),
        stage_name=stage,
        model_variant=str(stage_meta.get("model_variant", "default")),
        panels_processed=int(stage_meta.get("panels_processed", len(manifest.panels))),
        wall_time_sec=wall,
        setup_time_sec=float(stage_meta.get("setup_time_sec", 0.0)),
        peak_vram_allocated_gb=float(stage_meta.get("peak_vram_allocated_gb", 0.0)),
        peak_vram_reserved_gb=float(stage_meta.get("peak_vram_reserved_gb", 0.0)),
        peak_sys_ram_gb=float(stage_meta.get("peak_sys_ram_gb", 0.0)),
        oom_recovered=bool(stage_meta.get("oom_recovered", False)),
        notes=str(stage_meta.get("notes", "")),
    )
    manifest.telemetry = [t for t in manifest.telemetry if t.stage_name != stage]
    manifest.telemetry.append(telem)
    if stage not in manifest.completed_stages:
        manifest.completed_stages.append(stage)
    save_manifest_atomic(manifest, manifest_path)
    log.info(
        "Stage %s done in %.1fs (variant=%s, peak_vram=%.2f GB, panels=%d)",
        stage,
        wall,
        telem.model_variant,
        telem.peak_vram_allocated_gb,
        telem.panels_processed,
    )
    return telem


def package_run_outputs(work_dir: Path, out_tar_gz: Path) -> Path:
    """Pack manifest, telemetry, voice samples, and final clips into one archive for download."""
    out_tar_gz.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar_gz, "w:gz") as tf:
        for item in work_dir.rglob("*"):
            if item.is_file() and item.suffix.lower() in {
                ".json",
                ".mp4",
                ".wav",
                ".ass",
                ".png",
                ".jpg",
                ".html",
                ".md",
            }:
                tf.add(item, arcname=item.relative_to(work_dir).as_posix())
    return out_tar_gz


def main() -> None:
    parser = argparse.ArgumentParser(description="Remote Colab GPU worker for Manga-Anime-Studio.")
    parser.add_argument("--input", type=Path, required=True, help="Input ZIP/CBZ or folder of manga pages.")
    parser.add_argument("--work-dir", type=Path, default=Path("/content/run_work"))
    parser.add_argument("--run-id", type=str, default="run-local")
    parser.add_argument("--stages", type=str, default="s1,s2,s3,s4,s5,s6a,s6b,s7")
    parser.add_argument("--dialogue-backend", type=str, default="echomimic_v3_flash")
    parser.add_argument("--action-backend", type=str, default="wan22_ti2v_5b")
    parser.add_argument("--tts-backend", type=str, default="qwen3_tts_clone")
    parser.add_argument("--vlm-model", type=str, default="qwen25_vl_abliterated")
    parser.add_argument("--resolution-tier", type=str, default="720p", choices=("720p", "480p"))
    parser.add_argument("--ablation-bw", action="store_true")
    parser.add_argument("--fake", action="store_true", help="Run lightweight CPU fake pipeline for tests.")
    parser.add_argument("--output-tar", type=Path, default=Path("/content/run_output.tar.gz"))
    parser.add_argument("--deadman-sec", type=int, default=600)
    args = parser.parse_args()

    watchdog = DeadManWatchdog(idle_limit_sec=args.deadman_sec)
    watchdog.start()
    try:
        args.work_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = args.work_dir / "manifest.json"
        if not manifest_path.is_file():
            manifest = ChapterManifest(
                job_id=args.run_id,
                source_archive_name=args.input.name,
            )
            save_manifest_atomic(manifest, manifest_path)

        gpu_name, vram_gb, sys_ram_gb = probe_hardware()
        log.info(
            "Worker started: run_id=%s gpu=%s (%.1f GB VRAM, %.1f GB RAM)",
            args.run_id,
            gpu_name,
            vram_gb,
            sys_ram_gb,
        )

        stages = [s.strip() for s in args.stages.split(",") if s.strip()]
        for stage in stages:
            if stage not in STAGE_TO_ENV:
                raise ValueError(f"Unknown stage {stage!r}; valid: {sorted(STAGE_TO_ENV)}")
            if not args.fake:
                from main.worker_envs.download_weights import WEIGHTS_ROOT, evict_models, free_disk_gb

                s6a_key = "wan22_s2v_14b" if args.dialogue_backend == "wan22_s2v_14b" else args.dialogue_backend
                s6b_key = "wan22_i2v_a14b" if args.action_backend.startswith("wan22_i2v_a14b") else args.action_backend
                if stage == "s6a" and not (WEIGHTS_ROOT / s6a_key / ".complete").is_file() and free_disk_gb() < 120.0:
                    evict_models(["qwen25_vl_abliterated", "qwen3_vl_abliterated"])
                elif stage == "s6b" and not (WEIGHTS_ROOT / s6b_key / ".complete").is_file() and free_disk_gb() < 145.0:
                    evict_models(
                        [
                            "qwen25_vl_abliterated",
                            "qwen3_vl_abliterated",
                            "qwen3_tts_voicedesign",
                            "qwen3_tts_base",
                            "wan22_s2v_14b",
                            "echomimic_v3_flash",
                            "wan21_fun_1_3b_inp",
                        ]
                    )
                elif (
                    stage == "s7"
                    and not (WEIGHTS_ROOT / "mmaudio_v2" / ".complete").is_file()
                    and free_disk_gb() < 25.0
                ):
                    evict_models(["wan22_i2v_a14b", "wan22_ti2v_5b", "wan22_s2v_14b"])
            extra: list[str] = []
            if args.fake:
                extra.append("--fake")
            if stage == "s1":
                extra.extend(["--input", str(args.input)])
            elif stage == "s3":
                extra.extend(["--resolution-tier", args.resolution_tier])
                if args.ablation_bw:
                    extra.append("--ablation-bw")
            elif stage == "s4":
                extra.extend(["--vlm-model", args.vlm_model])
            elif stage == "s5":
                extra.extend(["--tts-backend", args.tts_backend])
            elif stage == "s6a":
                extra.extend(["--backend", args.dialogue_backend])
            elif stage == "s6b":
                extra.extend(["--backend", args.action_backend])

            run_stage_subprocess(
                stage=stage,
                manifest_path=manifest_path,
                work_dir=args.work_dir,
                extra_args=extra,
                run_id=args.run_id,
                use_current_python=args.fake,
            )

        package_run_outputs(args.work_dir, args.output_tar)
        log.info("Packaged outputs to %s (%.2f MB)", args.output_tar, args.output_tar.stat().st_size / 1e6)
    finally:
        watchdog.stop()


if __name__ == "__main__":
    main()
