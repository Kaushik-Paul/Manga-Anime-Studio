"""Phase 0 benchmark comparison tool: builds hstack A/B MP4s, CU projections, and summary.md.

Runs 100% locally with ZERO ML models (reads remote `manifest.json` + `eval_metrics.json`
and invokes lightweight FFmpeg `hstack` for side-by-side comparison videos).

Usage:
    uv run python -m main.scripts.compare_runs --l4 output/benchmarks/l4 --a100 output/benchmarks/a100
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
from pathlib import Path
from typing import Any

from main.config import load_settings
from main.contracts import ChapterManifest, load_manifest
from main.scripts.benchmark import project_cu_per_chapter

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)


def build_hstack_ab_command(
    left_mp4: Path,
    right_mp4: Path,
    out_mp4: Path,
    *,
    left_label: str = "L4",
    right_label: str = "A100",
    tile_w: int = 640,
    tile_h: int = 360,
) -> list[str]:
    """Build an FFmpeg side-by-side `hstack` command comparing two benchmark renders."""
    safe_l = left_label.replace(":", " ").replace("'", "")
    safe_r = right_label.replace(":", " ").replace("'", "")
    fc = (
        f"[0:v]scale={tile_w}:{tile_h}:force_original_aspect_ratio=decrease,"
        f"pad={tile_w}:{tile_h}:(ow-iw)/2:(oh-ih)/2:black,"
        f"drawbox=x=8:y=8:w=220:h=34:color=black@0.65:t=fill,"
        f"drawtext=text='{safe_l}':x=18:y=16:fontsize=20:fontcolor=white[vl];"
        f"[1:v]scale={tile_w}:{tile_h}:force_original_aspect_ratio=decrease,"
        f"pad={tile_w}:{tile_h}:(ow-iw)/2:(oh-ih)/2:black,"
        f"drawbox=x=8:y=8:w=220:h=34:color=black@0.65:t=fill,"
        f"drawtext=text='{safe_r}':x=18:y=16:fontsize=20:fontcolor=white[vr];"
        "[vl][vr]hstack=inputs=2[vout]"
    )
    return [
        "ffmpeg",
        "-y",
        "-i",
        str(left_mp4),
        "-i",
        str(right_mp4),
        "-filter_complex",
        fc,
        "-map",
        "[vout]",
        "-map",
        "0:a?",
        "-c:v",
        "libx264",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        "-shortest",
        str(out_mp4),
    ]


def _load_eval(run_dir: Path) -> dict[str, Any]:
    p = run_dir / "eval_metrics.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def _latest_telemetry(manifest: ChapterManifest) -> list[Any]:
    """Keep the latest telemetry entry per stage_name in canonical stage order."""
    by_stage: dict[str, Any] = {}
    order: list[str] = []
    for t in manifest.telemetry:
        if t.stage_name not in by_stage:
            order.append(t.stage_name)
        by_stage[t.stage_name] = t
    return [by_stage[s] for s in order]


def _stage_table_md(label: str, manifest: ChapterManifest, cu_rate: float) -> tuple[str, float, float]:
    lines = [
        f"### {label} (`{manifest.job_id}`)",
        "",
        "| Stage | Variant | Panels | Wall (s) | Setup (s) | Peak VRAM (GB) | OOM Rec |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :---: |",
    ]
    total_wall = 0.0
    total_setup = 0.0
    for t in _latest_telemetry(manifest):
        total_wall += t.wall_time_sec
        total_setup += t.setup_time_sec
        lines.append(
            f"| `{t.stage_name}` | `{t.model_variant}` | {t.panels_processed} | "
            f"{t.wall_time_sec:.1f} | {t.setup_time_sec:.1f} | {t.peak_vram_allocated_gb:.2f} | "
            f"{'Yes' if t.oom_recovered else 'No'} |"
        )
    proj_cu = project_cu_per_chapter(total_wall, len(manifest.panels), cu_rate, setup_sec=total_setup)
    lines.append("")
    lines.append(
        f"- **Total measured stage time:** `{total_wall:.1f}s` (setup `{total_setup:.1f}s`) across "
        f"`{len(manifest.panels)}` panels -> projected **`{proj_cu:.2f} CUs`** per 65-panel chapter "
        f"(`{cu_rate:.2f} CU/hr`)."
    )
    return "\n".join(lines), total_wall, proj_cu


def compare_run_dirs(
    l4_dir: Path,
    a100_dir: Path,
    out_dir: Path,
    *,
    cu_rate_l4: float = 4.82,
    cu_rate_a100: float = 11.77,
    render_grids: bool = True,
) -> Path:
    """Compare L4 and A100 benchmark directories and produce `summary.md` + `hstack` A/B MP4s."""
    out_dir.mkdir(parents=True, exist_ok=True)
    m_l4 = load_manifest(l4_dir / "manifest.json")
    m_a100 = load_manifest(a100_dir / "manifest.json")
    e_l4 = _load_eval(l4_dir)
    e_a100 = _load_eval(a100_dir)

    l4_md, l4_wall, l4_cu = _stage_table_md("Colab L4 Run", m_l4, cu_rate_l4)
    a100_md, a100_wall, a100_cu = _stage_table_md("Colab A100 Run", m_a100, cu_rate_a100)

    # Hybrid projection: S1-S5 + S7 on L4 + S6 on A100
    l4_latest = _latest_telemetry(m_l4)
    a100_latest = _latest_telemetry(m_a100)
    l4_prep = sum(t.wall_time_sec for t in l4_latest if t.stage_name in {"s1", "s2", "s3", "s4", "s5", "s7"})
    l4_prep_setup = sum(t.setup_time_sec for t in l4_latest if t.stage_name in {"s1", "s2", "s3", "s4", "s5", "s7"})
    a100_vid = sum(t.wall_time_sec for t in a100_latest if t.stage_name in {"s6a", "s6b"})
    a100_vid_setup = sum(t.setup_time_sec for t in a100_latest if t.stage_name in {"s6a", "s6b"})
    hybrid_cu = round(
        project_cu_per_chapter(l4_prep, len(m_l4.panels), cu_rate_l4, setup_sec=l4_prep_setup)
        + project_cu_per_chapter(a100_vid, len(m_a100.panels), cu_rate_a100, setup_sec=a100_vid_setup),
        3,
    )
    speedup = round(l4_wall / max(0.1, a100_wall), 2)

    ab_clips: list[str] = []
    if render_grids:
        grids_dir = out_dir / "ab_grids"
        grids_dir.mkdir(parents=True, exist_ok=True)
        a100_by_id = {p.panel_id: p for p in m_a100.panels}
        for p_l4 in m_l4.panels:
            p_a100 = a100_by_id.get(p_l4.panel_id)
            if not p_a100 or not p_l4.final_panel_clip_path or not p_a100.final_panel_clip_path:
                continue
            lp = l4_dir / p_l4.final_panel_clip_path
            rp = a100_dir / p_a100.final_panel_clip_path
            if lp.is_file() and rp.is_file():
                grid_mp4 = grids_dir / f"{p_l4.panel_id}_l4_vs_a100.mp4"
                cmd = build_hstack_ab_command(
                    lp,
                    rp,
                    grid_mp4,
                    left_label=f"L4 ({p_l4.dialogue_backend_used or p_l4.action_backend_used or 'clip'})",
                    right_label=f"A100 ({p_a100.dialogue_backend_used or p_a100.action_backend_used or 'clip'})",
                )
                subprocess.run(cmd, check=True, capture_output=True)
                ab_clips.append(grid_mp4.relative_to(out_dir).as_posix())

        if m_l4.final_episode_path and m_a100.final_episode_path:
            ep_l = l4_dir / m_l4.final_episode_path
            ep_r = a100_dir / m_a100.final_episode_path
            if ep_l.is_file() and ep_r.is_file():
                ep_grid = out_dir / "episode_l4_vs_a100.mp4"
                cmd = build_hstack_ab_command(ep_l, ep_r, ep_grid, left_label="L4 Episode", right_label="A100 Episode")
                subprocess.run(cmd, check=True, capture_output=True)
                ab_clips.insert(0, ep_grid.relative_to(out_dir).as_posix())

    def _fmt(val: Any) -> str:
        return "n/a" if val is None else f"{val}"

    l4_wer = _fmt((e_l4.get("whisper") or {}).get("mean_wer"))
    a100_wer = _fmt((e_a100.get("whisper") or {}).get("mean_wer"))
    l4_se = _fmt((e_l4.get("openclip") or {}).get("mean_start_end_cosine"))
    a100_se = _fmt((e_a100.get("openclip") or {}).get("mean_start_end_cosine"))
    l4_src = _fmt((e_l4.get("openclip") or {}).get("mean_source_end_cosine"))
    a100_src = _fmt((e_a100.get("openclip") or {}).get("mean_source_end_cosine"))
    l4_sep = _fmt((e_l4.get("speaker_separation") or {}).get("mean_pairwise_timbre_distance"))
    a100_sep = _fmt((e_a100.get("speaker_separation") or {}).get("mean_pairwise_timbre_distance"))

    summary = f"""# Phase 0 Benchmark Summary — L4 vs. A100

## Automated Quality & Cost Comparison

| Metric | Colab L4 | Colab A100 | Hybrid (L4 Prep + A100 Video) |
| :--- | ---: | ---: | ---: |
| Panels Evaluated | {len(m_l4.panels)} | {len(m_a100.panels)} | {len(m_a100.panels)} |
| Total Stage Time (s) | {l4_wall:.1f}s | {a100_wall:.1f}s ({speedup}x speedup) | {l4_prep + a100_vid:.1f}s |
| Projected CUs / 65-panel Chapter | **{l4_cu:.2f} CU** | **{a100_cu:.2f} CU** | **{hybrid_cu:.2f} CU** |
| VLM Refusal Rate | {_fmt(e_l4.get("vlm_refusal_rate"))} | {_fmt(e_a100.get("vlm_refusal_rate"))} | — |
| Whisper WER (lower is better) | {l4_wer} | {a100_wer} | — |
| OpenCLIP Start-to-End Stability | {l4_se} | {a100_se} | — |
| OpenCLIP Source-to-End Fidelity | {l4_src} | {a100_src} | — |
| Cast Timbre Separation | {l4_sep} | {a100_sep} | — |

{l4_md}

{a100_md}

## Side-by-Side Comparison Videos
{chr(10).join(f"- `{c}`" for c in ab_clips) if ab_clips else "- *(none rendered)*"}
"""
    summary_path = out_dir / "summary.md"
    summary_path.write_text(summary, encoding="utf-8")
    log.info("Wrote benchmark comparison summary to %s", summary_path)
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--l4", type=Path, required=True)
    parser.add_argument("--a100", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("output/benchmarks/comparison"))
    parser.add_argument("--no-grids", action="store_true")
    args = parser.parse_args()

    cfg = load_settings()
    compare_run_dirs(
        args.l4,
        args.a100,
        args.out,
        cu_rate_l4=cfg.cu_rate_l4,
        cu_rate_a100=cfg.cu_rate_a100,
        render_grids=not args.no_grids,
    )


if __name__ == "__main__":
    main()
