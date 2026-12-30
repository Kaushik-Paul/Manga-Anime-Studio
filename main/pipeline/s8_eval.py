"""Stage 8 (Remote GPU Eval): Compute Whisper WER, OpenCLIP character drift, and speaker separation.

Runs strictly ON the remote Colab GPU VM inside the `audio_post` venv so zero ML weights
are ever downloaded or executed on the developer's laptop.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from main.contracts import load_manifest

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Compute normalized word error rate (Levenshtein distance over word tokens)."""
    ref_words = re.findall(r"[a-z0-9']+", reference.lower())
    hyp_words = re.findall(r"[a-z0-9']+", hypothesis.lower())
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    m, n = len(ref_words), len(hyp_words)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return round(dp[m][n] / float(m), 4)


def _sample_video_first_last(video_path: Path) -> tuple[Image.Image, Image.Image] | None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok1, f1 = cap.read()
    if not ok1:
        cap.release()
        return None
    if total > 1:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total - 2))
    ok2, f2 = cap.read()
    cap.release()
    if not ok2:
        f2 = f1
    return (
        Image.fromarray(cv2.cvtColor(f1, cv2.COLOR_BGR2RGB)),
        Image.fromarray(cv2.cvtColor(f2, cv2.COLOR_BGR2RGB)),
    )


def _eval_whisper_wer(manifest, work_dir: Path) -> dict[str, Any]:
    try:
        import librosa  # type: ignore[import-not-found]
        import torch
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]

        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        model = WhisperModel("small", device=device, compute_type=compute_type)
        per_line: list[dict[str, Any]] = []
        for panel in manifest.panels:
            for ln in panel.dialogue_lines:
                if not ln.audio_path or not (work_dir / ln.audio_path).is_file():
                    continue
                # Decode via librosa to 16 kHz mono float32 to avoid PyAV 19 `metadata_errors` incompatibility
                audio_np, _ = librosa.load(str(work_dir / ln.audio_path), sr=16000, mono=True)
                segments, _ = model.transcribe(audio_np.astype(np.float32), beam_size=3)
                hyp = " ".join(s.text.strip() for s in segments).strip()
                ref = ln.spoken_text or ln.raw_ocr_text
                per_line.append({"line_id": ln.line_id, "ref": ref, "hyp": hyp, "wer": word_error_rate(ref, hyp)})
        mean_wer = round(float(np.mean([x["wer"] for x in per_line])), 4) if per_line else None
        return {"mean_wer": mean_wer, "lines_evaluated": len(per_line), "details": per_line}
    except Exception as exc:
        log.warning("Whisper WER eval skipped: %s", exc)
        return {"mean_wer": None, "lines_evaluated": 0, "error": str(exc)}


def _eval_openclip_stability(manifest, work_dir: Path) -> dict[str, Any]:
    try:
        import open_clip  # type: ignore[import-not-found]
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
        model = model.to(device).eval()

        per_panel: list[dict[str, Any]] = []
        for panel in manifest.panels:
            vid_rel = panel.final_panel_clip_path or panel.raw_video_path
            if not vid_rel or not (work_dir / vid_rel).is_file():
                continue
            pair = _sample_video_first_last(work_dir / vid_rel)
            if pair is None:
                continue
            f_start, f_end = pair
            imgs = [preprocess(f_start), preprocess(f_end)]
            # Also compare against the source cleaned/colored panel image for fidelity!
            src_rel = panel.colored_norm_path or panel.cleaned_path or panel.raw_crop_path
            has_src = (work_dir / src_rel).is_file()
            if has_src:
                imgs.append(preprocess(Image.open(work_dir / src_rel).convert("RGB")))
            batch = torch.stack(imgs).to(device)
            with torch.inference_mode():
                feats = model.encode_image(batch)
                feats = feats / feats.norm(dim=-1, keepdim=True)
            start_end_sim = float((feats[0] * feats[1]).sum().item())
            src_end_sim = float((feats[2] * feats[1]).sum().item()) if has_src else start_end_sim
            per_panel.append(
                {
                    "panel_id": panel.panel_id,
                    "start_end_cosine": round(start_end_sim, 4),
                    "source_end_cosine": round(src_end_sim, 4),
                }
            )
        mean_se = round(float(np.mean([x["start_end_cosine"] for x in per_panel])), 4) if per_panel else None
        mean_src = round(float(np.mean([x["source_end_cosine"] for x in per_panel])), 4) if per_panel else None
        return {
            "mean_start_end_cosine": mean_se,
            "mean_source_end_cosine": mean_src,
            "panels_evaluated": len(per_panel),
            "details": per_panel,
        }
    except Exception as exc:
        log.warning("OpenCLIP stability eval skipped: %s", exc)
        return {"mean_start_end_cosine": None, "mean_source_end_cosine": None, "panels_evaluated": 0, "error": str(exc)}


def _eval_speaker_separation(manifest, work_dir: Path) -> dict[str, Any]:
    """Lightweight spectral-centroid & pitch-band separation across character anchors (zero extra weights)."""
    from main.pipeline.s5_voice import read_wav_float32

    vecs: dict[str, np.ndarray] = {}
    for cid, char in manifest.characters.items():
        if not char.anchor_wav_path or not (work_dir / char.anchor_wav_path).is_file():
            continue
        wav, sr = read_wav_float32(work_dir / char.anchor_wav_path)
        if len(wav) < 1024:
            continue
        spec = np.abs(np.fft.rfft(wav[: min(len(wav), sr * 5)]))
        # Pool into 32 log-spaced spectral energy bands for timbre cosine distance
        edges = np.unique(np.geomspace(1, max(2, len(spec) - 1), 33).astype(int))
        bands = np.array(
            [float(spec[a:b].mean()) for a, b in zip(edges[:-1], edges[1:], strict=True)],
            dtype=np.float32,
        )
        norm = float(np.linalg.norm(bands)) + 1e-8
        vecs[cid] = bands / norm

    ids = sorted(vecs)
    dists: list[float] = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            cos_sim = float(np.dot(vecs[ids[i]], vecs[ids[j]]))
            dists.append(round(1.0 - cos_sim, 4))
    return {
        "cast_anchors": len(ids),
        "mean_pairwise_timbre_distance": round(float(np.mean(dists)), 4) if dists else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 8: Remote GPU evaluation metrics (WER, OpenCLIP, speaker sep).")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--telemetry-out", type=Path, default=None)
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    vlm_refusals = sum(1 for p in manifest.panels if p.vlm_refused)
    refusal_rate = round(vlm_refusals / float(max(1, len(manifest.panels))), 4)

    if args.fake:
        metrics: dict[str, Any] = {
            "vlm_refusal_rate": refusal_rate,
            "whisper": {"mean_wer": 0.05, "lines_evaluated": sum(len(p.dialogue_lines) for p in manifest.panels)},
            "openclip": {
                "mean_start_end_cosine": 0.96,
                "mean_source_end_cosine": 0.94,
                "panels_evaluated": len(manifest.panels),
            },
            "speaker_separation": _eval_speaker_separation(manifest, args.work_dir),
        }
    else:
        metrics = {
            "vlm_refusal_rate": refusal_rate,
            "whisper": _eval_whisper_wer(manifest, args.work_dir),
            "openclip": _eval_openclip_stability(manifest, args.work_dir),
            "speaker_separation": _eval_speaker_separation(manifest, args.work_dir),
        }

    out_path = args.work_dir / "eval_metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if args.telemetry_out:
        args.telemetry_out.write_text(
            json.dumps({"model_variant": "eval_metrics", "panels_processed": len(manifest.panels)}, indent=2),
            encoding="utf-8",
        )
    log.info("Stage 8 eval complete -> %s", out_path)


if __name__ == "__main__":
    main()
