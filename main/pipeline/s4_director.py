"""Stage 4: Uncensored local VLM Director (Qwen2.5-VL / Qwen3-VL abliterated) for storyboard JSON."""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

from PIL import Image

from main.contracts import ChapterManifest, PanelRecord, load_manifest, save_manifest_atomic

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
ARCHETYPES_PATH = ASSETS_DIR / "voice_archetypes.json"
PROMPT_PATH = ASSETS_DIR / "vlm_director_prompt.md"

_REFUSAL_PHRASES = (
    "i cannot assist",
    "i can't assist",
    "i am unable to",
    "i cannot fulfill",
    "i cannot process",
    "explicit sexual content",
    "against my guidelines",
    "as an ai",
    "i must decline",
)

_VALID_SCENES = {"single_speaker", "multi_speaker", "offscreen_dialogue", "pure_action", "transition_pair"}
_VALID_CAMERAS = {"static", "push_in", "pull_out", "pan_lr", "pan_tb", "shake"}
_SFX_CAPTION_WORDS = {
    "twitch",
    "bow",
    "pant",
    "pant pant",
    "thump",
    "thud",
    "rustle",
    "clench",
    "squeeze",
    "drip",
    "splash",
    "bam",
    "slam",
    "creak",
    "shake",
    "shiver",
    "gasp",
    "gulp",
    "grab",
    "pat",
    "tap",
    "click",
    "bump",
    "slide",
    "whoosh",
    "boom",
}


def is_visual_sfx_caption(text: str) -> bool:
    """Detect short manga sound-effect captions that should become foley rather than spoken TTS."""
    norm = re.sub(r"[^a-z\s]", "", text.lower()).strip()
    norm = " ".join(norm.split())
    return norm in _SFX_CAPTION_WORDS


def load_voice_archetypes() -> dict[str, Any]:
    return json.loads(ARCHETYPES_PATH.read_text(encoding="utf-8"))


def detect_vlm_refusal(raw_text: str) -> bool:
    lower = raw_text.lower()
    return any(p in lower for p in _REFUSAL_PHRASES)


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract the first JSON object from VLM text output (handles fenced ```json blocks)."""
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def clean_manga_ocr_text(raw: str) -> str:
    """Normalize ALL-CAPS manga lettering into natural spoken text for TTS."""
    s = " ".join(raw.replace("\n", " ").split()).strip()
    if not s:
        return ""
    letters = [c for c in s if c.isalpha()]
    if letters and sum(1 for c in letters if c.isupper()) / len(letters) > 0.8:
        # Sentence-case while keeping standalone "I" and contractions capitalized
        s = s.lower()
        s = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), s)
        s = re.sub(r"\bi('m|'ll|'ve|'d|\b)", lambda m: "I" + m.group(1), s)
    return s


def assign_cast_archetypes(manifest: ChapterManifest) -> None:
    """Assign distinct voice archetypes from voice_archetypes.json across chapter characters."""
    data = load_voice_archetypes()
    archetypes = data["archetypes"]
    by_gender: dict[str, list[dict[str, Any]]] = {"female": [], "male": [], "narrator": []}
    for item in archetypes:
        by_gender.setdefault(item["gender"], []).append(item)

    used_ids: set[str] = set()
    # Sort characters deterministically: narrator first, then most frequent speakers
    ordered = sorted(
        manifest.characters.values(),
        key=lambda c: (0 if c.cluster_id == "narrator" else 1, -len(c.sample_panel_ids), c.cluster_id),
    )
    for idx, char in enumerate(ordered):
        if char.cluster_id == "narrator" or char.gender_hint == "narrator":
            pool = by_gender["narrator"]
        elif char.gender_hint == "female":
            pool = by_gender["female"]
        elif char.gender_hint == "male":
            pool = by_gender["male"]
        else:
            # Alternate female / male for unspecified clusters so cast stays distinct
            pool = by_gender["female"] if idx % 2 == 0 else by_gender["male"]

        chosen = next((a for a in pool if a["id"] not in used_ids), pool[idx % len(pool)])
        used_ids.add(chosen["id"])
        char.archetype_id = chosen["id"]
        char.voice_prompt = chosen["voice_prompt"]
        if not char.display_name or char.display_name == char.cluster_id:
            char.display_name = chosen["label"]


def apply_director_payload(panel: PanelRecord, payload: dict[str, Any] | None, manifest: ChapterManifest) -> None:
    """Merge parsed VLM JSON into a PanelRecord safely with fallback defaults."""
    if payload:
        scene = str(payload.get("scene_type", "")).strip()
        if scene in _VALID_SCENES:
            panel.scene_type = scene  # type: ignore[assignment]
        cam = str(payload.get("camera_motion", "")).strip()
        if cam in _VALID_CAMERAS:
            panel.camera_motion = cam  # type: ignore[assignment]
        motion = str(payload.get("visual_motion_prompt", "")).strip()
        if motion:
            panel.visual_motion_prompt = motion
        sfx = str(payload.get("sfx_prompt", "")).strip()
        if sfx:
            panel.sfx_prompt = sfx

        genders = payload.get("speaker_genders")
        if isinstance(genders, dict):
            for cid, g in genders.items():
                if cid in manifest.characters and g in {"female", "male", "neutral", "narrator"}:
                    manifest.characters[cid].gender_hint = g

        lines_by_id = {ln.line_id: ln for ln in panel.dialogue_lines}
        sfx_only_ids: set[str] = set()
        for item in payload.get("lines") or []:
            if not isinstance(item, dict):
                continue
            lid = str(item.get("line_id", ""))
            target = lines_by_id.get(lid)
            if target is None:
                continue
            if item.get("is_sfx_only") is True:
                sfx_only_ids.add(lid)
                continue
            spoken = str(item.get("spoken_text", "")).strip()
            if spoken:
                # Guard against VLM dialogue hallucination: reject rewrites with near-zero word overlap
                raw_tokens = set(re.findall(r"[a-z0-9]+", target.raw_ocr_text.lower()))
                new_tokens = set(re.findall(r"[a-z0-9]+", spoken.lower()))
                if not raw_tokens or (len(raw_tokens & new_tokens) / float(len(raw_tokens))) >= 0.3:
                    target.spoken_text = spoken
                else:
                    log.warning(
                        "Rejected hallucinated VLM dialogue rewrite on %s (%r -> %r)",
                        lid,
                        target.raw_ocr_text,
                        spoken,
                    )
                    target.spoken_text = clean_manga_ocr_text(target.raw_ocr_text)
            emo_vec = item.get("emo_vector")
            if isinstance(emo_vec, list) and len(emo_vec) == 8:
                target.emo_vector = [max(0.0, min(1.0, float(x))) for x in emo_vec]
            emo_txt = str(item.get("emo_text", "")).strip()
            if emo_txt:
                target.emo_text = emo_txt
            if "duration_factor" in item:
                target.duration_factor = max(0.5, min(2.0, float(item["duration_factor"])))

        if sfx_only_ids:
            panel.dialogue_lines = [ln for ln in panel.dialogue_lines if ln.line_id not in sfx_only_ids]

    # Heuristic guard: strip pure visual SFX captions even if VLM JSON failed or missed them
    kept_lines = []
    extra_sfx: list[str] = []
    for line in panel.dialogue_lines:
        if not line.spoken_text:
            line.spoken_text = clean_manga_ocr_text(line.raw_ocr_text)
        if is_visual_sfx_caption(line.spoken_text or line.raw_ocr_text):
            extra_sfx.append((line.spoken_text or line.raw_ocr_text).lower())
        else:
            kept_lines.append(line)
    panel.dialogue_lines = kept_lines
    if extra_sfx:
        extra_str = ", ".join(dict.fromkeys(extra_sfx))
        panel.sfx_prompt = f"{panel.sfx_prompt}, {extra_str}" if panel.sfx_prompt else extra_str
    if not panel.dialogue_lines and panel.scene_type in {"single_speaker", "multi_speaker", "offscreen_dialogue"}:
        panel.scene_type = "pure_action"

    # Fallback defaults when fields are missing
    if not panel.visual_motion_prompt:
        if panel.scene_type in {"single_speaker", "multi_speaker"}:
            panel.visual_motion_prompt = (
                "2D cel-shaded anime close-up, subtle natural breathing, blinking eyes, "
                "gentle hair sway, expressive anime lip movement, crisp ink outlines"
            )
        else:
            panel.visual_motion_prompt = (
                "2D cel-shaded anime cinematic motion, subtle atmospheric movement, "
                "hair and cloth physics, smooth 24fps anime animation, crisp ink line art"
            )
    if not panel.sfx_prompt:
        panel.sfx_prompt = "soft indoor ambience, subtle fabric rustle"


def _run_vlm_director(manifest: ChapterManifest, work_dir: Path, vlm_model_key: str) -> dict[str, Any]:
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig

    from main.worker_envs.download_weights import ensure_model

    t_setup_start = time.perf_counter()
    model_dir = ensure_model(vlm_model_key)
    system_prompt = PROMPT_PATH.read_text(encoding="utf-8")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if device == "cuda" else 0.0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # Use 4-bit NF4 on <=24 GB (T4/L4); native bf16 on >=40 GB (A100/G4/H100)
    use_4bit = device == "cuda" and vram_gb < 36.0
    amp_dtype = (
        torch.bfloat16
        if (device == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8)
        else (torch.float16 if device == "cuda" else torch.float32)
    )
    load_kwargs: dict[str, Any] = {"device_map": "auto", "trust_remote_code": True}
    if use_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=amp_dtype,
            bnb_4bit_quant_type="nf4",
        )
    else:
        load_kwargs["torch_dtype"] = amp_dtype

    if "qwen3" in vlm_model_key:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(str(model_dir), **load_kwargs).eval()
    else:
        from transformers import Qwen2_5_VLForConditionalGeneration

        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(str(model_dir), **load_kwargs).eval()
    processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True)
    setup_sec = round(time.perf_counter() - t_setup_start, 2)

    refusals = 0
    for panel in manifest.panels:
        img_rel = panel.colored_norm_path or panel.cleaned_path or panel.raw_crop_path
        pil_img = Image.open(work_dir / img_rel).convert("RGB")
        # Resize to <=768px longest side for fast VLM token throughput
        pil_img.thumbnail((768, 768))

        lines_brief = [
            {
                "line_id": ln.line_id,
                "speaker": ln.speaker_cluster_id,
                "raw_ocr_text": ln.raw_ocr_text,
            }
            for ln in panel.dialogue_lines
        ]
        user_text = (
            f"Panel ID: {panel.panel_id}\n"
            f"Current detected scene_type: {panel.scene_type}\n"
            f"Detected OCR lines: {json.dumps(lines_brief, ensure_ascii=False)}\n"
            "Return ONLY the JSON object."
        )
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": user_text},
                ],
            },
        ]
        prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[prompt_text], images=[pil_img], padding=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen_ids = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
        trimmed = [out[len(inp) :] for inp, out in zip(inputs.input_ids, gen_ids, strict=True)]
        raw_out = processor.batch_decode(trimmed, skip_special_tokens=True)[0]

        if detect_vlm_refusal(raw_out):
            panel.vlm_refused = True
            refusals += 1
            log.warning("VLM refusal detected on panel %s", panel.panel_id)
            apply_director_payload(panel, None, manifest)
        else:
            parsed = extract_json_object(raw_out)
            apply_director_payload(panel, parsed, manifest)

    assign_cast_archetypes(manifest)
    return {
        "model_variant": f"{vlm_model_key}{'_nf4' if use_4bit else '_bf16'}",
        "panels_processed": len(manifest.panels),
        "setup_time_sec": setup_sec,
        "peak_vram_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else 0.0,
        "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2) if device == "cuda" else 0.0,
        "notes": f"vlm_refusals={refusals}/{len(manifest.panels)}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4: Uncensored VLM Storyboard Director.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--vlm-model", type=str, default="qwen25_vl_abliterated")
    parser.add_argument("--telemetry-out", type=Path, default=None)
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    if args.fake:
        for panel in manifest.panels:
            apply_director_payload(panel, None, manifest)
        assign_cast_archetypes(manifest)
        meta = {"model_variant": "fake_director", "panels_processed": len(manifest.panels), "notes": "vlm_refusals=0"}
    else:
        meta = _run_vlm_director(manifest, args.work_dir, args.vlm_model)

    save_manifest_atomic(manifest, args.manifest)
    if args.telemetry_out:
        args.telemetry_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("Stage 4 complete: %d panels directed (%s)", len(manifest.panels), meta["model_variant"])


if __name__ == "__main__":
    main()
