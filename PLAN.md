# PLAN.md — Manga-to-Anime Episode Studio (Agent Harness Specification)

## 1. Objective & Architectural Boundaries
Design, benchmark, and validate an automated web-and-worker application that converts raw manga archives (`.zip` / `.cbz`)—including mature/NSFW chapters—into 2D animated videos with expressive multi-character anime voice acting, audio-driven lip and upper-body motion, multi-panel action motion, synchronized foley SFX, and styled `.ass` subtitles.

### Operational Rules for the Local Antigravity Harness
1. **Inspect Sibling Repos First:** Before writing boilerplate, inspect `Manga-Colorization` and `Manga-Translator-OCR` (locally if present in sibling directories, or via `gh repo view` / `git clone`) to mirror existing conventions for `main/archive.py`, `main/storage.py`, `main/scripts/deploy_space.py`, password cookie login, and the isolated Google Colab fallback patterns.
2. **Strict Base Root vs. `main/` Boundary (No `.ipynb` Notebooks Required):**
   - **All runtime, pipeline, remote Colab orchestration, worker env specs, vendor wrappers, static assets, and CLI entrypoints** live inside `main/`.
   - **Base project root** holds only repo metadata, root packaging (`pyproject.toml`, `requirements.txt`), `.env.example`, offline unit tests (`tests/`), and git-ignored test workspaces (`manga_testing/`, `output/`).
   - `main/scripts/deploy_space.py` uploads strictly `["README.md", "requirements.txt", "main/**"]` to the private Hugging Face Space.
3. **Zero-Laptop Automated Colab Execution via Official `google-colab-cli`:**
   - Do **not** require manual `.ipynb` notebook execution in a browser, and do **not** use browser-scraping automation (Playwright/Selenium/Puppeteer).
   - Both the local Phase 0 benchmark script (`main/scripts/benchmark.py`) and the production Hugging Face `CPU Basic` Space (`main/colab_bridge.py`) provision and drive ephemeral Colab L4 / A100 runtimes programmatically via Google's official **`google-colab-cli`** (`--auth=adc` backed by `GOOGLE_APPLICATION_CREDENTIALS` hydrated from `COLAB_ADC_BASE64`).
4. **Benchmark-First Gate (`Phase 0` Only Until Sign-Off):**
   - Build and execute `Phase 0` (modular pipeline stages + automated `google-colab-cli` L4 vs. A100 benchmark + offline `pytest` suite) first.
   - Gate `Phase 1–2` full UI queue rollout on user review of `output/benchmarks/<run_id>/summary.md` and side-by-side comparison MP4s.
5. **Local Open-Weight Media Path (NSFW & Privacy Safe):**
   - Run all OCR, VLM, colorization, TTS, video, and SFX models locally on the Colab GPU VM from open weights without calling external moderated LLM/VLM/TTS APIs.
   - Default Hugging Face Spaces and Storage Buckets to `private=True`. Avoid inbound reverse tunnels (`ngrok`, `cloudflared`, Gradio `share=True`) on Colab VMs.
   - Do **not** use Hugging Face ZeroGPU (`@spaces.GPU`), as ZeroGPU quota is reserved for another project.

---

## 2. Repository Structure (`Manga-Translator-OCR` / `Manga-Colorization` Convention)

```text
manga-anime-studio/
├── README.md                              # HF Space YAML header (sdk: gradio, app_file: main/app.py) + docs
├── PLAN.md                                # This harness specification
├── pyproject.toml                         # Root local dev, test & google-colab-cli orchestrator deps (uv)
├── requirements.txt                       # Lightweight HF CPU Basic Space deps (gradio, huggingface_hub, google-colab-cli, pydantic, Pillow)
├── .env.example                           # HF_SPACE_ID, HF_TOKEN, HF_BUCKET_ID, APP_PASSWORD, COLAB_ADC_BASE64, CU_RATE_*
├── .gitignore                             # Ignores .env, manga_testing/, output/, weights/, __pycache__/
├── .gitattributes                         # LFS rules for optional static binary assets
│
├── main/                                  # Everything deployed to the HF Space & shipped to remote Colab VMs
│   ├── __init__.py
│   ├── app.py                             # Gradio Space UI: password auth, mobile-friendly ZIP upload, Storyboard Director, live status
│   ├── config.py                          # Env & typed settings (COLAB_BACKEND=off|l4|a100|hybrid, timeouts, CU rates)
│   ├── contracts.py                       # Pydantic v2 schemas (ChapterManifest, PanelRecord, JobRecord, StageTelemetry)
│   ├── archive.py                         # Safe ZIP/CBZ reader: natural sort, unicode/brackets, cover detection
│   ├── storage.py                         # Pluggable FolderStorage (local/tests) & HFBucketStorage / GCS adapter
│   ├── colab_bridge.py                    # Runs on HF CPU Space (or local CLI): wraps `google-colab-cli --auth=adc` lifecycle
│   ├── colab_remote_worker.py             # Runs ON the Colab GPU VM: bootstraps worker_envs, runs stages, syncs bucket, dead-man unassign
│   ├── worker_envs/                       # Isolated uv environments bootstrapped on the Colab VM per stage group
│   │   ├── bootstrap_remote.sh            # Installs uv + creates/caches 4 stage venvs on Colab VM (/content/envs)
│   │   ├── download_weights.py            # Selective disk-aware huggingface_hub snapshot_download manager
│   │   ├── vision_prep/pyproject.toml     # Magi v2, ogkalu RT-DETR bubble detector, comic-text-detector, LaMa, Cobra
│   │   ├── vlm_tts/pyproject.toml         # Qwen2.5-VL-7B-abliterated, qwen-tts, index-tts
│   │   ├── video_gen/pyproject.toml       # EchoMimicV3, Wan2.2 (TI2V-5B / S2V-14B / A14B), LongCat-Avatar-1.6
│   │   └── audio_post/pyproject.toml      # MMAudio, RIFE, faster-whisper, open_clip_torch, ffmpeg wrappers
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── s1_layout.py                   # Magi v2 reading-order panels, OCR, chapter-wide character clustering
│   │   ├── s2_inpaint.py                  # RT-DETR bubble boxes + bounded flood-fill + AnimeMangaInpainting LaMa
│   │   ├── s3_colorize.py                 # Cobra reference-guided colorization + divisible-by-32 aspect router
│   │   ├── s4_director.py                 # Qwen2.5-VL-7B-Instruct-abliterated motion, camera, emotion & SFX JSON
│   │   ├── s5_voice.py                    # Qwen3-TTS VoiceDesign 5s anchors -> IndexTTS-2.5 emotional stems
│   │   ├── s6a_dialogue_anim.py           # Adapters: EchoMimicV3-Flash | Wan2.2-S2V-14B | LongCat-Avatar-1.6
│   │   ├── s6b_action_anim.py             # Adapters: Wan2.2-TI2V-5B | Wan2.2-I2V-A14B | FLF2V / ToonCrafter
│   │   └── s7_mastering.py                # MMAudio foley + RIFE 24fps + FFmpeg sidechain ducking & .ass mux
│   ├── assets/
│   │   ├── voice_archetypes.json          # 12 diverse anime voice prompts + 8D IndexTTS-2.5 emotion presets
│   │   ├── vlm_director_prompt.md         # System prompt & strict JSON schema instructions for Stage 4 VLM
│   │   └── scenes/                        # Optional anime color reference palettes for 0-cover archives
│   ├── vendor/                            # Minimal vendored inference helpers for non-PyPI model repos
│   └── scripts/
│       ├── __init__.py
│       ├── auth_colab_adc.py              # One-time local helper: guides gcloud ADC login & prints COLAB_ADC_BASE64
│       ├── ui_dev.py                      # Local UI runner with fake GPU pipeline & FolderStorage (password "dev")
│       ├── deploy_space.py                # Uploads README.md, requirements.txt, and main/** to private HF Space
│       ├── benchmark.py                   # Dispatches 12-panel Phase 0 benchmark to Colab L4 / A100 via colab_bridge
│       └── compare_runs.py                # Whisper WER, CLIP drift, hstack A/B MP4s, voice_matrix.html & summary.md
│
├── tests/                                 # Offline unit & contract tests (`uv run pytest`, mocked colab CLI + fake GPU)
│   ├── conftest.py
│   ├── test_archive_and_storage.py
│   ├── test_colab_bridge.py               # Verifies single-VM mutex, detached exec polling, backoff & finally teardown
│   ├── test_contracts_and_frame_math.py
│   ├── test_bubble_mask_refinement.py
│   └── test_ffmpeg_filtergraphs.py
│
├── manga_testing/                         # (git-ignored) Local 12-panel benchmark fixture pack & test CBZs
└── output/                                # (git-ignored) output/benchmarks/<run_id>/ clips, grids, summary.md
```

---

## 3. Automated `google-colab-cli` Bridge Architecture (`main/colab_bridge.py`)

### 3.1 One-Time Credential Provisioning (`main/scripts/auth_colab_adc.py`)
Provide a developer helper script run **once** on a laptop during initial setup:
1. Executes (or prints) the exact 4-scope Application Default Credentials command required by `colab.research.google.com`:
   ```bash
   gcloud auth application-default login \
     --scopes=openid,[https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory](https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory)
   ```
2. Reads `~/.config/gcloud/application_default_credentials.json`, validates that `refresh_token` and `colaboratory` scope exist, runs `colab --auth=adc sessions` to confirm HTTP 200 auth, and outputs `COLAB_ADC_BASE64=...` ready to paste into `.env` and Hugging Face Space Secrets.

### 3.2 Headless Space Hydration & CLI Flags
At startup in `main/colab_bridge.py`:
- Decode `COLAB_ADC_BASE64` into `/tmp/colab_adc.json` (`os.chmod(..., 0o600)`) and set `os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "/tmp/colab_adc.json"`.
- Isolate CLI session state per dispatcher using `--config /tmp/colab_cli_state/sessions.json`.
- Pass `--auth=adc` on **every** `colab` invocation so the CLI bypasses OS GUI keyrings (`gnome-keyring` / `SecretService` are absent inside HF Space Docker containers).

### 3.3 Detached Execution, Short-Poll Watchdog & Dual Teardown (Anti-Timeout + Anti-Ban)
Because `colab run` / `colab exec` defaults to a 30-second output timeout and long-lived idle WebSockets can drop silently over 30–45 minute renders, `ColabBridge` must follow a 5-step lifecycle:
1. **Single-Worker Mutex & Sequential Queueing:**
   - Enforce a global `threading.Lock()` (`MAX_CONCURRENT_COLAB_VMS = 1`). When jobs arrive in `storage`, one background dispatcher thread wakes up. If a worker is already active, newly uploaded `.zip` chapters simply join the bucket queue and get processed by the *same* active Colab VM before teardown.
2. **Provisioning with Polite Backoff & Optional Tier Fallback:**
   - Allocate runtime via:
     - L4: `colab --auth=adc --config <cfg> new -s <sess_id> --gpu L4` (L4 is single-shape; `--high-mem` is ignored).
     - A100: `colab --auth=adc --config <cfg> new -s <sess_id> --gpu A100 --high-mem`.
   - If Colab capacity is temporarily unavailable, back off exponentially (`30s -> 90s -> 180s`, max 3 retries) and, if `COLAB_ALLOW_TIER_FALLBACK=true`, fall back from `A100` to `L4` rather than hammering the assignment endpoint.
3. **Bundle Upload & Detached Remote Launch:**
   - Pack `main/` into `/tmp/main_bundle.tar.gz`, push via `colab --auth=adc --config <cfg> upload -s <sess_id> /tmp/main_bundle.tar.gz /content/main_bundle.tar.gz`.
   - Start `main.colab_remote_worker` **detached** inside a bounded remote Linux `timeout` (`MAX_REMOTE_SECONDS=10800`) writing logs to `/content/worker.log` and PID/exit code to `/content/worker.status`, returning control immediately to the CLI call.
4. **Short-Poll Health Loop (`--timeout 45`):**
   - Every `35s`, run a lightweight `colab --auth=adc --config <cfg> exec -s <sess_id> --timeout 45` probe that tails new lines from `/content/worker.log`, refreshes `/content/space_heartbeat.ts` on the VM, and checks `/content/worker.status`. Meanwhile, the Gradio UI reads rich per-panel thumbnails/progress directly from `storage` (`jobs/<job_id>/status.json`).
5. **Dual Teardown Guarantee (`colab stop` + Remote Self-Unassign):**
   - **Space-Side `finally:`:** Whether the queue succeeds, errors, or times out, execute `colab --auth=adc --config <cfg> stop -s <sess_id>` (with up to 2 retries) and verify session removal via `colab --auth=adc --config <cfg> sessions`.
   - **Colab-Side Dead-Man's Switch:** Inside `main/colab_remote_worker.py`, a watchdog thread checks `/content/space_heartbeat.ts` and idle queue state; if the queue is empty or the HF Space stops heartbeating for `600s` (e.g., Space container rebooted), the remote script flushes logs to the bucket and calls `from google.colab import runtime; runtime.unassign()`.

---

## 4. Candidate Model, Repository & Weight Manifest

*(Typical disk and peak VRAM ranges below vary with target resolution, sequence length, and quantization.)*

| Stage | Module in `main/pipeline/` | GitHub Repo | Hugging Face Weight Repo ID | Typical Disk / Peak VRAM | Integration Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **S1** | `s1_layout.py` | `ragavsachdeva/magi` | `ragavsachdeva/magiv2` (+ optional `magiv3`) | ~2.5 GB / ~3.5 GB | `trust_remote_code=True`; pass `.convert("L").convert("RGB")` arrays |
| **S2-A** | `s2_inpaint.py` (Detector) | `dmMaze/comic-text-detector` + `transformers` RT-DETR | `ogkalu/comic-text-and-bubble-detector` + `mayocream/comic-text-detector` | ~0.5 GB / ~1.8 GB | Combine RT-DETR `0: bubble` & `2: text_free` boxes with stroke polygons + flood-fill |
| **S2-B** | `s2_inpaint.py` (Inpainter) | `advimman/lama` | `dreMaz/AnimeMangaInpainting` (`lama_large_512px.ckpt`) | ~0.2 GB / ~2.0 GB | MIT; heals manga screentones and ink linework |
| **S3** | `s3_colorize.py` | `zhuang2002/Cobra` | `JunhaoZhuang/Cobra` + `PixArt-alpha/PixArt-XL-2-1024-MS` | ~12 GB / ~7–9 GB | Bootstrap chunk-0/character refs when archive lacks color covers |
| **S4** | `s4_director.py` | `huggingface/transformers` | `huihui-ai/Qwen2.5-VL-7B-Instruct-abliterated` | ~15.5 GB / ~9.5–16 GB | Abliterated refusal vectors; processes mature/NSFW panels locally |
| **S5-A** | `s5_voice.py` (Voice Design) | `QwenLM/Qwen3-TTS` (`qwen-tts`) | `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | ~4.2 GB / ~5 GB | Apache-2.0; generates unique 5s 24 kHz character anchor `.wav`s |
| **S5-B** | `s5_voice.py` (Acting TTS) | `index-tts/index-tts` | `IndexTeam/IndexTTS-2.5` | ~5.5 GB / ~6.5 GB | `from indextts.infer_v2_5 import IndexTTS2`; pass `use_qwen_emo=True` |
| **S6A-1** | `s6a_dialogue_anim.py` | `antgroup/echomimic_v3` | `BadToBest/EchoMimicV3` (`echomimicv3-flash-pro`) | ~9 GB / ~12–14 GB | L4 candidate; 8-step Flash mode up to `768x768`, mask-free |
| **S6A-2** | `s6a_dialogue_anim.py` | `Wan-Video/Wan2.2` | `Wan-AI/Wan2.2-S2V-14B` | ~32 GB / ~22–45 GB | Runs on 24 GB L4 via `--offload_model True --convert_model_dtype` |
| **S6A-3** | `s6a_dialogue_anim.py` | `meituan-longcat/LongCat-Video` | `meituan-longcat/LongCat-Video-Avatar-1.6` + `LongCat-Video` (`vae/`) | ~29 GB (selective INT8) / ~24–52 GB | MIT; selective INT8 pull only (skip full 77 GB); check >=30 GB host RAM |
| **S6B-1** | `s6b_action_anim.py` | `Wan-Video/Wan2.2` | `Wan-AI/Wan2.2-TI2V-5B` | ~15 GB / ~16–22 GB | Apache-2.0; 720p (`1280*704` / `704*1280`) @ 24 FPS on L4 or A100 |
| **S6B-2** | `s6b_action_anim.py` | `Wan-Video/Wan2.2` | `Wan-AI/Wan2.2-I2V-A14B` | ~36 GB / ~42–60 GB | Apache-2.0; A100 contender to measure MoE quality gain over `TI2V-5B` |
| **S7** | `s7_mastering.py` | `hkchengrex/MMAudio` | `hkchengrex/MMAudio` | ~3.5 GB / ~4 GB | PyTorch 2.5.1+, `pyav`; supply anti-speech negative prompt |

---

## 5. Shared Data Contracts (`main/contracts.py`)

Each stage runs inside its own isolated `uv` environment on the remote Colab VM (`/content/envs/{vision_prep,vlm_tts,video_gen,audio_post}`), reading and atomically updating `manifest.json` (`manifest.json.tmp` -> `os.replace`) so GPU VRAM and host RAM release cleanly at every stage boundary.

```python
from typing import Literal, Optional
from pydantic import BaseModel, Field

class DialogueLine(BaseModel):
    line_id: str
    speaker_cluster_id: str            # e.g., "char_01", "narrator", "unknown_02"
    bubble_bbox_xyxy: list[int]
    speaker_face_xyxy: Optional[list[int]] = None
    speaker_body_xyxy: Optional[list[int]] = None
    raw_ocr_text: str
    spoken_text: str
    lang: Literal["EN", "JA", "ZH"] = "EN"
    # IndexTTS-2.5 8D order: [happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]
    emo_vector: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8])
    emo_text: str = "calm steady anime delivery"
    duration_factor: float = 1.0       # 0.5 to 2.0
    audio_path: Optional[str] = None
    audio_duration_sec: Optional[float] = None

class PanelRecord(BaseModel):
    panel_id: str
    page_name: str
    page_index: int
    reading_order: int
    panel_bbox_xyxy: list[int]
    raw_crop_path: str
    bubble_mask_path: Optional[str] = None
    cleaned_path: Optional[str] = None
    colored_norm_path: Optional[str] = None
    target_resolution: tuple[int, int] = (1280, 704)  # Multiples of 32
    aspect_strategy: Literal["landscape_pad", "portrait_pad", "smart_crop_pan"] = "landscape_pad"
    scene_type: Literal[
        "single_speaker", "multi_speaker", "offscreen_dialogue", "pure_action", "transition_pair"
    ] = "pure_action"
    transition_next_panel_id: Optional[str] = None
    visual_motion_prompt: str = ""
    negative_motion_prompt: str = (
        "speech bubbles, text overlay, watermark, 3d render, photorealistic, deformed jaw, extra fingers"
    )
    camera_motion: Literal["static", "push_in", "pull_out", "pan_lr", "pan_tb", "shake"] = "static"
    sfx_prompt: str = ""
    dialogue_lines: list[DialogueLine] = Field(default_factory=list)
    target_fps: int = 24
    target_frames: int = 81            # Satisfies DiT frame constraint F = 4k + 1
    raw_video_path: Optional[str] = None
    final_panel_clip_path: Optional[str] = None

class StageTelemetry(BaseModel):
    run_id: str
    gpu_name: str
    vram_total_gb: float
    sys_ram_total_gb: float
    stage_name: str
    model_variant: str
    panels_processed: int
    wall_time_sec: float
    peak_vram_allocated_gb: float
    peak_vram_reserved_gb: float
    peak_sys_ram_gb: float
    oom_recovered: bool = False
```

---

## 6. Pipeline Stage Engineering Specifications (`main/pipeline/`)

1. **`s1_layout.py` (Archive Unpack & Magi v2 Diarization):** Unpack `.zip`/`.cbz` in natural page order; run `ragavsachdeva/magiv2` chapter-wide prediction for RTL/LTR panel order, OCR lines, character clusters, and speaker-to-bubble links (`"narrator"` for tail-less narration boxes).
2. **`s2_inpaint.py` (RT-DETR Bubble Boxes + Flood-Fill + LaMa):** Combine `ogkalu/comic-text-and-bubble-detector` (`0: bubble`, `2: text_free`) and `comic-text-detector` stroke masks with bounded interior flood-fill (`area < 0.42 * panel_area`) + `7px` morphological dilation so speech-bubble outlines disappear completely; heal line art with `dreMaz/AnimeMangaInpainting` (`lama_large_512px.ckpt`).
3. **`s3_colorize.py` (Cobra Reference Colorization & Divisible-by-32 Framing):** Reuse `Manga-Colorization` reference bootstrapping (`JunhaoZhuang/Cobra`) with `--ablation-bw` benchmark flag; route panels into `1280x704` / `704x1280` / `768x768` (or 480p equivalents) using border outpainting/padding or `"smart_crop_pan"` for extreme strips.
4. **`s4_director.py` (Local Uncensored VLM Director):** Run `huihui-ai/Qwen2.5-VL-7B-Instruct-abliterated` to assign distinct voice archetypes from `main/assets/voice_archetypes.json`, classify `scene_type` (routing faceless `"offscreen_dialogue"` panels to Action I2V rather than lip-sync), and emit cel-anime motion prompts, camera tags, SFX prompts, and 8D `emo_vector` arrays.
5. **`s5_voice.py` (Cast Voice Design + Emotional Dubbing):** Synthesize one 5s neutral anchor `.wav` per character cluster via `Qwen3-TTS-12Hz-1.7B-VoiceDesign` (`-18 LUFS`), unload, then synthesize all lines via `IndexTeam/IndexTTS-2.5` (`use_qwen_emo=True`, `use_random=False`); pad lead/tail silence to match `target_frames = 4k + 1` at `24 FPS`.
6. **`s6a_dialogue_anim.py` & `s6b_action_anim.py` (Pluggable Video Backends):**
   - Dialogue: `echomimic_v3_flash` (L4 fast), `wan22_s2v_14b` (L4 offloaded / A100), `longcat_avatar_1_6` (selective ~29 GB INT8, multi-speaker bbox support).
   - Action: `wan22_ti2v_5b` (L4 & A100 baseline), `wan22_i2v_a14b` (A100 MoE contender), `transition_flf2v` (`ToonCrafter` / `Wan2.1-FLF2V-14B`).
7. **`s7_mastering.py` (MMAudio Foley, RIFE & Sidechain FFmpeg Mux):** Run `hkchengrex/MMAudio` with `negative_prompt="speech, talking, human voice, vocals, singing, music, radio"`, normalize to `24 FPS`, duck foley under voice via FFmpeg `sidechaincompress`, burn/attach `.ass` subtitles, and encode `H.264 yuv420p -crf 18 / AAC 192k`.

---

## 7. CLI Entrypoints, Phase 0 Benchmark Matrix & Decision Rubric

All workflows execute from the repository root without opening a browser notebook:

```bash
cp .env.example .env
uv run python -m main.scripts.auth_colab_adc                                      # One-time setup: mints COLAB_ADC_BASE64
uv run pytest                                                                     # Offline unit tests (mocked colab CLI + fake GPU)
uv run python -m main.scripts.ui_dev                                              # Local Gradio UI with fake animator (password "dev")
uv run python -m main.scripts.benchmark --pack manga_testing/benchmark_12 --gpu L4
uv run python -m main.scripts.benchmark --pack manga_testing/benchmark_12 --gpu A100
uv run python -m main.scripts.compare_runs --l4 output/benchmarks/l4 --a100 output/benchmarks/a100
uv run python -m main.scripts.deploy_space                                        # Uploads README.md, requirements.txt, and main/**
```

### Phase 0 Hardware Selection Guide (Illustrative Bounds to Check Against Measured Runs)
- **12-Panel Stress Pack (`manga_testing/benchmark_12/`):** 3 single-speaker emotional close-ups, 3 two-speaker arguments, 3 high-velocity action / tall-strip panels, and 3 mature/NSFW panels.
- **Automated Metrics (`compare_runs.py`):** VLM refusal rate, `faster-whisper` WER on emotional lines, speaker embedding separation across cast, OpenCLIP start-to-end character stability, `ffmpeg hstack` A/B MP4 grids, `voice_matrix.html`, and projected Compute Units per 65-panel chapter in `output/benchmarks/<run_id>/summary.md`.
- **Decision Rubric:**
  - **Pure L4 Profile (~1.3–2.4 CUs / 65-panel chapter):** Select when `EchoMimicV3-Flash` + `Wan2.2-TI2V-5B` maintains clean 2D mouths and line stability and A100 yields only minor visual differences.
  - **Hybrid Two-Stage Profile (~3.2–5.2 CUs / chapter):** Select when `LongCat-Avatar-1.6` / `Wan2.2-A14B` noticeably improves multi-speaker acting and linework, running Stages 1–5 on an L4 session (or pausing for optional Storyboard Director edits) before launching an A100 session strictly for Stage 6–7 video rendering.
  - **Pure A100 Profile (~4.5–7.5 CUs / chapter):** Select when single-VM execution finishes a 65-panel chapter roughly 3.2x+ faster than L4 while delivering clearly better animation fidelity.

---

## 8. Sequential Harness Milestones

- [ ] **M1 — Sibling Repo Inspection, Root + `main/` Skeleton & `ColabBridge` Unit Tests:** Inspect `Manga-Colorization` / `Manga-Translator-OCR` conventions; create `pyproject.toml`, `requirements.txt`, `main/config.py`, `main/contracts.py`, `main/archive.py`, `main/storage.py`, `main/colab_bridge.py`, `main/scripts/auth_colab_adc.py`, and `tests/`. Confirm `uv run pytest` passes offline.
- [ ] **M2 — Remote Worker Bootstrap & Stages 1–3 (`s1_layout`, `s2_inpaint`, `s3_colorize`):** Implement `main/colab_remote_worker.py`, `main/worker_envs/*`, Magi v2 diarization, RT-DETR + flood-fill LaMa cleanup, and Cobra colorization. Verify via a fast remote L4 smoke test through `colab_bridge.py`.
- [ ] **M3 — Uncensored VLM Director & Anime Voice Matrix (`s4_director`, `s5_voice`):** Implement `Qwen2.5-VL-7B-Instruct-abliterated` routing and `Qwen3-TTS VoiceDesign` -> `IndexTTS-2.5` emotional dubbing with `4k + 1` frame alignment; generate `voice_matrix.html`.
- [ ] **M4 — Pluggable Video Adapters & Foley Mastering (`s6a`, `s6b`, `s7`):** Implement `EchoMimicV3-Flash`, `Wan2.2-S2V-14B`, `LongCat-Avatar-1.6`, `Wan2.2-TI2V-5B`, `Wan2.2-I2V-A14B`, `MMAudio`, and FFmpeg sidechain mastering.
- [ ] **M5 — Automated CLI Benchmark (L4 vs. A100) & Gate Review:** Run `main/scripts/benchmark.py` against `--gpu L4` and `--gpu A100`, generate `summary.md` + side-by-side MP4 grids via `compare_runs.py`, confirm clean VM teardown via `colab --auth=adc sessions`, and **pause for hardware sign-off** before finalizing `main/app.py` and `deploy_space.py`.
