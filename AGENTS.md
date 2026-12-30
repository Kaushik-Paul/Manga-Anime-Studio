# AGENTS.md

Guide for coding agents working on `manga-anime-studio`. `CLAUDE.md` imports this file; edit `AGENTS.md`, not `CLAUDE.md`.
The full technical architecture, model manifest, Pydantic contracts, and sequential milestones (M1–M5) live in `PLAN.md`.

## Hard Rules

1. **Inspect sibling repos before writing shared boilerplate.** Mirror proven conventions from `../Manga-Colorization` and `../Manga-Translator-OCR` for `main/archive.py`, `main/storage.py`, `main/scripts/deploy_space.py`, password cookie auth, and isolated Colab execution.
2. **Never run GPU/ML models locally.** The developer's laptop has no GPU and 15 GB RAM. Local commands are CPU-only and light (`pytest`, `ruff`, `ui_dev` with fake pipeline, `google-colab-cli` orchestration). All model downloads and inference run exclusively on remote Colab GPU VMs.
3. **Strict root vs. `main/` boundary.**
   - All runtime code, pipeline stages, Colab bridge/worker, worker venv specs (`main/worker_envs/`), assets, vendor wrappers, and CLI scripts live under `main/`.
   - Project root holds only metadata, `PLAN.md`, `README.md`, `pyproject.toml`, `requirements.txt`, `.env.example`, `tests/`, and git-ignored `manga_testing/` and `output/`.
   - `main/scripts/deploy_space.py` uploads strictly `["README.md", "requirements.txt", "main/**"]` to a private Hugging Face Space (`private=True`), injecting the HF Space YAML header on upload so `README.md` stays clean for GitHub.
4. **Zero-laptop automated Colab execution (`google-colab-cli`).**
   - Never require manual `.ipynb` notebooks or browser scraping (Playwright/Selenium/Puppeteer).
   - Always pass `--auth=adc` and an isolated `--config` path to `colab`, backed by `GOOGLE_APPLICATION_CREDENTIALS` hydrated from `COLAB_ADC_BASE64`.
   - Enforce a single active Colab VM (`MAX_CONCURRENT_COLAB_VMS = 1`), detached remote execution with short-poll watchdogs (`--timeout 45`), and dual teardown (`finally: colab stop` + remote dead-man `runtime.unassign()`).
5. **Phase 0 benchmark gate.** Complete M1–M5 (modular pipeline + offline tests + automated L4 vs. A100 benchmark + `summary.md` & side-by-side MP4 comparison) and pause for hardware sign-off before rolling out the full Phase 1–2 UI queue.
6. **Privacy & cost safety.**
   - All OCR, VLM, colorization, TTS, video, and SFX models run locally on the Colab GPU VM from open weights (no external moderated LLM/VLM/TTS APIs).
   - Default HF Spaces and storage buckets to `private=True`. Never open inbound reverse tunnels (`ngrok`, `cloudflared`, Gradio `share=True`) on Colab VMs.
   - Never use Hugging Face ZeroGPU (`@spaces.GPU`); ZeroGPU quota is reserved for `Manga-Colorization`.
7. **Secrets never leave `.env` or Space secrets.** Never commit `.env`, `manga_testing/*`, `output/*`, or print secrets into logs, commits, PRs, or command-line arguments.
8. **Code style & checks.**
   - `from __future__ import annotations` at the top of every Python module.
   - Type hints throughout; Pydantic v2 models in `main/contracts.py`.
   - Use `logging.getLogger(__name__)` (no `print()` in library code).
   - Run `uv run pytest` and `uv run ruff check main tests` before committing.

## Development Workflow

```bash
uv sync
uv run pytest
uv run ruff check main tests
```

- Start at **M1** in `PLAN.md` (`main/config.py`, `main/contracts.py`, `main/archive.py`, `main/storage.py`, `main/colab_bridge.py`, `main/scripts/auth_colab_adc.py`, and offline `tests/`).
- Keep PRs small and focused (one concern per PR), merged sequentially to `master`.
