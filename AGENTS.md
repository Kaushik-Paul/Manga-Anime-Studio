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

## Pull Requests and Releases

- **Split every task into several small PRs instead of one big PR.** Each PR covers one logical concern (e.g., contracts/config, storage/archive, Colab bridge, a single pipeline stage, or UI wiring) and works on its own with passing tests and lint.
- **Branch from `master`** (`feat/...`, `fix/...`, `docs/...`, `chore/...`) unless a PR depends on another unmerged PR. If stacking:
  - Branch from the lower PR's branch, set that branch as the PR's base, and note the stack in the PR description.
  - When merging the lower PR, do **not** delete its branch before retargeting the stacked PR to `master` (`gh pr edit <n> --base master`), because GitHub closes a PR whose base branch is deleted. Merge the lower PR without `--delete-branch`, retarget, then delete the branch.
- **Auto-merge every PR into `master` yourself** as soon as it is open and checks pass (`uv run pytest` and `uv run ruff check main tests`). Do not wait for a review or ask first:
  - `git checkout master && git pull`
  - Branch, implement, verify (`uv run pytest && uv run ruff check main tests`), commit, push, `gh pr create`
  - Merge immediately (`gh pr merge <n> --merge --delete-branch`, or omit `--delete-branch` when a stacked PR depends on it), then `git checkout master && git pull`
  - Merge stacked PRs in order, lowest first.
  - Report merged PR numbers and a one-line summary for each to the user.
- **Deploy once at the end** of a task (when Phase 1–2 Space deployment is active), from a clean, up-to-date `master` — never after each intermediate PR.

The GitHub repo is `Kaushik-Paul/manga-anime-studio` (private), default branch `master`.

## Development Workflow

```bash
uv sync
uv run pytest
uv run ruff check main tests
```

- Start at **M1** in `PLAN.md` (`main/config.py`, `main/contracts.py`, `main/archive.py`, `main/storage.py`, `main/colab_bridge.py`, `main/scripts/auth_colab_adc.py`, and offline `tests/`).
