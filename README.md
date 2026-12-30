# Manga-to-Anime Episode Studio

Automated web-and-worker application that converts raw manga archives (`.zip` / `.cbz`) into 2D animated videos with multi-character anime voice acting, audio-driven lip and upper-body motion, multi-panel action motion, synchronized foley SFX, and styled `.ass` subtitles.

The Gradio app runs on a private Hugging Face `CPU Basic` Space and drives ephemeral Google Colab GPU runtimes (`L4` / `A100`) programmatically via `google-colab-cli --auth=adc`.

See [PLAN.md](PLAN.md) for the full architecture, stage specifications, data contracts, and milestone roadmap.

## Local Setup

```bash
uv sync
cp .env.example .env
```

## Planned Commands (see `PLAN.md`)

```bash
uv run python -m main.scripts.auth_colab_adc                                # One-time setup: mint COLAB_ADC_BASE64
uv run pytest                                                               # Offline unit & contract tests
uv run ruff check main tests                                                # Lint check
uv run python -m main.scripts.ui_dev                                        # Local Gradio UI with fake pipeline (password "dev")
uv run python -m main.scripts.benchmark --pack manga_testing/benchmark_12 --gpu L4
uv run python -m main.scripts.benchmark --pack manga_testing/benchmark_12 --gpu A100
uv run python -m main.scripts.compare_runs --l4 output/benchmarks/l4 --a100 output/benchmarks/a100
uv run python -m main.scripts.deploy_space                                  # Upload README.md, requirements.txt, main/**
```
