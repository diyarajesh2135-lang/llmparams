# InferScope

A lab for measuring how decoding settings and inference optimisations change an LLM's
speed, memory and output quality.

> **Status: Phase 1 (foundation).** No benchmark results are published yet. Every number
> that appears in this README will come from a real run saved in `results/`.

## Quick start (CPU, tiny model)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
python -m inferscope run --config configs/smoke_tiny.yaml
```

The smoke config uses `hf-internal-testing/tiny-random-gpt2` (randomly initialised, under 1 MB). It checks that
the plumbing works. **Its timings and accuracy say nothing about real models.**

## GPU runs

GPU experiments run from Colab/Kaggle notebooks in `notebooks/`, which install this repo
and call the same CLI.

Documented hardware constraint: the free Colab T4 is an older GPU. Use FP16 (no BF16) and
do not rely on FlashAttention-2.

