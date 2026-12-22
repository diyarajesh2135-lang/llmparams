# InferScope

A lab for measuring how decoding settings and inference optimisations change an LLM's
speed, memory and output quality.

> **Status: Phase 2 (sampling explorer) done; Phase 3 next.** No benchmark results are published yet. Every number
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


## Sampling explorer (Module 1)

Samplers (temperature, top-k, top-p, min-p, repetition/frequency/presence penalties) are
implemented from scratch in `src/inferscope/sampling/` and unit-tested against HuggingFace.

```powershell
# watch the top-10 candidates at each step and which ones each filter cuts
python -m inferscope trace --model Qwen/Qwen2.5-0.5B-Instruct --chat-template `
    --prompt "Write a haiku about rain" --temperature 1.0 --top-p 0.9 --html trace.html

# consistency / diversity / accuracy table across settings (run on a GPU)
python -m inferscope run --config configs/sampling_qwen15b.yaml
```

No sampling results are published here yet: the table must come from a real GPU run.
