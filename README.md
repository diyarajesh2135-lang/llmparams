# InferScope

A lab for measuring how decoding settings and inference optimisations change an LLM's
speed, memory and output quality.

> **Status: Phase 3 measured on a Colab T4; Phase 4 (speculative decoding) measured on a T4 (no speed-up); Phase 5 (batching + server) code done, GPU runs pending.** Every number in this
> README comes from a real run; the raw rows are in `docs/measured/`. Sampling has no GPU results yet.

## Quick start (CPU, tiny model)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,viz]"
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

## Quantization and KV cache (Modules 2 and 3)

INT8 and NF4 loading (bitsandbytes) needs a CUDA GPU, so those runs happen on Colab; the KV cache
lab also runs on CPU for checking correctness. See `notebooks/02_colab_quantization_kv.ipynb`.

```powershell
python -m inferscope run --config configs/quant_fp16_qwen15b.yaml   # also int8, nf4
python -m inferscope plot quantization --results <fp16.json> <int8.json> <nf4.json> --out charts
python -m inferscope run --config configs/kv_cache_qwen15b.yaml
python -m inferscope plot kv-cache --results <kv.json> --out charts
```

### Measured on a Colab T4 (2026-12-24)

Qwen2.5-1.5B-Instruct, FP16 compute, one run per config. Source rows:
`docs/measured/colab-t4-2026-12-24/results/`.

| config | peak mem GiB | perplexity | factual acc (n=50) | tok/s |
|---|---|---|---|---|
| float16 | 2.887 | 15.181 | 0.92 | 33.54 |
| int8 | 1.686 | 15.161 | 0.92 | 6.83 |
| nf4 | 1.143 | 16.384 | 0.94 | 22.82 |

INT8 and NF4 saved 41.6% and 60.4% of peak memory but were slower than FP16 here. The 0.94 vs 0.92
accuracy is one question in 50 and is noise. KV cache size matched the formula exactly from 512 to
4096 tokens (14.41 to 112.41 MiB). One run per config, one GPU, small eval set. Details and caveats:
`docs/learning-notes.md` (Phase 3). Interactive charts are the HTML files in
`docs/measured/colab-t4-2026-12-24/charts/` (open locally; GitHub does not render them).

Not done: GGUF/llama.cpp. A GPTQ checkpoint config exists but is untested.

## Speculative decoding (Module 4)

A small draft model (Qwen2.5-0.5B) guesses k tokens; the target (1.5B / 3B) checks them in one pass.
Greedy output is identical to the target alone. The experiment reports speed-up, acceptance rate and
the fraction of identical outputs per prompt type and k. Run on Colab:
`notebooks/03_colab_speculative.ipynb`.

```powershell
python -m inferscope run --config configs/spec_qwen15b_draft05b.yaml
python -m inferscope plot speculative --results <spec run>.json --out charts
```

### Measured on a Colab T4 (2026-12-25)

Draft Qwen2.5-0.5B-Instruct, FP16, greedy, up to 96 new tokens, 8 prompts per type. Rows:
`docs/measured/colab-t4-speculative-2026-12-25/results/`. Speed-up below 1.00x means slower.

| target | prompt type | k | speed-up | acceptance |
|---|---|---|---|---|
| 1.5B | extraction | 8 | 1.05x | 96.1% |
| 1.5B | extraction | 4 | 1.00x | 96.2% |
| 1.5B | open | 8 | 0.42x | 32.8% |
| 3B | extraction | 4 | 0.98x | 77.6% |
| 3B | open | 8 | 0.42x | 24.1% |

**Speculative decoding did not help in this setup:** 17 of 18 cells were slower than the target alone and
the best was break-even (1.05x). Acceptance varied a lot by prompt type (extraction high, open-ended low).
Greedy output was identical for the 1.5B target in every case but differed on 1-2 of 8 open-ended prompts
for the 3B target (FP16 rounding is my suspected cause, not confirmed). The full table, the likely
explanation (my inference, untested) and caveats are in `docs/learning-notes.md` (Phase 4).

## Batching and serving (Module 5)

Two parts. (1) A batching benchmark: N concurrent requests (1, 4, 8, 16) as one batch with HF `generate()`
(static batching) and with vLLM (continuous batching), same prompts and token counts, reporting tokens/s,
batch latency and TTFT. (2) An HTTP server with streaming, `/health` and Prometheus `/metrics`.

```powershell
python -m inferscope serve --model Qwen/Qwen2.5-0.5B-Instruct --chat-template --port 8000
python -m inferscope run --config configs/batching_hf_qwen15b.yaml    # notebooks/04 (Colab T4)
python -m inferscope run --config configs/batching_vllm_qwen15b.yaml  # notebooks/05 (separate runtime)
python -m inferscope plot batching --results <hf>.json <vllm>.json --out charts
```

Status: code and CPU tests done; the server was exercised for real on a tiny model. **No batching
results exist yet** (no GPU run), **vLLM has never been run here** (its calls are unverified), and the
**Dockerfile has never been built** (no Docker on the dev machine). The server serves one request at a
time; it does not batch.
