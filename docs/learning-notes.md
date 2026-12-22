# Learning notes

One "Explain it to me" section per phase. Read the code next to each section.

---

## Phase 1: Foundation

### Concepts

**Prefill vs decode.** Generating text has two stages. *Prefill* runs the whole prompt through
the model in one parallel pass and produces the first new token. *Decode* then generates one
token at a time. Prefill is compute-bound (big matrix multiplies on many tokens at once).
Decode is memory-bound (each step moves all the weights through the GPU to produce one
token).

**KV cache.** Attention needs the keys and values of every previous token. Without a cache you
would recompute them at each step. With a cache you compute them once, store them, and each
decode step only processes the newest token. Cost: memory that grows with sequence length
(measured in Phase 3).

**The metrics.**
- TTFT: time to first token = prefill time (plus picking the token).
- TPOT: average time of each decode step after the first token.
- tokens/sec: generated tokens divided by total time (prefill included).
- Peak GPU memory: `torch.cuda.max_memory_allocated()`, which includes the weights.

**Why warm up, repeat, take the median.** The first call is slow (CUDA kernels, allocator,
cuBLAS setup). Single runs are noisy. The median ignores a one-off stall, where the mean would
be dragged by it. We keep every raw repeat in the results so the spread is visible.

**Why `cuda.synchronize()`.** GPU calls are asynchronous: Python returns before the GPU is
done. Reading the clock without synchronizing measures queueing time, not compute time.

**Perplexity.** `exp(average negative log-likelihood per token)`. It answers "how surprised is
the model by real text?". Lower is better. A model guessing uniformly over a vocabulary of V
tokens has perplexity about V (our random-weights test model shows this).

### How the code implements it

| Idea | Where |
|---|---|
| Strict YAML config (typos fail) | `src/inferscope/config.py` |
| Hand-written cached greedy decode, timed per step | `src/inferscope/generation.py` (`decode_ids`) |
| TTFT/TPOT/tok-s definitions, warmup + median | `src/inferscope/metrics/timing.py` |
| Peak GPU memory (None on CPU, never a fake 0) | `src/inferscope/metrics/memory.py` |
| Exact match, JSON validity, perplexity | `src/inferscope/metrics/quality.py` |
| Fixed eval set + scoring | `data/eval_set.jsonl`, `src/inferscope/evaluate.py` |
| One atomic JSON file per run | `src/inferscope/results.py` |
| Environment capture (GPU, driver, versions) | `src/inferscope/env.py` |
| FP16 on GPU / FP32 on CPU, refuse BF16 on T4 | `src/inferscope/loaders/hf.py` |

Correctness check worth knowing: `tests/test_timing.py::test_decode_ids_matches_hf_generate_greedy`
proves our own decode loop produces the same tokens as HuggingFace `generate()`.

### Interview questions

1. **Why did you write your own decode loop instead of calling `generate()`?**
   `generate()` returns only the finished text, so you can't see when the first token appeared
   or how long each step took. A manual loop gives TTFT and TPOT, makes the KV cache visible,
   and is where custom samplers plug in. I verified it matches `generate()` for greedy decoding.

2. **What is the difference between TTFT and TPOT, and what dominates each?**
   TTFT is the prefill pass over the whole prompt, so it grows with prompt length and is
   compute-bound. TPOT is one decode step reusing the KV cache, mostly bound by reading the
   weights from memory, so it is roughly constant per token.

3. **Why do you need `torch.cuda.synchronize()` when timing?**
   CUDA kernels launch asynchronously. Without a synchronize, the timer stops when the work is
   queued, not finished, so timings come out too small and misleading.

4. **Why median instead of mean, and why warm up?**
   First runs include one-off costs (kernel loading, allocator growth) and any run can hit a
   stall. Discarding warmup runs and taking the median over repeats gives a stable estimate
   that isn't skewed by outliers.

5. **What does `max_memory_allocated` measure, and why can it differ from `nvidia-smi`?**
   It is the peak of memory held by live tensors in PyTorch's allocator, including the weights
   when they were loaded before the reset. `nvidia-smi` also counts the CUDA context and blocks
   the caching allocator holds but isn't currently using, so it reads higher.

---

*Notes on Phase 1 choices you may be asked about:* torch is a version range (Colab ships its own
CUDA build) while everything else is pinned exactly; the exact torch version is saved in every
results row. The smoke model is `hf-internal-testing/tiny-random-gpt2` because the more
famous `sshleifer/tiny-gpt2` only ships a pickle checkpoint that current torch refuses to load
by default (pickle files can run arbitrary code when loaded).
