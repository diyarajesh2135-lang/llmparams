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

---

## Phase 2: Sampling explorer

### Concepts

**From logits to a token.** The model outputs one raw score (logit) per vocabulary token.
`softmax` turns scores into probabilities. *Decoding* is the rule for choosing a token from
them. Greedy takes the maximum: deterministic, but can be dull or loop. Sampling draws from
the distribution: varied, but can pick unlikely tokens and derail.

**Temperature** divides the logits by T before softmax. T < 1 widens the gaps, so the top
token dominates (more predictable). T > 1 shrinks the gaps (more random). T = 0 is the limit
"always the top token" = greedy.

**Truncation filters** remove unlikely tokens (logit = -inf, so probability exactly 0 and the
rest renormalise):
- **top-k**: keep the k most likely tokens. A fixed count regardless of how confident the model is.
- **top-p (nucleus)**: keep the smallest set whose probabilities add up to p. The count adapts:
  1 token when the model is sure, many when it is unsure.
- **min-p**: keep tokens with probability >= min_p x P(best token). Also adapts, and needs no sort.

**Penalties** discourage loops. Repetition penalty (CTRL): divide positive logits / multiply
negative logits of already-seen tokens by the penalty (the sign split matters). Frequency penalty
(OpenAI): subtract `freq x count`. Presence penalty: subtract a flat amount once a token has
appeared.

**Order matters:** penalties -> temperature -> top-k -> top-p -> min-p -> softmax -> sample.
Because filtered tokens are -inf, each later stage sees the renormalised distribution left by
the earlier ones.

**Reproducible randomness.** Each sample gets its own seeded `torch.Generator`, so the same
config reproduces the same outputs without touching global RNG state.

**Experiment metrics.** Consistency = share of the repeats that equal the most common answer.
Diversity = distinct-n (unique n-grams / all n-grams, pooled across samples of one prompt).
Repetition rate = share of repeated trigrams inside one answer (looping). Accuracy = known
answer found in the first line of the output.

### How the code implements it

| Idea | Where |
|---|---|
| All logit transforms from scratch | `src/inferscope/sampling/processors.py` |
| Settings + validation | `src/inferscope/sampling/params.py` |
| Picks tokens, records the trace | `src/inferscope/sampling/sampler.py` |
| Sampler plugs into the Phase 1 decode loop | `generation.py` (`choose=` argument) |
| Text/HTML probability viewer | `src/inferscope/sampling/viewer.py`, `python -m inferscope trace ...` |
| Consistency / diversity / repetition | `src/inferscope/metrics/diversity.py` |
| 10-samples-per-setting experiment + table | `src/inferscope/modules/sampling_experiment.py` |

Correctness: `tests/test_sampling_processors.py` checks temperature, top-k, top-p, min-p,
repetition penalty and the chained pipeline against HuggingFace on identical logits
(exact tensor equality for the filters). HuggingFace has no frequency/presence penalty, so those
are tested against hand-computed values. Also tested: a greedy Sampler reproduces HF `generate()`,
and `top_k=1` equals greedy at any temperature.

### Commands

```powershell
python -m inferscope trace --model Qwen/Qwen2.5-0.5B-Instruct --chat-template --prompt "Write a haiku about rain" --temperature 1.0 --top-p 0.9 --html trace.html
python -m inferscope run --config configs/sampling_qwen15b.yaml   # on Colab T4
python -m inferscope report --result results/<file>.json          # reprint the table
```

### Interview questions

1. **Top-k vs top-p: what is the difference and when does each fail?**
   Top-k keeps a fixed number of tokens; top-p keeps a fixed amount of probability mass. With
   top-k = 40, a confident step still admits 39 junk tokens and an unsure step may cut good
   options. Top-p adapts: one token when the model is certain, many when it is not. Top-p can
   still admit a long flat tail when the distribution is very flat.

2. **What does temperature do mathematically, and why not just use T = 0?**
   Logits are divided by T before softmax, so low T sharpens and high T flattens the
   distribution. T = 0 would divide by zero, so it is defined as argmax (greedy). Greedy is fully
   deterministic, which is good for factual answers but repeats itself and can loop on open text.

3. **Why can you chain top-k, top-p and min-p, and does the order matter?**
   Removed tokens get logit -inf, so softmax renormalises over the survivors; each filter sees
   the distribution the previous one left. So order matters: top-p after top-k measures its mass
   over the top-k survivors. I use the HuggingFace order and test the chain against it.

4. **Why does repetition penalty treat positive and negative logits differently?**
   The goal is "make the token less likely". Dividing a positive logit by 1.2 lowers it, but
   dividing a negative logit by 1.2 would raise it (less negative). So negatives are multiplied
   instead. It is applied once per distinct token, whereas the frequency penalty scales with count.

5. **How did you verify your samplers were correct?**
   I compared each against the HuggingFace implementation on the same random logits
   (exact equality for the filters), tested properties (top-p keeps a minimal set reaching p,
   always keeps the best token), tested sampling frequencies against the target distribution,
   and hand-computed the penalties HuggingFace doesn't have. I also found that a test using the
   shared `normalize()` was silently deleting the words "a/an/the" from diversity statistics,
   which is why diversity has its own tokenizer.

