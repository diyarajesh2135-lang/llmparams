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


---

## Phase 3: Quantization + KV cache

### Concepts

**Quantization** stores weights with fewer bits. FP16 uses 16 bits per weight; INT8 8; NF4 4.
You trade a little accuracy for a lot of memory. The memory formula is
`parameters x bytes per parameter` (1.5B x 2 bytes ~= 3 GB in FP16; NF4 is 0.5 byte).

**Why the measured number is bigger than the formula** (this gap is the thing to explain):
the formula counts weights only. Real use also holds the KV cache, activations, logits, the CUDA
context and allocator slack. Quantization libraries typically quantize only `nn.Linear` layers, so
embeddings, norms and the output layer (`lm_head`, or tied embedding weights; checked in
transformers' `get_keys_to_not_convert`) stay in 16-bit; and 4-bit blocks carry
scaling constants. The results row stores `weights_bytes_formula` next to the measured
`weights_bytes` and the peak, so each gap is visible per run.

**INT8 (LLM.int8)** stores weights as 8-bit integers but keeps the few "outlier" feature
columns in FP16; that mixed-precision trick preserves quality, and also costs speed.
**NF4 (QLoRA)** has 16 levels placed at quantiles of a normal distribution. Trained weights are
roughly normal and clustered near zero, so NF4 spends its levels where the weights are. Weights are
dequantized to FP16 on the fly for each matmul (so compute is FP16, only storage is 4-bit).

**KV cache** stores each layer's keys and values for every past token so a decode step does not
recompute them. Size = `2 x layers x KV heads x head_dim x sequence length x bytes per element`
(x batch). It grows with every token and every concurrent user, which at long context or high
concurrency can rival the weights. **GQA** (grouped-query attention) shares each K/V head across
several query heads: Qwen2.5-1.5B has 12 attention heads but only 2 KV heads, so the cache is 6x
smaller than with one KV head per attention head.

**Without the cache** each step re-feeds the whole sequence, so step cost grows with length
and total cost is quadratic. With the cache a step only processes the newest token (attention still
reads the cache, so it grows mildly).

**The knee**: after rescaling both axes, draw a chord between the cheapest and the most expensive
config; the knee is the config furthest below that line, i.e. the biggest saving for the least
quality loss. If nothing is below the chord there is no knee and the report says so.

### How the code implements it

| Idea | Where |
|---|---|
| INT8/NF4 loading (CUDA only, fails fast otherwise) | `loaders/hf.py` (`bnb_kwargs`, `load_model`) |
| Weight / KV memory formulas, GQA shapes | `analysis/formulas.py` |
| Real KV cache size from the cache tensors | `metrics/memory.py` (`kv_cache_bytes`) |
| Decode loop with `use_cache=False`, caller-supplied cache, last-position logits | `generation.py` |
| Context scaling + cache on/off experiment | `modules/kv_cache.py` |
| Quantization comparison, findings sentences | `modules/quantization.py` |
| Knee finder | `analysis/knee.py` |
| Plotly charts (HTML, PNG if kaleido works) | `analysis/charts.py` |

Verified on CPU: measured cache bytes equal the formula exactly (unit test on a tiny model
and a sanity run on Qwen2.5-0.5B, a GQA model); no-cache decoding produces the same tokens as cached.

### Measured results (Colab T4, 2026-12-24)

Qwen2.5-1.5B-Instruct, FP16 compute, one run per config, warmup 2 + 5 repeats, median.
Raw rows and charts: `docs/measured/colab-t4-2026-12-24/`. Environment recorded in each row:
Tesla T4, torch 2.14.1+cu130, transformers 4.55.3, bitsandbytes 0.51.0 (pinned in `pyproject.toml`).

| config | peak mem GiB | weights GiB (measured / formula) | perplexity | factual acc (n=50) | JSON valid (n=20) | TTFT s | tok/s |
|---|---|---|---|---|---|---|---|
| float16 | 2.887 | 2.875 / 2.875 | 15.181 | 0.92 | 1.00 | 0.030 | 33.54 |
| int8 | 1.686 | 1.655 / 1.438 | 15.161 | 0.92 | 1.00 | 0.161 | 6.83 |
| nf4 | 1.143 | 1.045 / 0.719 | 16.384 | 0.94 | 1.00 | 0.043 | 22.82 |

What this shows, and what it does not:
- INT8 cut peak memory by 41.6% with no change in perplexity or accuracy, but tokens/sec fell by 79.6%.
  I have not investigated why, so I do not claim a cause.
- NF4 cut peak memory by 60.4%; perplexity rose 7.9%. Its accuracy of 0.94 vs 0.92 is one question
  out of 50, so it is noise, not an improvement. Tokens/sec fell by 32.0%.
- The "knee" the tool marks is INT8, but with three points that is weak evidence.
- The measured-vs-formula gap is explained by the embedding layer staying FP16: using vocab 151936
  and hidden size 1536 (my recollection of the model config, not read from the run), the formula plus the
  extra FP16 embedding bytes gives 1121.9 MB for NF4 vs 1122.1 MB measured (0.02% apart).
- Single run per config on one T4: no spread is measured across sessions, and the eval set is small.

KV cache (same model, greedy, 128 new tokens; 28 layers, 2 KV heads, head_dim 128):

| context | KV measured MiB | KV formula MiB | KV if no GQA (formula) MiB | TTFT s | TPOT ms |
|---|---|---|---|---|---|
| 512 | 14.41 | 14.41 | 86.46 | 0.0716 | 28.72 |
| 1024 | 28.41 | 28.41 | 170.46 | 0.1613 | 41.33 |
| 2048 | 56.41 | 56.41 | 338.46 | 0.3305 | 30.36 |
| 4096 | 112.41 | 112.41 | 674.46 | 0.7154 | 29.53 |

- Measured cache size equals the formula at every length.
- Without the cache, decode steps slowed 1.17x from start to end (39.07 to 45.63 ms) vs 1.01x with it;
  total decode of 128 tokens took 5.252 s vs 3.832 s. Greedy outputs were identical. The effect is modest
  because the sequences are short.
- TPOT at context 1024 (41.33 ms) is an outlier against about 29 ms elsewhere; probably noise, not checked.

Not run: the GPTQ config. Not implemented: GGUF/llama.cpp.

### Commands (GPU)

```powershell
python -m inferscope run --config configs/quant_fp16_qwen15b.yaml
python -m inferscope run --config configs/quant_int8_qwen15b.yaml
python -m inferscope run --config configs/quant_nf4_qwen15b.yaml
python -m inferscope plot quantization --results <fp16.json> <int8.json> <nf4.json> --out charts
python -m inferscope run --config configs/kv_cache_qwen15b.yaml
python -m inferscope plot kv-cache --results <kv.json> --out charts
```

### Interview questions

1. **Why does 4-bit quantization lose relatively little quality?**
   Trained weights cluster near zero in a roughly normal shape. NF4 places its 16 levels at
   quantiles of a normal distribution, so most levels sit where most weights are, and weights are
   quantized per small block with their own scale. Compute still happens in FP16 after dequantizing.
   (Whether the loss is "little" for our model is exactly what the quality-vs-memory chart measures.)

2. **Quantization saves memory; does it make inference faster?**
   Not automatically. Decode is memory-bandwidth bound, so smaller weights can help, but
   bitsandbytes dequantizes on the fly (and INT8 handles outliers separately), which adds compute.
   Speed has to be measured; I record tokens/sec for every config. In my T4 run both were slower
   than FP16 (INT8 6.83 vs 33.54 tok/s, NF4 22.82), so here quantization bought memory, not speed.

3. **Derive the KV cache size and explain GQA.**
   Two tensors (K and V) per layer, each with `kv_heads x head_dim` values per token:
   `2 x layers x kv_heads x head_dim x seq x bytes`. GQA lowers `kv_heads` below the number of query
   heads, so the cache shrinks by their ratio (6x for Qwen2.5-1.5B) with small quality impact.

4. **Why does generation without a KV cache get slower as the text grows?**
   Each step recomputes keys and values for every previous token, so a step costs O(length) in
   projections (and attention), making total cost quadratic. With the cache a step does O(1)
   projection work for the new token plus attention over stored keys.

5. **Your memory formula says 3 GB but nvidia-smi says more. Why?**
   The formula counts weights only. Add the KV cache (grows with context and batch), activations
   and logits, CUDA context, allocator caching/fragmentation, and layers that are not quantized.
   I store formula, measured weights and measured peak side by side to show each gap.

## Phase 4: Speculative decoding

### Concepts

**Why decode is slow.** Each new token needs one full pass through the model, and at batch size 1 that
pass is limited by reading the weights from memory, not by arithmetic. A forward pass over k+1 tokens at
once costs only a little more than over 1 token, because the weights are read once either way.

**Speculative decoding** exploits that. A small *draft* model (here Qwen2.5-0.5B) cheaply guesses the next
k tokens. The big *target* model then scores all k guesses in ONE forward pass and keeps the longest prefix
it agrees with, plus one token of its own (from the first disagreement, or after the last guess). Every
round therefore yields between 1 and k+1 tokens for one target pass.

**Why the output does not change (greedy).** A guess is accepted only if it equals the token the target
itself would have picked (its argmax) at that position. So the final text is exactly the target's greedy
text; a bad draft only wastes time. We test this directly: a deliberately wrong draft still gives
identical output. (With sampling, HF uses rejection sampling to preserve the target's distribution; we
only measure the greedy case.)

**Acceptance rate** = accepted drafted tokens / drafted tokens. **Tokens per target pass** =
(accepted + rounds) / rounds. Speed-up depends on both and on how cheap the draft is: a high
acceptance rate with a draft that is nearly as slow as the target gains nothing. Under the simplifying
assumption that each guess is accepted independently with probability a, the expected tokens per round is
(1 - a^(k+1)) / (1 - a) (Leviathan et al., 2023); more drafted tokens only help while a stays high.

**Prompt type matters** because acceptance does. Predictable continuations (copying, templates, JSON
structure) are easy for a small model; open-ended text is not.

### How the code implements it

| Idea | Where |
|---|---|
| Experiment: baseline vs assisted generation per prompt type and k | `modules/speculative.py` |
| Fixed k (confidence threshold and adaptive schedule off) | `configure_draft` |
| Acceptance statistics | `record_rounds` wraps `AssistedCandidateGenerator.update_candidate_strategy` |
| Greedy settings for both modes (Qwen ships a repetition penalty) | `GREEDY` in `modules/speculative.py` |
| Prompt types = eval-set categories | `build_prompts` |
| Chart: speed-up and acceptance vs k | `analysis/charts.py` (`speculative_fig`) |

What I verified in transformers 4.55.3 source (not from memory): HF reads `num_assistant_tokens`,
its schedule and `assistant_confidence_threshold` from the *assistant's* `generation_config` (defaults 20,
"constant", 0.4: so by default the draft stops early when unsure); `generate()` returns no acceptance
statistics; `_assisted_decoding` calls `update_candidate_strategy(input_ids, new_logits, n_matches)` after
every round, where `new_logits` has candidate_length + 1 positions. The acceptance hook depends on that
internal method, so it is tied to this pinned version.

Verified locally on CPU (tiny random GPT-2 models only): a draft identical to the target is accepted 100%
and yields k+1 tokens per round; a different random draft still gives identical output; the hook restores
the original method.

### Measured results (Colab T4, 2026-12-25)

Draft Qwen2.5-0.5B-Instruct (FP16, 0.92 GiB) with target Qwen2.5-1.5B-Instruct (2.88 GiB) and
Qwen2.5-3B-Instruct (5.75 GiB), FP16, greedy, up to 96 new tokens, 8 prompts per type from the eval set,
3 timed repeats per prompt (median). Raw rows and charts: `docs/measured/colab-t4-speculative-2026-12-25/`.
Speed-up = target-alone time / assisted time (below 1.00x means assisted was slower).

Target 1.5B:

| prompt type | k | speed-up | acceptance | tokens / target pass | identical output |
|---|---|---|---|---|---|
| factual | 2 / 4 / 8 | 0.74x / 0.75x / 0.73x | 57% | 2.00 / 2.67 / 2.67 | 100% |
| extraction | 2 | 0.89x | 95.4% | 2.85 | 100% |
| extraction | 4 | 1.00x | 96.2% | 4.59 | 100% |
| extraction | 8 | 1.05x | 96.1% | 7.76 | 100% |
| open | 2 | 0.70x | 65.5% | 2.29 | 100% |
| open | 4 | 0.60x | 50.0% | 2.92 | 100% |
| open | 8 | 0.42x | 32.8% | 3.44 | 100% |

Target 3B:

| prompt type | k | speed-up | acceptance | tokens / target pass | identical output |
|---|---|---|---|---|---|
| factual | 2 / 4 / 8 | 0.82x / 0.80x / 0.77x | 54.5% / 50.0% / 50.0% | 2.00 / 2.40 / 2.40 | 100% |
| extraction | 2 | 0.92x | 82.4% | 2.62 | 100% |
| extraction | 4 | 0.98x | 77.6% | 3.93 | 100% |
| extraction | 8 | 0.94x | 67.7% | 6.03 | 100% |
| open | 2 | 0.72x | 54.7% | 2.08 | 75% |
| open | 4 | 0.60x | 38.2% | 2.49 | 88% |
| open | 8 | 0.42x | 24.1% | 2.84 | 75% |

What this shows, and what it does not:
- **Speculative decoding did not speed anything up here.** Of 18 cells only one is above 1.0x (1.5B,
  extraction, k=8: 1.05x; per-prompt median 1.04x), which I would call break-even. Everything else is
  slower, down to 0.42x for open-ended text with k=8.
- **Acceptance depends strongly on prompt type.** Extraction (JSON) is accepted ~96% by the 1.5B target;
  open-ended text 33-66% and it falls as k grows. More guesses per round do not help when guesses are wrong.
- **Many accepted tokens per pass did not become speed.** At 96% acceptance and k=8 the 1.5B target got
  7.76 tokens per target pass, yet only 1.05x. So the draft passes cost almost as much as the savings.
- **Likely reason (my inference from these numbers, not tested):** at batch size 1 on this T4 setup decoding
  looks limited by per-step overhead rather than by reading weights. The 3B model has twice the weights of the
  1.5B but only decodes ~25% slower (25.2 vs 30.3 tok/s on factual), and the 0.5B draft has 24 layers against
  the 1.5B's 28, so a draft step is nearly as expensive as a target step. Speculative decoding needs a draft
  that is MUCH cheaper than the target. A profile or a 7B+ target would be needed to confirm this.
- **Identical output was 100% for the 1.5B target but not for the 3B on open-ended text** (75-88% of
  prompts, i.e. 1-2 of 8 prompts differed). With greedy decoding the result is mathematically identical, so
  I believe this is FP16 rounding: the batched verification pass can pick a different token on a near-tie
  than a one-token pass would. I have not confirmed that cause. It shows the guarantee holds in exact
  arithmetic, not bit-for-bit in FP16.
- **Factual prompts are nearly meaningless for speed.** Their answers are about 3 tokens (24 tokens over
  8 prompts), so the time is mostly prefill; read those rows as acceptance data only.
- Limits: one session, one GPU, 8 prompts per type, all 96-token open outputs hit the length cap, and
  HF's assisted generation (not a tuned implementation) was used.

### Commands (GPU)

```powershell
python -m inferscope run --config configs/spec_qwen15b_draft05b.yaml
python -m inferscope run --config configs/spec_qwen3b_draft05b.yaml
python -m inferscope plot speculative --results <spec run>.json --out charts
```

### Interview questions

1. **Why can you get several tokens for roughly the price of one?**
   The textbook reason: decoding one token at batch 1 is memory-bandwidth bound, so checking k extra
   positions in the same pass reuses the weight reads and costs little extra. That is the theory. In my
   T4 measurements the gain did NOT materialise (best 1.05x), and the data suggest per-step overhead, not
   bandwidth, dominated, so the draft was nearly as costly as the target.

2. **Why is the output identical to the target alone?**
   Under greedy decoding a drafted token is kept only if it equals the target's own argmax at that
   position, and the target supplies the next token after the last match. The result is the target's
   greedy sequence by construction; draft quality only changes speed. (Tiny numeric differences between
   a batched and a one-token pass can flip a near-tie. In my FP16 3B run 1-2 of 8 open-ended prompts did
   differ, so the experiment records the identical fraction instead of assuming 100%.)

3. **What determines whether you get a speed-up?**
   The acceptance rate, the number of drafted tokens k, and the draft's cost relative to the target. If
   the draft is accurate and much cheaper you gain; if acceptance is low you pay for draft passes and
   still do roughly one target pass per token, so you can end up slower than the target alone. My own
   results were exactly that: slower in 17 of 18 cells.

4. **Why measure acceptance by prompt type?**
   Acceptance is a property of how predictable the text is to the small model. Structured or copyable
   output (JSON, short factual answers) tends to be easier than open-ended writing, so one global
   number hides the cases where it helps. (Whether that holds for our models is what the run measures.)

5. **What are the constraints on the draft model?**
   It must share the target's tokenizer/vocabulary (HF also supports different tokenizers, but I check
   equality), fit in memory next to the target, and be fast enough that drafting k tokens costs much less
   than one target pass. Extra memory for the draft is the price; I record the draft's weight size.

## Phase 5: Batching and serving

### Concepts

**Batching.** At batch size 1 a GPU spends most of each decode step reading the model weights. If N
requests are decoded together, those weights are read once for all N, so total tokens per second can rise
a lot while each request gets its tokens at about the same rate. The cost is memory (N KV caches) and, for
the slowest request, latency.

**Static batching (HF `generate`).** The N prompts are padded to the same length and decoded in
lock-step; the batch ends when the longest request ends, so short requests wait and their slots sit idle.
Prompts are padded on the LEFT: a decoder-only model continues from the last position, so padding on the
right would make it generate after pad tokens. The attention mask hides the pads.

**Continuous batching (vLLM).** The scheduler works step by step: when a request finishes its slot is
reused immediately by a waiting request. vLLM also stores the KV cache in fixed-size blocks
("PagedAttention") instead of one big contiguous buffer per request, which cuts memory waste from
fragmentation. These are the designs as I understand them from the vLLM project; I have not measured them
here.

**What my experiment does and does not show.** Every request generates exactly the same number of tokens
and all arrive together, so both engines are measured doing identical work. That shows how throughput and
latency scale with batch size. It does NOT show continuous batching's main advantage (mixed-length
traffic), and the result row says so.

**Serving.** The server streams tokens as Server-Sent Events (`data: {...}` lines) so a client sees text as
it is produced; time to first token is what a user feels. `/health` tells an orchestrator the process is
up. `/metrics` exposes Prometheus counters, a gauge and histograms (requests by outcome, tokens, requests in
flight, TTFT and request latency) that a monitoring system scrapes. My server has NO batching: a lock lets
one request use the model at a time and the rest queue, so latency grows with load. It is a correct and
observable baseline, not a high-throughput server.

### How the code implements it

| Idea | Where |
|---|---|
| Static batch (left padding, forced equal length, TTFT via 1-token run) | `modules/batching.py` |
| Same measurement through vLLM (untested) | `modules/batching_vllm.py` |
| Engine-by-engine comparison table and chart | `render_comparison`, `analysis/charts.py` (`batching_fig`) |
| Token-by-token generator for streaming | `generation.py` (`iter_decode`) |
| Half-character-safe streaming of text | `serving/engine.py` |
| Endpoints, validation, SSE framing | `serving/app.py` |
| Prometheus metrics (own registry per app) | `serving/metrics.py` |
| Container | `Dockerfile` (never built) |

Verified locally on CPU: batched greedy output equals one-at-a-time output (tiny GPT-2, real tokenizer);
`iter_decode` yields exactly the tokens of `decode_ids`; streamed text equals the text of all tokens; the
real server answered `/health`, JSON and streaming `/generate`, rejected bad input with 422, and its
counters matched what was sent (6 requests, 131 tokens); four simultaneous requests completed one after
another (0.43, 0.58, 0.70, 0.82 s on a tiny random model, which only shows the queueing). NOT verified:
any real-model batching result, anything on a GPU, vLLM in any form (its API calls are written from memory
and may need fixing), the Dockerfile (Docker is not installed here), and a real-model server run.

### Commands

```powershell
python -m inferscope run --config configs/batching_hf_qwen15b.yaml      # Colab T4
python -m inferscope run --config configs/batching_vllm_qwen15b.yaml    # separate Colab runtime
python -m inferscope plot batching --results <hf>.json <vllm>.json --out charts
python -m inferscope serve --model Qwen/Qwen2.5-0.5B-Instruct --chat-template --port 8000
curl -N -X POST localhost:8000/generate -H "Content-Type: application/json" -d '{"prompt":"Hi","max_new_tokens":32,"stream":true}'
```

### Interview questions

1. **Why does batching raise throughput, and what does it cost?**
   A decode step is dominated by streaming the weights, which is shared by every request in the batch, so
   N requests cost far less than N times one. The costs are N KV caches in memory, padding waste in static
   batching, and added latency for requests that have to wait for the batch.

2. **Static vs continuous batching?**
   Static: a fixed batch runs until its longest request finishes, so short ones idle. Continuous: the
   scheduler refills a finished request's slot at the next step, keeping the GPU busy with mixed-length
   traffic. (My benchmark uses equal-length requests, so it cannot show this gap, which I state in the row.)

3. **Why pad on the left?**
   The model predicts the next token from the last position of each row. Right-padding would put pad
   tokens there. Left-padding keeps every row's real text at the end, and the attention mask stops the
   model from attending to the pads. I test that batched greedy output equals one-at-a-time output.

4. **What would you put on a dashboard from `/metrics`?**
   Request rate and error ratio from `inferscope_requests_total{status}`, tokens/s from the token counter,
   queue depth from the in-flight gauge, and TTFT/latency percentiles from the histograms (averages hide
   tail latency). Cancelled streams are counted separately from errors.

5. **Why does the server use a lock, and what is the next step?**
   Concurrent forward passes on one model are not safe to interleave, so requests are served one at a
   time; the queue shows up as growing TTFT. The next step is batching requests in the server (continuous
   batching, as vLLM does) so concurrent users share each forward pass instead of waiting in line.
