# kvpress allocation sweep

Two measurements comparing PyramidKV and SnapKV at matched kept-token budgets, on
`meta-llama/Llama-3.1-8B-Instruct` and `Qwen/Qwen2.5-7B-Instruct`.

## Files

- `cache_*.jsonl` — whether the two presses produce byte-identical caches at each budget,
  with the per-layer kept lengths each press allocates.
- `sweep_*.jsonl` — whether the two presses produce identical generated token ids at each budget.
- `repro_kvpress_output.txt` — unedited output of a five-prompt run at two budgets.

## What the cache files show

The caches differ in most cells (77/118 on Llama, 79/119 on Qwen2.5). Below a threshold the
two presses allocate the same flat budget to every layer; above it PyramidKV switches to a
per-layer pyramid (for example `[64, 2496]` against SnapKV's flat `[1280]`). The threshold is
`min(beta * window_size, ~half the prompt length)`, so it moves with prompt length rather than
with the model. There is also a one-token rounding difference in some cells (768 against 767).

## What the generation files do NOT show

Every record in `sweep_*.jsonl` reports identical generated token ids — 237 of 237, at every
budget up to 3,000 kept tokens, on both models. **This is an artifact of the measurement
protocol and should not be read as evidence that the presses are interchangeable.**

In this harness, compression is applied to the whole prompt — context and question together —
after prefill. The question's tokens therefore attend to the full uncompressed context during
prefill, and the first answer tokens are fixed before any cache entry is evicted. Where the
answer is short, the generation is independent of what the press kept, so identical output
is expected whatever the allocation.

kvpress's own pipeline compresses the context alone and appends the question afterwards. Under
that protocol these prompts could behave differently; it has not been run here. Separate runs on
longer-answer tasks, where the answer does depend on the compressed cache, show the presses
diverging in most prompts.

Any measurement that compresses question and context together and scores short answers inherits
this blind spot.
