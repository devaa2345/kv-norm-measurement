# kv-norm-measurement

Quantizing a KV cache changes the norms of the cached keys. This repository measures two things for the quanto backend of
Hugging Face transformers' quantized cache:

1. **Key-norm change**: mean L2 norm of the cached keys after quantization, divided by the mean before, minus 1.
2. **Span attention ratio**: keep one span of the context at full precision inside an otherwise quantized cache, and compare
   the attention mass the question's tokens put on that span with the mass it gets when it is quantized like everything else.
   A ratio of 1 means precision does not change where attention goes; below 1, the exact span is under-attended.

## Run

```
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130   # or the build for your CUDA
pip install -r requirements.txt
python measure.py
```

One GPU with 24 GB or more; Qwen/Qwen3-8B is downloaded on first use. The run takes about 15 minutes.

## What it does

For each of 50 prompts (a long passage plus a question), the context is prefilled into a cache. Every cached key and value is
then quantized with optimum-quanto exactly as `transformers.cache_utils.QuantoQuantizedLayer` calls it (`MaxOptimizer`,
group size 64), keeping the most recent 128 tokens at full precision, as the cache's residual window does. Six spans
(16, 64 and 256 tokens, two of each) are drawn at random outside that window. For each span, the question is run twice: once
with the span restored to full precision and once with it quantized, and the attention mass on the span (averaged over layers,
heads and question tokens) is compared. Each prompt contributes the mean log ratio over its spans; the 95% interval resamples
prompts, not spans.

## Result (output/stdout.txt)

See `output/stdout.txt` for the unedited output of `python measure.py` on a clean checkout with the versions in
`requirements.txt`. Configurations: 4-bit on axis 0 (the library default: `nbits=4`, `axis_key=0`, `axis_value=0`,
`q_group_size=64`, `residual_length=128`), 2-bit on axis 0, and 2-bit on axis -1.

On the cache tensor of shape (batch, heads, tokens, head_dim), axis 0 forms its groups of 64 along each token's head
dimension (per-token quantization); axis -1 forms them per channel.

## Prompts

`prompts.jsonl` holds 50 passages from the PG-19 test set (Project Gutenberg books published before 1919; PG-19 is distributed
under the Apache License 2.0 by DeepMind, https://github.com/google-deepmind/pg19), each with a question asking for one
sentence of the passage word for word. Only the first 60,000 characters of each passage are used.

## Licence

MIT for the code. Prompt texts: see above.
