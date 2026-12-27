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

## Result

`Qwen/Qwen3-8B`, 50 prompts, up to 6 spans each; 95% intervals resample prompts (10,000).

| configuration | key-norm change | span attention ratio |
|---|---|---|
| quanto 4-bit, axis 0 (library default) | +1.00% | 0.791 [0.772, 0.808] |
| quanto 2-bit, axis 0 (default axis) | **+21.43%** | **0.215** [0.207, 0.223] |
| quanto 2-bit, axis -1 (per-channel) | +3.06% | 0.692 [0.686, 0.697] |

At 2 bits on the default axis, a span kept at full precision inside the cache receives about a
fifth of the attention it receives when quantized along with everything else. A residual window,
a restored span or a mixed-precision carve-out is therefore attended to *less* than the quantized
keys around it.

The library default (`nbits=4`, `axis_key=0`, `axis_value=0`, `q_group_size=64`,
`residual_length=128`) is much milder at 0.791. Switching to `axis_key=-1` at 2 bits gives 0.692.

The grouping axis is not what causes the inflation. Two further measurements on the same harness:
halving the group size on the default axis (`q_group_size=32`, 2-bit, axis 0) gives +11.77% and
0.345 [0.336, 0.353], about half the inflation; and ExLlamaV3's cache quantizer, which groups per
token along the same head dimension but Hadamard-rotates each group of 32 before setting the
scale, gives -2.25% and 0.977 [0.960, 0.993] at 2 bits. So group *size* accounts for roughly half
and the remainder comes from the quantizer's handling of outliers within a group, not from the
orientation. Which part of that remainder is the rotation as against the symmetric-versus-
asymmetric scale has not been separated here. Qwen3-8B only.

On the cache tensor of shape (batch, heads, tokens, head_dim), axis 0 forms its groups of 64
along each token's head dimension (per-token quantization); axis -1 forms them per channel.

Unedited output of `python measure.py` on a clean checkout: `stdout.txt`.
## Prompts

`prompts.jsonl` holds 50 passages from the PG-19 test set (Project Gutenberg books published before 1919; PG-19 is distributed
under the Apache License 2.0 by DeepMind, https://github.com/google-deepmind/pg19), each with a question asking for one
sentence of the passage word for word. Only the first 60,000 characters of each passage are used.

Measurements by Shis Maheta and Dev Patel.

## Licence

MIT for the code. Prompt texts: see above.
