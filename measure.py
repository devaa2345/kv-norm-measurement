"""How much does quantizing the KV cache change key norms, and where does attention go when one span is kept at full precision?

For each prompt: prefill the context into a cache, quantize every cached key/value with optimum-quanto the way transformers'
QuantoQuantizedCache does (MaxOptimizer, group 64, most recent 128 tokens kept exact), then pick 6 random spans
(16, 64, 256 tokens, two each) outside the 128-token window. For each span, compare the attention mass that the question's
tokens put on the span when the span is restored to full precision against the same span left quantized.
Bootstrap intervals resample prompts (a prompt's spans are not independent).

Run:  python measure.py      (Qwen/Qwen3-8B, one GPU with >= 24 GB)
"""
import json, copy, random, torch, numpy as np
from optimum.quanto import quantize_weight, qint2, qint4, MaxOptimizer
from transformers import AutoModelForCausalLM, AutoTokenizer, AttentionInterface, DynamicCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward

MODEL = "Qwen/Qwen3-8B"; RES = 128
CONFIGS = {"quanto 4-bit, axis 0 (library default)": (4, 0), "quanto 2-bit, axis 0 (default axis)": (2, 0), "quanto 2-bit, axis -1 (per-channel)": (2, -1)}
ST = {"probe": None, "L": 0}

def probe_attention(module, query, key, value, attention_mask=None, *a, **kw):
    """sdpa, plus (when probing) the softmax attention of the query tokens over the first L cached positions."""
    qlen, T = query.shape[2], key.shape[2]
    if attention_mask is None and qlen > 1 and T > qlen:
        attention_mask = torch.ones(qlen, T, dtype=torch.bool, device=key.device).tril(T - qlen)[None, None]
    if ST["probe"] is not None and qlen > 1:
        k = key.repeat_interleave(query.shape[1] // key.shape[1], 1)
        s = (query.float() @ k.float().transpose(-1, -2)) / query.shape[-1] ** 0.5
        cm = torch.ones(qlen, T, dtype=torch.bool, device=key.device).tril(T - qlen)
        ST["probe"].append(s.masked_fill(~cm, float("-inf")).softmax(-1)[..., :ST["L"]].mean((0, 1, 2))); del s
    return sdpa_attention_forward(module, query, key, value, attention_mask, *a, **kw)
AttentionInterface.register("probe_sdpa", probe_attention)

def quanto(X, bits, axis, grp=64, res=RES):
    """optimum-quanto on the (1, heads, tokens, dim) cache tensor, as QuantoQuantizedCache calls it; last `res` tokens kept exact."""
    Tq = max(0, X.shape[1] - res); Tq -= Tq % grp; x4 = X[None, :, :Tq].contiguous(); qt = qint2 if bits == 2 else qint4
    sc, zp = MaxOptimizer()(x4, qt, axis, grp); d = quantize_weight(x4, qt, axis, sc, zp, grp).dequantize()
    out = X.clone(); out[:, :Tq] = d[0].to(X.dtype); return out

def key_norm_change(base, Q, L):
    """mean cached-key L2 norm after quantization over the same before, minus 1 (positions outside the exact window)."""
    n = lambda K: torch.stack([K[l][:, :max(1, L - RES)].float().norm(dim=-1).mean() for l in range(len(K))]).mean()
    return float(n([q[0] for q in Q]) / n([base.layers[l].keys[0] for l in range(len(base.layers))]) - 1)

def span_attention_ratio(model, base, Q, q_ids, spans):
    """per-prompt mean of log(attention mass on span | span exact, rest quantized) - log(mass on span | everything quantized)."""
    def mass(promote):
        c = copy.deepcopy(base)
        for l in range(len(c.layers)):
            c.layers[l].keys[0] = Q[l][0].clone(); c.layers[l].values[0] = Q[l][1].clone()
            for a, b in promote: c.layers[l].keys[0, :, a:b] = base.layers[l].keys[0, :, a:b]; c.layers[l].values[0, :, a:b] = base.layers[l].values[0, :, a:b]
        ST["probe"] = []
        with torch.no_grad(): model(input_ids=q_ids, past_key_values=c, use_cache=True)
        p = torch.stack(ST["probe"]).mean(0); ST["probe"] = None; return p
    p0 = mass([])
    return float(np.mean([np.log(float(mass([(a, a + n)])[a:a + n].sum()) / float(p0[a:a + n].sum())) for n, a in spans]))

def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="probe_sdpa", device_map="cuda").eval()
    prompts = [json.loads(l) for l in open("prompts.jsonl")]; R = random.Random(0); rows = {c: [] for c in CONFIGS}
    for it in prompts:
        pre = tok.apply_chat_template([{"role": "user", "content": it["context"] + "\n\nQuestion: " + it["question"]}], add_generation_prompt=True, tokenize=False, enable_thinking=False)
        ids = tok(pre, return_tensors="pt").input_ids.cuda(); L = len(tok(pre[:pre.rfind("\n\nQuestion:")]).input_ids); ST["L"] = L
        base = DynamicCache()
        with torch.no_grad():
            for s0 in range(0, L, 4096): model(input_ids=ids[:, s0:min(s0 + 4096, L)], past_key_values=base, use_cache=True)
        spans = []
        for n in (16, 64, 256):
            for _ in range(2): spans.append((n, R.randrange(64, L - n - 1)))
        spans = [(n, a) for n, a in spans if a + n <= L - RES]
        for c, (bits, axis) in CONFIGS.items():
            Q = [(quanto(base.layers[l].keys[0], bits, axis), quanto(base.layers[l].values[0], bits, axis)) for l in range(len(base.layers))]
            rows[c].append((key_norm_change(base, Q, L), span_attention_ratio(model, base, Q, ids[:, L:], spans))); del Q
        print(f"prompt {it['id']} done", flush=True); del base; torch.cuda.empty_cache()
    rng = np.random.default_rng(0)
    print(f"\n{MODEL}, {len(prompts)} prompts, up to 6 spans each; 95% intervals resample prompts (10,000)")
    for c, v in rows.items():
        dn, lr = np.array(v).T; bs = np.array([lr[i].mean() for i in rng.integers(0, len(lr), (10000, len(lr)))])
        print(f"{c:42s} key-norm change {dn.mean() * 100:+.2f}%   attention ratio {np.exp(lr.mean()):.3f} [{np.exp(np.percentile(bs, 2.5)):.3f}, {np.exp(np.percentile(bs, 97.5)):.3f}]")

if __name__ == "__main__": main()
