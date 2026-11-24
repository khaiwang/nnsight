"""Does a module called on B rows at once return, per row, what it returns for that row alone?

    python check_rows.py --model Qwen/Qwen3-8B --B 64

The logit lens calls ``lm_head(norm(h))`` on one row per invoke with a worker
per invoke, and on B rows at once when fused or hand-vectorized. This takes one
layer's last-token hidden states for B prompts and compares the two ways of
calling, for the norm alone, the head alone, and both, in the model's dtype and
with the head in float32.
"""

from __future__ import annotations

import argparse
import json

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--B", type=int, default=64)
    ap.add_argument("--prompt-tokens", type=int, default=300)
    args = ap.parse_args()

    from nnsight import LanguageModel

    import workloads as W

    model = LanguageModel(args.model, device_map="cuda", dtype=torch.bfloat16, dispatch=True)
    model._module.requires_grad_(False)
    sites = W.Sites(model)
    prompts = W.make_prompts(model.tokenizer, args.B, args.prompt_tokens)
    with model.trace(prompts):
        h = W.hid(sites.layers[sites.n // 2].output)[:, -1].clone().save()

    norm, head = sites.norm._module, sites.head._module
    weight32 = head.weight.float()

    def report(name, together, alone):
        differing = (together != alone)
        print(json.dumps({
            "model": args.model, "B": args.B, "op": name,
            "rows_differing": int(differing.flatten(1).any(1).sum()),
            "elements_differing": int(differing.sum()), "elements": together.numel(),
            "max_abs": float((together.double() - alone.double()).abs().max()),
        }), flush=True)

    rows = [h[i:i + 1] for i in range(args.B)]
    report("norm (bf16)", norm(h), torch.cat([norm(r) for r in rows]))
    n = norm(h)
    nrows = [n[i:i + 1] for i in range(args.B)]
    report("lm_head (bf16)", head(n), torch.cat([head(r) for r in nrows]))
    report("lm_head(norm) (bf16)", head(norm(h)), torch.cat([head(norm(r)) for r in rows]))
    linear = torch.nn.functional.linear
    report("lm_head (float32 weight and input)", linear(n.float(), weight32), torch.cat([linear(r.float(), weight32) for r in nrows]))


if __name__ == "__main__":
    main()
