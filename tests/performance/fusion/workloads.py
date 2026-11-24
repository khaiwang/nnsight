"""Intervention workloads for a static batch on the transformers backend.

Each workload has two forms over the same prompts:

* ``per_invoke``: one ``tracer.invoke(prompt)`` per prompt, every invoke carrying
  the same block. This is what runs as B workers today and what fusion targets.
* ``vectorized``: ONE invoke holding the list of prompts and a block written for
  the whole batch by hand. The form a user can already write.

``T == 0`` runs ``model.trace`` (one forward); ``T > 0`` runs ``model.generate``
for ``T`` new tokens with the block repeated at every step. The context
expression is written out at every ``with`` because nnsight captures the block
from the line the tracer is created on.

Results are returned as one entry per prompt so the two forms and the fused run
can be compared numerically (`check.py`).
"""

from __future__ import annotations

import torch


class Sites:
    """Where the benchmark reads and writes, found on the loaded model."""

    def __init__(self, model) -> None:
        inner = model._module
        if hasattr(inner, "transformer"):  # GPT-2 family
            self.layers, self.norm = model.transformer.h, model.transformer.ln_f
        else:  # Llama / Qwen family
            self.layers, self.norm = model.model.layers, model.model.norm
        self.head = model.lm_head
        self.n = len(self.layers)
        self.hidden = inner.config.hidden_size


def hid(value):
    """A decoder layer's hidden states, whether it returns a tensor or a tuple."""
    return value[0] if isinstance(value, tuple) else value


def steps(tracer, T: int):
    return [0] if T == 0 else tracer.iter[:T]


# -- no intervention: empty blocks ---------------------------------------------


def none_per_invoke(model, s, prompts, T, L, v):
    with (model.generate(max_new_tokens=T, min_new_tokens=T, do_sample=False) if T else model.trace()) as tracer:
        for p in prompts:
            with tracer.invoke(p):
                pass
    return []


def none_vectorized(model, s, prompts, T, L, v):
    with (model.generate(max_new_tokens=T, min_new_tokens=T, do_sample=False) if T else model.trace()) as tracer:
        with tracer.invoke(prompts):
            pass
    return []


# -- read the last row at a mid layer ------------------------------------------


def read_per_invoke(model, s, prompts, T, L, v):
    out = []
    with (model.generate(max_new_tokens=T, min_new_tokens=T, do_sample=False) if T else model.trace()) as tracer:
        for p in prompts:
            with tracer.invoke(p):
                rows = []
                out.append(rows)
                for _ in steps(tracer, T):
                    rows.append(hid(s.layers[L].output)[:, -1].clone().save())
    return [torch.stack(rows, 1)[0] for rows in out]


def read_vectorized(model, s, prompts, T, L, v):
    with (model.generate(max_new_tokens=T, min_new_tokens=T, do_sample=False) if T else model.trace()) as tracer:
        with tracer.invoke(prompts):
            rows = list().save()
            for _ in steps(tracer, T):
                rows.append(hid(s.layers[L].output)[:, -1].clone())
    return list(torch.stack(rows, 1))


# -- additive steering at a mid layer, in place --------------------------------


def steer_per_invoke(model, s, prompts, T, L, v):
    out = []
    with (model.generate(max_new_tokens=T, min_new_tokens=T, do_sample=False) if T else model.trace()) as tracer:
        for p in prompts:
            with tracer.invoke(p):
                for _ in steps(tracer, T):
                    hid(s.layers[L].output)[:, -1] += v
                out.append(tracer.result.save())
    return [final(r, T) for r in out]


def steer_vectorized(model, s, prompts, T, L, v):
    with (model.generate(max_new_tokens=T, min_new_tokens=T, do_sample=False) if T else model.trace()) as tracer:
        with tracer.invoke(prompts):
            for _ in steps(tracer, T):
                hid(s.layers[L].output)[:, -1] += v
            result = tracer.result.save()
    return list(final(result, T, keep=True))


def final(result, T, keep=False):
    """What a run returned, reduced to something comparable: last-token logits or the new ids."""
    value = result.logits[:, -1] if T == 0 else result[:, -T:]
    return value if keep else value[0]


# -- logit lens over every layer -----------------------------------------------


def lens_per_invoke(model, s, prompts, T, L, v):
    out = []
    with (model.generate(max_new_tokens=T, min_new_tokens=T, do_sample=False) if T else model.trace()) as tracer:
        for p in prompts:
            with tracer.invoke(p):
                preds = []
                out.append(preds)
                for _ in steps(tracer, T):
                    for i in range(s.n):
                        h = hid(s.layers[i].output)[:, -1]
                        preds.append(s.head(s.norm(h)).argmax(-1).save())
    return [torch.stack(preds, 1)[0] for preds in out]


def lens_vectorized(model, s, prompts, T, L, v):
    with (model.generate(max_new_tokens=T, min_new_tokens=T, do_sample=False) if T else model.trace()) as tracer:
        with tracer.invoke(prompts):
            preds = list().save()
            for _ in steps(tracer, T):
                for i in range(s.n):
                    h = hid(s.layers[i].output)[:, -1]
                    preds.append(s.head(s.norm(h)).argmax(-1))
    return list(torch.stack(preds, 1))


# -- conditional edit, written with torch.where --------------------------------


def condw_per_invoke(model, s, prompts, T, L, v):
    out = []
    with (model.generate(max_new_tokens=T, min_new_tokens=T, do_sample=False) if T else model.trace()) as tracer:
        for p in prompts:
            with tracer.invoke(p):
                for _ in steps(tracer, T):
                    h = hid(s.layers[L].output)[:, -1]
                    hit = (h.float() @ v.float()) > 0
                    hid(s.layers[L + 2].output)[:, -1] += torch.where(hit[:, None], v, torch.zeros_like(v))
                out.append(tracer.result.save())
    return [final(r, T) for r in out]


def condw_vectorized(model, s, prompts, T, L, v):
    with (model.generate(max_new_tokens=T, min_new_tokens=T, do_sample=False) if T else model.trace()) as tracer:
        with tracer.invoke(prompts):
            for _ in steps(tracer, T):
                h = hid(s.layers[L].output)[:, -1]
                hit = (h.float() @ v.float()) > 0
                hid(s.layers[L + 2].output)[:, -1] += torch.where(hit[:, None], v, torch.zeros_like(v))
            result = tracer.result.save()
    return list(final(result, T, keep=True))


# -- conditional edit, written with a Python `if` on tensor data ---------------


def cond_per_invoke(model, s, prompts, T, L, v):
    out = []
    with (model.generate(max_new_tokens=T, min_new_tokens=T, do_sample=False) if T else model.trace()) as tracer:
        for p in prompts:
            with tracer.invoke(p):
                for _ in steps(tracer, T):
                    h = hid(s.layers[L].output)[:, -1]
                    if (h.float() @ v.float()) > 0:
                        hid(s.layers[L + 2].output)[:, -1] += v
                out.append(tracer.result.save())
    return [final(r, T) for r in out]


cond_vectorized = condw_vectorized  # a batch has no Python `if` form; `where` is it


# -- activation patching: one source invoke into B target invokes --------------


def patch_per_invoke(model, s, prompts, T, L, v):
    out = []
    with (model.generate(max_new_tokens=T, min_new_tokens=T, do_sample=False) if T else model.trace()) as tracer:
        barrier = tracer.barrier(len(prompts) + 1)
        with tracer.invoke(prompts[0]):
            source = hid(s.layers[L].output)[:, -1].clone()
            barrier()
        for p in prompts:
            with tracer.invoke(p):
                barrier()
                hid(s.layers[L].output)[:, -1] = source
                out.append(tracer.result.save())
    return [final(r, T) for r in out]


def patch_vectorized(model, s, prompts, T, L, v):
    with (model.generate(max_new_tokens=T, min_new_tokens=T, do_sample=False) if T else model.trace()) as tracer:
        with tracer.invoke([prompts[0]] + list(prompts)):
            h = hid(s.layers[L].output)
            h[1:, -1] = h[:1, -1]
            result = tracer.result.save()
    return list(final(result, T, keep=True)[1:])


# -- a captured value that differs per invoke: one steering vector per prompt --


def pervec_per_invoke(model, s, prompts, T, L, v):
    out = []
    vectors = [v * (0.5 + i / len(prompts)) for i in range(len(prompts))]
    with (model.generate(max_new_tokens=T, min_new_tokens=T, do_sample=False) if T else model.trace()) as tracer:
        for p, vec in zip(prompts, vectors):
            with tracer.invoke(p):
                for _ in steps(tracer, T):
                    hid(s.layers[L].output)[:, -1] += vec
                out.append(tracer.result.save())
    return [final(r, T) for r in out]


def pervec_vectorized(model, s, prompts, T, L, v):
    vectors = torch.stack([v * (0.5 + i / len(prompts)) for i in range(len(prompts))])
    with (model.generate(max_new_tokens=T, min_new_tokens=T, do_sample=False) if T else model.trace()) as tracer:
        with tracer.invoke(prompts):
            for _ in steps(tracer, T):
                hid(s.layers[L].output)[:, -1] += vectors
            result = tracer.result.save()
    return list(final(result, T, keep=True))


# -- a captured value that differs per invoke: one position per prompt ---------


def perpos_per_invoke(model, s, prompts, T, L, v):
    out = []
    positions = [-1 - (i % 4) for i in range(len(prompts))]
    with (model.generate(max_new_tokens=T, min_new_tokens=T, do_sample=False) if T else model.trace()) as tracer:
        for p, pos in zip(prompts, positions):
            with tracer.invoke(p):
                h = hid(s.layers[L].output)
                h[:, pos] += v
                out.append(tracer.result.save())
    return [final(r, T) for r in out]


def perpos_vectorized(model, s, prompts, T, L, v):
    positions = torch.tensor([-1 - (i % 4) for i in range(len(prompts))])
    with (model.generate(max_new_tokens=T, min_new_tokens=T, do_sample=False) if T else model.trace()) as tracer:
        with tracer.invoke(prompts):
            h = hid(s.layers[L].output)
            h[torch.arange(len(prompts)), positions] += v
            result = tracer.result.save()
    return list(final(result, T, keep=True))


WORKLOADS = {
    name: (globals()[f"{name}_per_invoke"], globals()[f"{name}_vectorized"])
    for name in ("none", "read", "steer", "lens", "condw", "cond", "patch", "pervec", "perpos")
}


def make_prompts(tokenizer, B: int, n_tokens: int) -> list[str]:
    """B distinct prompts of different lengths, the longest about ``n_tokens`` tokens."""
    text = (
        "The history of the city begins with a small settlement on the river, "
        "which grew over several centuries into a trading post and later a capital. "
    )
    base = tokenizer.encode(text * (n_tokens // 20 + 2), add_special_tokens=False)
    prompts = []
    for i in range(B):
        head = tokenizer.encode(f"Document {i}: ", add_special_tokens=False)
        length = n_tokens - (i * 7) % max(1, n_tokens // 4)
        prompts.append(tokenizer.decode((head + base)[:length]))
    return prompts
