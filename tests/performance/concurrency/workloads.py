"""The four intervention workloads, each one block per prompt (one vLLM request each).

Every block runs its body once per generation step (prefill, then T-1 decodes).
Decoder layers on vLLM's Llama/Qwen definitions return ``(hidden, residual)``.
"""

from __future__ import annotations

import torch


def none(model, prompts, T, L, v):
    with model.trace(temperature=0.0, max_tokens=T, ignore_eos=True) as tracer:
        for p in prompts:
            with tracer.invoke(p):
                pass


def read(model, prompts, T, L, v):
    layers = model.model.layers
    with model.trace(temperature=0.0, max_tokens=T, ignore_eos=True) as tracer:
        for p in prompts:
            with tracer.invoke(p):
                rows = list().save()
                for _ in tracer.iter[:T]:
                    rows.append(layers[L].output[0][-1].clone())
    return rows


def steer(model, prompts, T, L, v):
    layers = model.model.layers
    with model.trace(temperature=0.0, max_tokens=T, ignore_eos=True) as tracer:
        for p in prompts:
            with tracer.invoke(p):
                vv = None
                for _ in tracer.iter[:T]:
                    h = layers[L].output[0]
                    if vv is None:
                        vv = v.to(h.device, h.dtype)
                    h[-1] += vv


def lens(model, prompts, T, L, v):
    layers = model.model.layers
    NL = len(layers)
    with model.trace(temperature=0.0, max_tokens=T, ignore_eos=True) as tracer:
        for p in prompts:
            with tracer.invoke(p):
                preds = list().save()
                for _ in tracer.iter[:T]:
                    step = []
                    for i in range(NL):
                        o = layers[i].output
                        r = o[0][-1:] + o[1][-1:]
                        step.append(model.logits_processor(model.lm_head, model.model.norm(r)).argmax(-1))
                    preds.append(torch.cat(step))
    return preds


def cond(model, prompts, T, L, v):
    layers = model.model.layers
    with model.trace(temperature=0.0, max_tokens=T, ignore_eos=True) as tracer:
        for p in prompts:
            with tracer.invoke(p):
                vv = None
                fired = list().save()
                for _ in tracer.iter[:T]:
                    o = layers[L].output
                    if vv is None:
                        vv = v.to(o[0].device, o[0].dtype)
                    hit = bool(((o[0][-1] + o[1][-1]).float() @ vv.float()) > 0)
                    if hit:
                        layers[L + 4].output[0][-1] += vv
                    fired.append(hit)
    return fired


def condw(model, prompts, T, L, v):
    """The conditional edit written without Python control flow on tensor data."""
    layers = model.model.layers
    with model.trace(temperature=0.0, max_tokens=T, ignore_eos=True) as tracer:
        for p in prompts:
            with tracer.invoke(p):
                vv = None
                fired = list().save()
                for _ in tracer.iter[:T]:
                    o = layers[L].output
                    if vv is None:
                        vv = v.to(o[0].device, o[0].dtype)
                    hit = ((o[0][-1] + o[1][-1]).float() @ vv.float()) > 0
                    layers[L + 4].output[0][-1] += torch.where(hit, vv, torch.zeros_like(vv))
                    fired.append(hit)
    return fired


def swap(model, prompts, T, L, v):
    """Replace a module's output by assignment (not in place) at one layer."""
    layers = model.model.layers
    with model.trace(temperature=0.0, max_tokens=T, ignore_eos=True) as tracer:
        for p in prompts:
            with tracer.invoke(p):
                for _ in tracer.iter[:T]:
                    out = layers[L].mlp.output
                    layers[L].mlp.output = out * 0.5


def mixed(model, prompts, T, L, v):
    """Heterogeneous batch: four different blocks, one quarter of the requests each."""
    layers = model.model.layers
    NL = len(layers)
    with model.trace(temperature=0.0, max_tokens=T, ignore_eos=True) as tracer:
        for i, p in enumerate(prompts):
            if i % 4 == 0:
                with tracer.invoke(p):
                    rows = list().save()
                    for _ in tracer.iter[:T]:
                        rows.append(layers[L].output[0][-1].clone())
            elif i % 4 == 1:
                with tracer.invoke(p):
                    vv = None
                    for _ in tracer.iter[:T]:
                        h = layers[L].output[0]
                        if vv is None:
                            vv = v.to(h.device, h.dtype)
                        h[-1] += vv
            elif i % 4 == 2:
                with tracer.invoke(p):
                    preds = list().save()
                    for _ in tracer.iter[:T]:
                        step = []
                        for j in range(NL):
                            o = layers[j].output
                            r = o[0][-1:] + o[1][-1:]
                            step.append(model.logits_processor(model.lm_head, model.model.norm(r)).argmax(-1))
                        preds.append(torch.cat(step))
            else:
                with tracer.invoke(p):
                    vv = None
                    fired = list().save()
                    for _ in tracer.iter[:T]:
                        o = layers[L].output
                        if vv is None:
                            vv = v.to(o[0].device, o[0].dtype)
                        hit = bool(((o[0][-1] + o[1][-1]).float() @ vv.float()) > 0)
                        if hit:
                            layers[L + 4].output[0][-1] += vv
                        fired.append(hit)


WORKLOADS = {"swap": swap, "mixed": mixed, "none": none, "read": read, "steer": steer, "lens": lens, "cond": cond, "condw": condw}


def make_prompts(tokenizer, B: int, n_tokens: int) -> list[list[int]]:
    """B distinct prompts of exactly ``n_tokens`` tokens (token id lists)."""
    text = (
        "The history of the city begins with a small settlement on the river, "
        "which grew over several centuries into a trading post and later a capital. "
    )
    base = tokenizer.encode(text * (n_tokens // 20 + 2))
    prompts = []
    for i in range(B):
        head = tokenizer.encode(f"Document {i}: ")
        prompts.append((head + base)[:n_tokens])
    return prompts
