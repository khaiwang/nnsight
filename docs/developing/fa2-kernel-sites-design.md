# FlashAttention 2 kernel sites: design note

Second version, 2026-11-17. Implemented on branch `kernel-fa2-sites` (one commit
on top of PR #832's branch, not pushed) after scratch probes on CPU and an A100
and a review of the prototype by Gemini, which agreed with the design. The first
attempt was reverted from PR #832 and is kept at tag `fa2-attempt-1`.

One change from the text below: sequence boundaries, the causal flag, the scale
and refused options are read from the keyword arguments the kernel call
received, so the reader never re-derives what transformers decided.

## What we want

`attn.kernel.probs()`, `.scores()` and `.lse()` already work when a model runs
with the default `attn_implementation="sdpa"`. We want the same three sites,
with the same shapes and values, when the model is loaded with
`attn_implementation="flash_attention_2"`.

## Why this is not the same as SDPA

Take one trace with two prompts of different lengths. The tokenizer pads the
short one on the left:

```
row 0:  PAD  PAD  PAD  Hi   cat          (2 real tokens)
row 1:  The  quick brown fox jumps       (5 real tokens)
```

**Under SDPA** the kernel receives this as a `[2, 5]` rectangle plus a mask.
Attention probabilities come out as `[2, heads, 5, 5]`. Row 0 of the result
belongs to prompt 0, row 1 to prompt 1. nnsight splits rows between invokes
the same way it does for `.output`.

**Under FlashAttention 2**, transformers does four steps inside one function,
`_flash_attention_forward`:

1. It receives the same `[2, 5]` rectangle and the padding mask.
2. It removes the padding and joins the rows end to end into one strip of 7
   tokens: `Hi cat The quick brown fox jumps`, with a list of where each
   prompt starts: `[0, 2, 7]`.
3. It calls the FlashAttention kernel on the strip. The kernel attends within
   each prompt: 2 tokens over 2 for the first, 5 over 5 for the second.
4. It puts the padding back and returns a `[2, 5]` rectangle to the model.

When every prompt has the same length there is no padding, and steps 2 and 4
are skipped.

## What went wrong in the first attempt

The first attempt read the values at step 3, inside the kernel call. At that
point the rectangle is gone. All that is visible is the strip of 7 tokens and
the list `[0, 2, 7]`. Two problems followed, and both were created by reading
at that step:

- **The results have different sizes.** Prompt 0 gives a `2 x 2` matrix and
  prompt 1 a `5 x 5` matrix. They cannot be stacked into one tensor, so the
  code had to invent its own padding to stack them. SDPA never has this
  problem, because it never leaves the rectangle.
- **Rows are no longer rows.** nnsight decides which invoke owns which result
  by batch row. In the strip there are no batch rows, only a count of
  prompts, so the code had to guess from that count.

A third problem was separate. transformers keeps one set of FlashAttention
functions for the whole process and swaps them when a model with a different
flash version runs. The first attempt reloaded them at the start of every
trace, for the model being traced. Every review round found one more way a
trace can start that it had missed.

## Proposed design

Read the values at step 1, where the rectangle and the padding mask still
exist, and take only one thing from step 3: the kernel's per-row normalizer
(its logsumexp), which is what makes `probs` exact.

This is the pattern the PR already uses twice. For SDPA, the shim sits on
`F.scaled_dot_product_attention` and captures the normalizer from the kernel
underneath. For the `fla` recurrent kernels, the shim sits on the outer
function and captures chunk states from an inner helper.

Concretely:

- **The served function is `_flash_attention_forward`.** It is a plain Python
  function imported by name in five places (the attention interface that
  current models use, and Bark, GPT-J, Falcon and GPT-Neo). Those five places
  do not change during a process, so they can be registered once, like every
  other kernel in the catalog. Nothing is loaded per trace, and nothing
  depends on which model object is being traced.
- **The normalizer is captured from the inner call.** `_flash_attention_forward`
  fetches the kernel functions through `lazy_import_flash_attention` on every
  call. While a site is being served, that fetch returns the same functions
  wrapped to ask the kernel for its normalizer and hand it to the reader.
- **The reader works on the rectangle.** It computes scores from the `[batch,
  length]` queries and keys, applies the causal mask and the padding mask, and
  places the captured normalizer back at the real token positions using the
  same mask transformers used to remove them.

What this gives:

- Results are `[batch, heads, queries, keys]`, the SDPA layout, for padded
  batches, beam search, and an invoke with several prompts. No invented
  padding.
- Rows are batch rows again, so invokes are split exactly as for `.output`.
- Sequences packed into one row through `position_ids` come out as one row
  whose cross-sequence entries are masked.

Checked so far, in a scratch script outside the repo (CPU, stand-in kernels,
transformers 5.19, script at
`/tmp/claude-1165/-disk-u-zikai-nnsight/24d765ed-8db0-4ef2-b8fa-422ad487703b/scratchpad/outer/outer_hook.py`):
for a two-prompt batch with one prompt left-padded from 4 to 7 tokens, the
values read this way are `[2, 4, 7, 7]` and differ from the SDPA site by at
most 3e-8; a single unpadded prompt differs by at most 3e-8.

Credit: reading at step 1 with the normalizer captured from step 3 was
proposed by Gemini's review of the first version of this note, which had
rejected reading at step 1 for a wrong reason.

## Not established yet

- How the capture is installed for the duration of one served call, and that
  it is safe with two threads tracing at once.
- The real `flash_attn` package and the hub kernel on GPU, decode steps with
  a KV cache, chunked prefill, and a static cache (where transformers trims
  the keys to the mask length).
- The older `flash_attn` releases (2.3.3 to 2.5.9) return the normalizer in a
  different layout on the padded path. Either handle it or refuse it.
- Callers that pass their own packing (`cu_seq_lens`) across several rows.
  Proposed: refuse with a clear message until someone needs it.
- Behaviour inside `torch.compile`.

## Out of the first version

FlashAttention 3 and 4, continuous batching (the paged path), FA2 under
`model.scan` (it fails inside transformers before any nnsight code runs),
remote attention switching, and the kernel support map.

## How the work will be checked

Before each commit, the same list is run and compared with the SDPA sites on
the same weights:

- Inputs: one prompt; several prompts in one invoke; invokes of different
  lengths; generation with a dynamic and a static cache; chunked prefill;
  beam search and `num_return_sequences`; an empty invoke; packed
  `position_ids`.
- Ways a trace starts: trace, generate, session, an `edit()` copy with its
  original alive and freed, backward, NDIF's driver entering the interleaver
  directly, a plain `NNsight(module)` wrapper, a model switched to FA2 after
  loading, two flash versions in one process, two threads.
- Wrappers: a `PeftModel`, a vision-language model with a different setting
  per tower.
- Calls that must be refused: sliding window, soft cap, ALiBi, dropout.
- Speed of each site against the commit before, and the existing memory and
  kernel tests.

One concern per commit, in a new PR on top of #832.
