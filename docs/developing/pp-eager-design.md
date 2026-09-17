# Pipeline parallelism by eager pull

How a block written against the whole model runs on a vLLM engine whose layers
are split across pipeline stages, on the `pp-eager` branch: the control the
push design (`pp-push`, `docs/developing/pp-push-design.md`) is measured
against. The two branches share everything but the transport, so the
difference between them is the difference between a value being sent when the
owner serves it and a value being asked for when the reader needs it.

## Shared with the push design

Every rank runs the whole block; every stage requests the same locations in
the same order; a write to a module another stage holds is absorbed here and
applied on the owner. A module another stage holds is a `RemoteShell` with a
meta copy; ownership comes from the exchange of what each stage holds; rank 0
reports the saves and nothing is merged. The block's step is the round in
which its last local visit was served, or the step `tracer.iter` pinned it to.
A value is *produced* on its owner by the same rule: an earlier stage's value
of the round being run, or a later stage's value of the round just finished.
`param()` and a call of a shell ask the owner's modules directly and keep the
answer for the engine's life; the owner answers those requests off its receive
thread, on a stream of its own.

## The owner side: a serving buffer

The one core seam is the same `Interleaver.served`. On a local location the
owner's interleaver records the step and files the value it served, copied to
the host on the forward thread, in a buffer keyed by
`(request, worker ordinal, provider, k)`, `k` counting that worker's reads of
that provider. Nothing is sent. Each entry carries a countdown of the peer
stages that have not yet asked for it; the entry is dropped when the countdown
reaches zero, or when the request ends.

A request thread on the owner answers the peers. A request names a buffer
key. If the entry is there, the reply carries it and the countdown drops. If
it is not there yet, the request is held until `served` files that key, which
answers it then. If the owner has finished the round the request belongs to
and the key never arrived, the reply is the out-of-order error: the owner's
block did not read that visit, so the reader's block is ahead of it. The
owner's round count is local knowledge, so no marker crosses the wire.

## The reader side: park, then ask

A worker reading a module another stage holds parks on the location as any
worker does. The runner answers the park the moment the value is produced by
the rule above: in place, wherever the worker parked, for an earlier stage's
value of the round being run; at the start of the request's next step for a
later stage's value of the round just run; at collect for the last round. To
answer it, the runner sends the request and blocks on the reply, then resumes
the worker with `mediator.switch(value)`. There is no inbox: the reply is
consumed by the worker that asked for it, and nothing arrives unasked.

A swap or skip on a shell is absorbed at once.

## Errors and the end of a request

A worker that failed is announced to the peers, as in the push design, so a
held request from a peer for that worker's values is answered with the
failure. A worker asking for a local visit the forward already made stays
parked, as on one GPU; the peers that ask for that key are answered with the
out-of-order error once the owner's round is over. At collect the owner drops
the request's entries; a request from a peer for a dropped key is answered
with the error naming the request as finished.

## What differs from push, and what is measured

| | push | eager pull |
|---|---|---|
| messages per value | one (header + blob) | three (request, header + blob) |
| when the bytes move | as the owner serves the value | when the reader asks, which is when the value is produced or later |
| owner-side state | outbound queue only | serving buffer with per-entry countdown, held requests |
| reader-side state | inbox per worker | none |
| what tells a reader a value will never come | the owner's round marker on the wire | the owner's reply, from its own round count |

The synthetic scan in the comparison measures the request leg and the buffer
against the inbox and the marker: cross-stage reads consumed per forward (1 to
28 layers, both directions), save-all-layers, per-step later-stage logits over
a generation, and the head-per-layer lens with state kept per request. The
transfer itself is the same bytes on the same gloo group either way.

## Limits and later work

The same as push: gloo with host copies, PP=2 and TP=1 first, collect under
the Ray executor cannot switch greenlets, `.source` of a shell is unsupported.
