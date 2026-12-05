"""A scheduler that gives some requests their whole prompt in one step.

With chunked prefill on, vLLM gives a waiting request as much of its prompt as
the step's token budget has left, and the rest in later steps. A vectorized
edit that passed its install check runs on such pieces (see ``.vectorized``).
Every other block needs its prompt in one forward: a trace, an edit that runs
once per request, and an edit that needs the whole prompt
(``model.edit(cache=False)``). Their requests carry
``extra_args["nnsight_whole"]`` (set where nnsight submits them: `VLLM` for a
trace, `registration.bind_edits` for edits).

[`WholePromptScheduler`][nnsight.modeling.vllm.scheduler.WholePromptScheduler]
keeps such a request waiting until the step has room for all of it, together
with the requests queued behind it. That is what vLLM itself does for every
request when chunked prefill is off. A request with no such mark is scheduled
as vLLM schedules it.

Two cases it does not cover, both ended by the runner's error for that request
(``Requests.refuse_chunked``) rather than by a wrong result:

* a prompt longer than the step's whole budget can never fit, so it is let
  through and split;
* a request preempted and resumed is recomputed as vLLM sees fit.
"""

from __future__ import annotations

from typing import Any

from vllm.v1.core.sched.scheduler import Scheduler

WHOLE = "nnsight_whole"


def wants_whole(request: Any) -> bool:
    """Whether ``request`` was submitted to run its prompt in one step."""
    params = request.sampling_params
    return params is not None and bool((params.extra_args or {}).get(WHOLE))


def held(running: list, waiting: Any, budget: int) -> list:
    """The waiting requests to keep out of this step, in queue order.

    ``budget`` is the step's token budget. The running requests take theirs
    first, then the waiting ones in order. The first request that wants its
    whole prompt and does not fit in what is left is held, and so is everything
    behind it. A prompt longer than ``budget`` is not held: no step fits it.
    """
    free = budget
    for request in running:
        owed = request.num_tokens_with_spec + request.num_output_placeholders - request.num_computed_tokens
        free -= min(max(owed, 0), free)
    out: list = []
    for request in waiting:
        need = request.num_tokens - request.num_computed_tokens
        if out or (wants_whole(request) and free < need <= budget):
            out.append(request)
        else:
            free -= min(need, free)
    return out


class WholePromptScheduler(Scheduler):
    """vLLM's scheduler, with whole-prompt requests held until they fit."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.scheduler_config.long_prefill_token_threshold > 0:
            raise ValueError(
                "long_prefill_token_threshold caps every request's tokens per step, "
                "so no request could run its whole prompt in one step. nnsight's "
                "scheduler needs it left at 0."
            )

    def schedule(self, *args: Any, **kwargs: Any) -> Any:
        out = held(self.running, self.waiting, self.max_num_scheduled_tokens)
        if out:
            self.waiting.remove_requests(out)
        try:
            return super().schedule(*args, **kwargs)
        finally:
            # Behind whatever was ahead of them and is still waiting.
            for request in out:
                self.waiting.add_request(request)
