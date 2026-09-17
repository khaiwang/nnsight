"""Two gloo ranks over the real link and interleaver, no vLLM engine.

Each test spawns two ranks that run ``_run_<name>(rank, world, rdv)``: the
wire (filing and pulling, requests, refusals) and then the interleaver on a
block both ranks run, where one rank's local read is the other's remote one.
"""

import time

import pytest
import torch
import torch.distributed as dist

from _support import Stage, run_two_ranks


# ---------------------------------------------------------------------------
# The wire
# ---------------------------------------------------------------------------


def _run_value(rank, world, rdv):
    stage = Stage(rank, world, rdv)
    value = (torch.arange(6, dtype=torch.int64).reshape(2, 3), None, {"h": torch.full((4,), 1.5, dtype=torch.bfloat16)})
    if rank == 0:
        stage.link.file("r", 0, "model.a.output", 0, value)
        stage.link.file("r", 0, "model.a.output", 1, (torch.zeros(1),))
        stage.link.file("r", 1, "model.a.output", 0, torch.ones(2))
        dist.barrier()
        # Every peer has pulled these, so the buffer is empty again.
        assert stage.link._buffer == {}
    else:
        first = stage.link.pull(0, "r", 0, "model.a.output", 0, 0)
        assert torch.equal(first[0], value[0]) and first[1] is None and torch.equal(first[2]["h"], value[2]["h"])
        second = stage.link.pull(0, "r", 0, "model.a.output", 1, 0)
        assert torch.equal(second[0], torch.zeros(1))
        other = stage.link.pull(0, "r", 1, "model.a.output", 0, 0)
        assert torch.equal(other, torch.ones(2))
        dist.barrier()
    stage.close()


def test_filed_values_are_pulled_by_worker_and_read_index():
    run_two_ranks(_run_value)


def _run_held(rank, world, rdv):
    """A pull for an entry not yet filed waits on the owner and is answered
    when the entry is filed."""
    stage = Stage(rank, world, rdv)
    if rank == 0:
        dist.barrier()  # the peer's request is on its way, or held already
        time.sleep(0.5)
        stage.link.file("r", 0, "model.a.output", 0, torch.full((2,), 4.0))
    else:
        dist.barrier()
        assert torch.equal(stage.link.pull(0, "r", 0, "model.a.output", 0, 0), torch.full((2,), 4.0))
    stage.close()


def test_a_pull_ahead_of_the_owner_waits_for_the_filing():
    run_two_ranks(_run_held)


def _run_request(rank, world, rdv):
    from nnsight.modeling.vllm.pp_transport import RemoteError

    def resolve(provider):
        if provider == "model.b.param.weight":
            return torch.full((3,), 7.0)
        if provider == "model.b.state":
            return {"weight": torch.ones(2), "bias": torch.zeros(2)}
        raise AttributeError(f"no {provider}")

    stage = Stage(rank, world, rdv, resolver=resolve if rank == 1 else None)
    if rank == 0:
        assert torch.equal(stage.link.request(1, "model.b.param.weight"), torch.full((3,), 7.0))
        state = stage.link.request(1, "model.b.state")
        assert torch.equal(state["weight"], torch.ones(2)) and torch.equal(state["bias"], torch.zeros(2))
        with pytest.raises(RemoteError, match="no model.b.param.nope"):
            stage.link.request(1, "model.b.param.nope")
    stage.close()


def test_a_parameter_request_is_answered_from_the_owner():
    run_two_ranks(_run_request)


def _run_refusals(rank, world, rdv):
    from nnsight.modeling.vllm.pp_transport import RemoteError

    stage = Stage(rank, world, rdv)
    if rank == 0:
        stage.link.fail("r", 0, "the block failed")
        stage.link.round_done("s", 1)
        dist.barrier()
        dist.barrier()  # the peer's request for t is on its way, or held
        time.sleep(0.5)
        stage.link.round_done("t", 1)
    else:
        dist.barrier()
        with pytest.raises(RemoteError, match="the block failed"):
            stage.link.pull(0, "r", 0, "model.a.output", 0, 0)
        # A value of a round the owner finished, never filed.
        with pytest.raises(RemoteError, match="ran past"):
            stage.link.pull(0, "s", 0, "model.a.output", 0, 0)
        # Held first, refused when the owner's round ends.
        dist.barrier()
        with pytest.raises(RemoteError, match="ran past"):
            stage.link.pull(0, "t", 0, "model.a.output", 0, 0)
        stage.link.timeout = 0.2
        with pytest.raises(RemoteError, match="waited"):
            stage.link.pull(0, "u", 0, "model.a.output", 0, 0)
    stage.close()


def test_the_owner_refuses_what_it_will_never_file():
    run_two_ranks(_run_refusals)


# ---------------------------------------------------------------------------
# The interleaver: one block, both ranks
# ---------------------------------------------------------------------------

OWNERS = {"a": 0, "b": 1}
A, B = "model.a.output", "model.b.output"


def _run_read_both(rank, world, rdv):
    """Rank 0 holds ``a``, rank 1 holds ``b``. The block reads ``a`` then ``b``:
    on rank 1 ``a`` is pulled in place at start; on rank 0 ``b`` parks and is
    pulled once rank 0 is past the round."""
    stage = Stage(rank, world, rdv, owners=OWNERS)
    block = "a = Mediator.value('model.a.output'); b = Mediator.value('model.b.output'); total = float(a.sum() + b.sum())"
    if rank == 0:
        mediator = stage.mediator(block)
        assert mediator.pending.provider == A
        stage.fire(A, torch.ones(3))
        assert mediator.pending.provider == B
        stage.interleaver.rounds["r"] = 1
        stage.interleaver.serve([mediator])
        assert not mediator.alive and mediator.lcls["total"] == 3 + 6
    else:
        mediator = stage.mediator(block)
        assert mediator.pending.provider == B
        stage.fire(B, torch.full((3,), 2.0))
        assert not mediator.alive and mediator.lcls["total"] == 3 + 6
    stage.close()


def test_a_block_reading_both_stages_finishes_on_both():
    run_two_ranks(_run_read_both)


def _run_write_absorbed(rank, world, rdv):
    stage = Stage(rank, world, rdv, owners=OWNERS)
    block = "Mediator.swap('model.a.output', torch.zeros(3)); b = Mediator.value('model.b.output'); got = float(b.sum())"
    if rank == 0:
        mediator = stage.mediator(block)
        assert mediator.pending.provider == A
        assert torch.equal(stage.fire(A, torch.ones(3)), torch.zeros(3))
        assert mediator.pending.provider == B
        stage.interleaver.rounds["r"] = 1
        stage.interleaver.serve([mediator])
        assert mediator.lcls["got"] == 5.0
    else:
        mediator = stage.mediator(block)
        assert mediator.pending.provider == B
        stage.fire(B, torch.full((3,), 5.0 / 3))
        assert mediator.lcls["got"] == pytest.approx(5.0)
    stage.close()


def test_a_write_to_the_other_stage_is_absorbed():
    run_two_ranks(_run_write_absorbed)


def _run_stale(rank, world, rdv):
    """Rank 0's block reads b (later stage) then a (its own, already passed):
    rank 0 stays parked on a, as one GPU would, and refuses rank 1's pull of
    a once its round is over, so rank 1's block fails at that line."""
    stage = Stage(rank, world, rdv, owners=OWNERS)
    block = "b = Mediator.value('model.b.output'); a = Mediator.value('model.a.output'); total = float(a.sum())"
    if rank == 0:
        mediator = stage.mediator(block)
        stage.fire(A, torch.ones(3))  # nobody parked here; the visit passes
        stage.interleaver.rounds["r"] = 1
        stage.link.round_done("r", 1)
        stage.interleaver.serve([mediator])
        assert mediator.alive and mediator.pending.provider == A
    else:
        mediator = stage.mediator(block)
        assert mediator.pending.provider == B
        stage.interleaver.defer_exceptions = True
        stage.fire(B, torch.ones(3))
        assert mediator.exception is not None and "ran past" in str(mediator.exception)
    stage.close()


def test_a_read_the_owner_ran_past_fails_the_waiting_peer():
    run_two_ranks(_run_stale)


def _run_rounds(rank, world, rdv):
    """A per-step read of the later stage's value across three rounds: each
    round's value is pulled at the next round's start, the last at collect."""
    stage = Stage(rank, world, rdv, owners=OWNERS)
    # Each read pinned to its step, as ``tracer.iter`` pins it.
    block = (
        "m = Mediator.current('step'); vals = []\n"
        "for step in range(3):\n"
        "    m.iteration = step\n"
        "    vals.append(float(Mediator.value('model.b.output').sum()))\n"
    )
    if rank == 0:
        mediator = stage.mediator(block)
        for step in range(3):
            stage.interleaver.serve([mediator])
            assert mediator.alive and mediator.pending.provider == B
            stage.interleaver.rounds["r"] = step + 1
        stage.interleaver.serve([mediator], final=True)
        assert not mediator.alive and mediator.lcls["vals"] == [0.0, 3.0, 6.0]
    else:
        mediator = stage.mediator(block)
        for step in range(3):
            stage.fire(B, torch.full((3,), float(step)))
        assert not mediator.alive and mediator.lcls["vals"] == [0.0, 3.0, 6.0]
    stage.close()


def test_a_per_step_read_follows_the_rounds():
    run_two_ranks(_run_rounds)


class _Cache:
    """What a worker's ``tracer.cache()`` looks like to the serve: subscriptions
    and a place to record observations."""

    def __init__(self, providers):
        self.providers = providers
        self.seen = []

    def subscriptions(self):
        return {provider: (provider.rsplit(".", 1)[0], "output") for provider in self.providers}

    def observe_selected(self, selected, value):
        self.seen.append((selected, value))


def _run_cache(rank, world, rdv):
    """The other stage's cache observations are fetched at the end and recorded
    on the worker's cache."""
    stage = Stage(rank, world, rdv, owners=OWNERS)
    block = "b = Mediator.value('model.b.output'); done = True"
    if rank == 0:
        mediator = stage.mediator(block)
        cache = _Cache([B])
        mediator.caches = [cache]
        stage.interleaver.rounds["r"] = 1
        dist.barrier()  # the owner has filed its observation
        stage.interleaver.serve([mediator], final=True)
        assert not mediator.alive and mediator.lcls["done"]
        assert len(cache.seen) == 1 and cache.seen[0][0] == ("model.b", "output")
        assert torch.equal(cache.seen[0][1], torch.full((3,), 9.0))
    else:
        mediator = stage.mediator(block)
        stage.interleaver.served(mediator, B, torch.full((3,), 9.0), selected=("model.b", "output"))
        stage.fire(B, torch.full((3,), 9.0))
        assert not mediator.alive
        dist.barrier()
    stage.close()


def test_cache_observations_are_fetched_at_the_end():
    run_two_ranks(_run_cache)
