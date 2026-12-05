"""Unit and 2-stage Gloo tests for selective point-to-point PP backward exchange."""

from __future__ import annotations

import os
import socket
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from nnsight.modeling.vllm.model_runners.GPUModelRunner import NNsightGPUModelRunner, Requests
from nnsight.modeling.vllm.pp import PPModuleMap
from nnsight.modeling.vllm.pp_interleaver import PPInterleaver, ROUND
from nnsight.modeling.vllm.pp_transport import Link, META, VALUE, WAITERS, pack, to_host, unpack


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _gloo_worker(rank: int, world: int, port: int, result_q: mp.Queue) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world)
    group = dist.new_group(ranks=list(range(world)), backend="gloo")
    link = Link(group, rank, world, resolver=(lambda p: torch.tensor([42.0])) if rank == world - 1 else None)
    try:
        # Interleave a parameter REQUEST/REPLY alongside selective BACKWARD messages.
        if rank == 0:
            val = link.request(world - 1, "model.lm_head.weight")
            assert torch.equal(val, torch.tensor([42.0]))
            entries = link.recv_backward(world - 1)
            assert len(entries) == 2
            assert entries[0][0] == VALUE and torch.equal(entries[0][5], torch.tensor([1.0, 2.0]))
            assert entries[1][0] == ROUND and entries[1][3] == 5
        elif rank == world - 1:
            entries = [
                (VALUE, rank, "r1", 0, "model.layers.3.output", torch.tensor([1.0, 2.0])),
                (ROUND, rank, "r1", 5, None, None),
            ]
            link.send_backward(0, to_host(entries))
            # Stage 1 did not request backward; ensure sending only to rank 0 does not stall rank 1.
        dist.barrier(group=group)
        result_q.put((rank, "ok"))
    except BaseException as exc:
        result_q.put((rank, f"{type(exc).__name__}: {exc}"))
    finally:
        link.close()
        dist.destroy_process_group()


def test_link_selective_backward_and_param_request_gloo():
    world = 3
    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_gloo_worker, args=(r, world, port, q)) for r in range(world)]
    for p in procs:
        p.start()
    results = {}
    for _ in range(world):
        rank, status = q.get(timeout=30)
        results[rank] = status
    for p in procs:
        p.join(timeout=15)
        assert p.exitcode == 0
    assert results == {0: "ok", 1: "ok", 2: "ok"}


def test_arrived_round_catches_up_after_skipped_steps():
    """Skipping backward exchange on steps 0..3 must not leave arrived[req] behind on step 4."""
    mmap = PPModuleMap(2)
    mmap.set_derived_owners({"model.layers.0": 0, "model.layers.1": 1}, set())
    dummy_link = SimpleNamespace(peers=[1], world=2, drop=lambda req: None)

    s0 = PPInterleaver(mmap, dummy_link, local_rank=0, device=torch.device("cpu"))
    s1 = PPInterleaver(mmap, dummy_link, local_rank=1, device=torch.device("cpu"))

    # Simulate 4 skipped steps (rounds 0..3) where neither stage exchanged backward payloads.
    s0.rounds["r1"] = 4
    s1.rounds["r1"] = 4

    # Step 4: stage 1 produces a value and flushes backward before closing step 4.
    s1.outbox.append((VALUE, 1, "r1", 0, "model.layers.1.output", torch.tensor([7.0])))
    bwd = s1.flush_backward(["r1"])
    s1.rounds["r1"] = 5
    s0.rounds["r1"] = 5

    # Stage 0 receives step 4's backward entries; arrived["r1"] must jump to 5 (not 1).
    s0.receive(bwd, forward=False)
    assert s0.arrived["r1"] == 5

    # Backward compatibility: ordinal=0 still increments arrived by +1.
    s0.receive([(ROUND, 1, "r2", 0, None, None)], forward=False)
    assert s0.arrived["r2"] == 1


def test_group_needs_backward_conservative_on_batched_stateful():
    """GroupMediator (batched=True) stays conservative; only learned VectorMediator skips."""
    from nnsight.modeling.vllm.batched import GroupMediator
    from nnsight.modeling.vllm.vectorized import VectorMediator

    runner = object.__new__(NNsightGPUModelRunner)
    runner.nnsight_pp = True
    runner.nnsight_requests = Requests()
    runner.nnsight_requests.vectorized_known.add("reg_vec")

    gm = object.__new__(GroupMediator)
    gm.registration = "reg_batched"

    vm_unlearned = object.__new__(VectorMediator)
    vm_unlearned.registration = "reg_new"

    vm_learned = object.__new__(VectorMediator)
    vm_learned.registration = "reg_vec"

    fake_pp = SimpleNamespace(is_last_rank=False, rank_in_group=0, world_size=2)
    with patch("nnsight.modeling.vllm.model_runners.GPUModelRunner.get_pp_group", return_value=fake_pp):
        assert runner._group_needs_backward(gm) is True
        assert runner._group_needs_backward(vm_unlearned) is True
        assert runner._group_needs_backward(vm_learned) is False


def test_execute_model_does_not_mutate_cached_intermediate_tensors():
    """Piecewise CUDA graphs reuse the same IntermediateTensors instance across replays."""
    from vllm.sequence import IntermediateTensors

    cached = IntermediateTensors({"hidden_states": torch.zeros(2, 4)})
    orig_keys = set(cached.tensors.keys())

    mmap = PPModuleMap(2)
    mmap.set_derived_owners({"model.layers.0": 0, "model.layers.1": 1}, set())
    dummy_link = SimpleNamespace(peers=[1], world=2, drop=lambda req: None)
    interleaver = PPInterleaver(mmap, dummy_link, local_rank=0, device=torch.device("cpu"))
    interleaver.outbox.append((VALUE, 0, "r1", 0, "model.layers.0.output", torch.ones(2)))

    runner = object.__new__(NNsightGPUModelRunner)
    runner.nnsight_pp = True
    runner.nnsight_model = SimpleNamespace(interleaver=interleaver)
    runner.nnsight_requests = Requests()
    runner._pipeline_scheduled = []
    runner._pipeline_sent = {}
    runner._pipeline_wait_bwd = False
    runner._pipeline_waiters = set()

    sched = SimpleNamespace(finished_req_ids=set(), num_scheduled_tokens={"r1": 1})
    fake_pp = SimpleNamespace(is_last_rank=False, rank_in_group=0, world_size=2)

    with (
        patch("nnsight.modeling.vllm.model_runners.GPUModelRunner.get_pp_group", return_value=fake_pp),
        patch("vllm.v1.worker.gpu.model_runner.GPUModelRunner.execute_model", return_value=cached),
    ):
        out = runner.execute_model(sched)

    assert set(cached.tensors.keys()) == orig_keys
    assert out is not cached
    assert META in out.tensors
    assert WAITERS not in out.tensors
