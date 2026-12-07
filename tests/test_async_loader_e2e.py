"""End-to-end tests for the pread-based async loader against real cached models.

Compares every tensor from our loader against both:
1. ``safe_open`` (ground-truth byte-level reference)
2. HF ``from_pretrained`` (integration-level reference)

Validates per-shard tensor grouping, TP shard correctness (colwise byte
ranges, rowwise scatter simulation, replicated tensors), and full-plan
classification on the real TP plan including both colwise AND rowwise entries.

Models used:
- Qwen/Qwen3-0.6B  (1.5 GB, 1 shard, Qwen3 arch with TP plan)
- Qwen/Qwen2.5-3B  (6.2 GB, 2 shards, Qwen2 arch with TP plan)
"""

import math
import os

import pytest
import torch
from safetensors.torch import safe_open

from nnsight.modeling.loader import (
    SafetensorsIndex,
    IOPlanBuilder,
    AsyncShardReader,
    build_lazy_state_dict,
    resolve_shard_paths,
    resolve_tp_plan,
    _SAFETENSORS_DTYPE,
)


# =============================================================================
# Helpers
# =============================================================================


def _load_ground_truth(shard_paths: list[str]) -> dict[str, torch.Tensor]:
    """Load every tensor via safe_open (the byte-level ground truth)."""
    gt = {}
    for path in shard_paths:
        with safe_open(path, framework="pt") as f:
            for name in f.keys():
                gt[name] = f.get_tensor(name)
    return gt


def _pread_tensor(fd: int, meta) -> torch.Tensor:
    """Read a full tensor from an open fd using its TensorMeta."""
    byte_len = meta.byte_end - meta.byte_start
    buf = bytearray(os.pread(fd, byte_len, meta.byte_start))
    dtype = _SAFETENSORS_DTYPE[meta.dtype_str]
    return torch.frombuffer(buf, dtype=dtype).reshape(meta.shape).clone()


# =============================================================================
# Fixtures
# =============================================================================


def _check_model_cached(repo_id: str) -> list[str]:
    try:
        return resolve_shard_paths(repo_id)
    except Exception:
        pytest.skip(f"{repo_id} not cached locally")


@pytest.fixture(scope="module")
def qwen3_06b_paths():
    return _check_model_cached("Qwen/Qwen3-0.6B")


@pytest.fixture(scope="module")
def qwen25_3b_paths():
    return _check_model_cached("Qwen/Qwen2.5-3B")


@pytest.fixture(scope="module")
def qwen3_06b_index(qwen3_06b_paths):
    return SafetensorsIndex.from_shard_paths(qwen3_06b_paths)


@pytest.fixture(scope="module")
def qwen25_3b_index(qwen25_3b_paths):
    return SafetensorsIndex.from_shard_paths(qwen25_3b_paths)


@pytest.fixture(scope="module")
def qwen3_06b_tp_plan():
    from transformers import AutoConfig, AutoModelForCausalLM
    config = AutoConfig.from_pretrained("Qwen/Qwen3-0.6B")
    model_class = AutoModelForCausalLM._model_mapping[type(config)]
    return resolve_tp_plan(config, model_class)


@pytest.fixture(scope="module")
def qwen25_3b_tp_plan():
    from transformers import AutoConfig, AutoModelForCausalLM
    config = AutoConfig.from_pretrained("Qwen/Qwen2.5-3B")
    model_class = AutoModelForCausalLM._model_mapping[type(config)]
    return resolve_tp_plan(config, model_class)


@pytest.fixture(scope="module")
def qwen3_06b_ground_truth(qwen3_06b_paths):
    return _load_ground_truth(qwen3_06b_paths)


@pytest.fixture(scope="module")
def qwen25_3b_ground_truth(qwen25_3b_paths):
    return _load_ground_truth(qwen25_3b_paths)


# =============================================================================
# 1. SafetensorsIndex — byte offset correctness per shard
# =============================================================================


class TestSafetensorsIndexRealModels:
    """Verify parsed byte offsets match safe_open for every tensor in every shard."""

    def _verify_index_vs_safe_open(self, shard_paths, index):
        errors = []
        for shard_path in shard_paths:
            keys_in_shard = index.offset_ordered_keys(shard_path)
            with safe_open(shard_path, framework="pt") as f:
                safe_keys = set(f.keys())
                idx_keys = set(keys_in_shard)
                if idx_keys != safe_keys:
                    errors.append(
                        f"{os.path.basename(shard_path)}: "
                        f"missing={safe_keys - idx_keys}, extra={idx_keys - safe_keys}"
                    )
                    continue

                fd = os.open(shard_path, os.O_RDONLY)
                try:
                    for name in keys_in_shard:
                        pread_t = _pread_tensor(fd, index.tensors[name])
                        safe_t = f.get_tensor(name)
                        if not torch.equal(pread_t, safe_t):
                            errors.append(f"{name}: pread != safe_open")
                finally:
                    os.close(fd)
        assert not errors, "\n".join(errors)

    def test_qwen3_06b(self, qwen3_06b_paths, qwen3_06b_index):
        self._verify_index_vs_safe_open(qwen3_06b_paths, qwen3_06b_index)

    def test_qwen25_3b(self, qwen25_3b_paths, qwen25_3b_index):
        self._verify_index_vs_safe_open(qwen25_3b_paths, qwen25_3b_index)


# =============================================================================
# 2. Per-shard tensor grouping
# =============================================================================


class TestPerShardGrouping:
    """Each tensor's shard_path in the index must be the file that contains it."""

    def _verify(self, shard_paths, index):
        for shard_path in shard_paths:
            with safe_open(shard_path, framework="pt") as f:
                for key in f.keys():
                    assert key in index.tensors, f"{key} not in index"
                    assert index.tensors[key].shard_path == shard_path, (
                        f"{key}: wrong shard assignment"
                    )

    def test_qwen3_06b(self, qwen3_06b_paths, qwen3_06b_index):
        self._verify(qwen3_06b_paths, qwen3_06b_index)

    def test_qwen25_3b(self, qwen25_3b_paths, qwen25_3b_index):
        self._verify(qwen25_3b_paths, qwen25_3b_index)


# =============================================================================
# 3. Non-TP state_dict vs safe_open — every tensor byte-identical
# =============================================================================


class TestFullStateDictVsSafeOpen:
    """build_lazy_state_dict (non-TP) must produce tensors identical to safe_open."""

    def _verify(self, shard_paths, ground_truth):
        state_dict = build_lazy_state_dict(shard_paths)
        assert set(state_dict.keys()) == set(ground_truth.keys())

        errors = []
        for name in sorted(ground_truth.keys()):
            materialized = state_dict[name][...]
            expected = ground_truth[name]
            if materialized.shape != expected.shape:
                errors.append(f"{name}: shape {materialized.shape} != {expected.shape}")
            elif materialized.dtype != expected.dtype:
                errors.append(f"{name}: dtype {materialized.dtype} != {expected.dtype}")
            elif not torch.equal(materialized, expected):
                d = (materialized.float() - expected.float()).abs().max().item()
                errors.append(f"{name}: not equal (max_diff={d:.6e})")
        assert not errors, f"{len(errors)} mismatches:\n" + "\n".join(errors[:20])

    def test_qwen3_06b(self, qwen3_06b_paths, qwen3_06b_ground_truth):
        self._verify(qwen3_06b_paths, qwen3_06b_ground_truth)

    def test_qwen25_3b(self, qwen25_3b_paths, qwen25_3b_ground_truth):
        self._verify(qwen25_3b_paths, qwen25_3b_ground_truth)


# =============================================================================
# 4. Non-TP: model weights match HF from_pretrained exactly
# =============================================================================


class TestWeightsVsHFLoader:
    """Our loader's model weights must be identical to HF from_pretrained."""

    def _compare(self, repo_id):
        from transformers import AutoConfig, AutoModelForCausalLM

        hf_model = AutoModelForCausalLM.from_pretrained(
            repo_id, device_map="cpu", torch_dtype=torch.bfloat16,
        )

        shard_paths = resolve_shard_paths(repo_id)
        config = AutoConfig.from_pretrained(repo_id)
        model_class = AutoModelForCausalLM._model_mapping[type(config)]
        state_dict = build_lazy_state_dict(shard_paths)
        our_model = model_class.from_pretrained(
            None, config=config, state_dict=state_dict,
            device_map="cpu", torch_dtype=torch.bfloat16,
        )

        hf_sd = hf_model.state_dict()
        our_sd = our_model.state_dict()
        assert set(hf_sd.keys()) == set(our_sd.keys())

        errors = []
        for name in sorted(hf_sd.keys()):
            if hf_sd[name].shape != our_sd[name].shape:
                errors.append(f"{name}: shape {our_sd[name].shape} != {hf_sd[name].shape}")
            elif hf_sd[name].dtype != our_sd[name].dtype:
                errors.append(f"{name}: dtype {our_sd[name].dtype} != {hf_sd[name].dtype}")
            elif not torch.equal(hf_sd[name], our_sd[name]):
                d = (hf_sd[name].float() - our_sd[name].float()).abs().max().item()
                errors.append(f"{name}: not equal (max_diff={d:.6e})")
        assert not errors, f"{len(errors)} param mismatches:\n" + "\n".join(errors[:20])
        del hf_model, our_model

    def test_qwen3_06b(self, qwen3_06b_paths):
        self._compare("Qwen/Qwen3-0.6B")

    def test_qwen25_3b(self, qwen25_3b_paths):
        self._compare("Qwen/Qwen2.5-3B")


# =============================================================================
# 5. Non-TP: logits match HF from_pretrained
# =============================================================================


class TestLogitsVsHFLoader:
    def _compare(self, repo_id):
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(repo_id)
        inputs = tokenizer("The capital of France is", return_tensors="pt")

        hf_model = AutoModelForCausalLM.from_pretrained(
            repo_id, device_map="cpu", torch_dtype=torch.bfloat16,
        )
        with torch.no_grad():
            hf_logits = hf_model(**inputs).logits

        shard_paths = resolve_shard_paths(repo_id)
        config = AutoConfig.from_pretrained(repo_id)
        model_class = AutoModelForCausalLM._model_mapping[type(config)]
        state_dict = build_lazy_state_dict(shard_paths)
        our_model = model_class.from_pretrained(
            None, config=config, state_dict=state_dict,
            device_map="cpu", torch_dtype=torch.bfloat16,
        )
        with torch.no_grad():
            our_logits = our_model(**inputs).logits

        assert torch.equal(hf_logits, our_logits), (
            f"Logits differ: max_diff="
            f"{(hf_logits.float() - our_logits.float()).abs().max().item():.6e}"
        )
        del hf_model, our_model

    def test_qwen3_06b(self, qwen3_06b_paths):
        self._compare("Qwen/Qwen3-0.6B")


# =============================================================================
# 6. TP IO plan classification — full plan, all strategies
# =============================================================================


class TestTPPlanClassification:
    """Full TP plan must classify every tensor and have colwise + rowwise entries."""

    def _verify(self, shard_paths, tp_plan, world_size=2):
        index = SafetensorsIndex.from_shard_paths(shard_paths)
        io_plan = IOPlanBuilder.build(index, tp_plan=tp_plan, rank=0, world_size=world_size)

        assert len(io_plan) == len(index.tensors), "IO plan must cover all tensors"

        by_strategy = {}
        for entry in io_plan.values():
            by_strategy.setdefault(entry.strategy, []).append(entry.tensor_name)

        print(f"\n  Total tensors: {len(io_plan)}")
        for strat, names in sorted(by_strategy.items()):
            print(f"  {strat}: {len(names)}")

        for entry in io_plan.values():
            if entry.strategy in ("colwise_shard", "rowwise_scatter"):
                assert entry.is_preshard is True, f"{entry.tensor_name}: must be preshard"
            elif entry.strategy in ("replicated", "full", "packed_full"):
                assert entry.is_preshard is False, f"{entry.tensor_name}: must not be preshard"

        assert "colwise_shard" in by_strategy, "No colwise_shard entries"
        assert "rowwise_scatter" in by_strategy, "No rowwise_scatter entries"
        assert "replicated" in by_strategy, "No replicated entries"

    def test_qwen3_06b(self, qwen3_06b_paths, qwen3_06b_tp_plan):
        self._verify(qwen3_06b_paths, qwen3_06b_tp_plan)

    def test_qwen25_3b(self, qwen25_3b_paths, qwen25_3b_tp_plan):
        self._verify(qwen25_3b_paths, qwen25_3b_tp_plan)


# =============================================================================
# 7. TP colwise shards: byte-range pread matches manual slice of ground truth
#    (Tests the real IO plan with both colwise AND rowwise entries present;
#     only verifies colwise tensors via direct pread, no AsyncShardReader.)
# =============================================================================


class TestTPColwiseShards:
    """For every colwise tensor in the FULL TP plan, verify pread shard == full[start:end]."""

    def _verify(self, shard_paths, tp_plan, ground_truth, world_size=2):
        index = SafetensorsIndex.from_shard_paths(shard_paths)
        errors = []

        for rank in range(world_size):
            io_plan = IOPlanBuilder.build(
                index, tp_plan=tp_plan, rank=rank, world_size=world_size,
            )
            # Group colwise entries by shard so we open each file once
            by_shard: dict[str, list] = {}
            for name, entry in io_plan.items():
                if entry.strategy == "colwise_shard":
                    by_shard.setdefault(entry.shard_path, []).append((name, entry))

            for shard_path, entries in by_shard.items():
                fd = os.open(shard_path, os.O_RDONLY)
                try:
                    for name, entry in entries:
                        if entry.read_length == 0:
                            continue  # empty shard for oversize world_size
                        buf = bytearray(
                            os.pread(fd, entry.read_length, entry.read_offset)
                        )
                        shard_t = torch.frombuffer(
                            buf, dtype=entry.output_dtype
                        ).reshape(entry.output_shape).clone()

                        # Manual slice from ground truth
                        full = ground_truth[name]
                        ndim = full.dim()
                        is_bias = name.endswith(".bias") and ndim == 1
                        shard_dim = ndim - 1 if is_bias else max(0, ndim - 2)
                        shard_size = math.ceil(full.shape[shard_dim] / world_size)
                        start = rank * shard_size
                        end = min(start + shard_size, full.shape[shard_dim])
                        slices = [slice(None)] * ndim
                        slices[shard_dim] = slice(start, end)
                        expected = full[tuple(slices)]

                        if not torch.equal(shard_t, expected):
                            d = (shard_t.float() - expected.float()).abs().max().item()
                            errors.append(
                                f"rank={rank} {name}: "
                                f"pread[{entry.read_offset}:{entry.read_offset+entry.read_length}] "
                                f"!= full[{start}:{end}] (max_diff={d:.6e})"
                            )
                finally:
                    os.close(fd)

        assert not errors, f"{len(errors)} colwise mismatches:\n" + "\n".join(errors[:20])

    def test_qwen3_06b_tp2(self, qwen3_06b_paths, qwen3_06b_tp_plan, qwen3_06b_ground_truth):
        self._verify(qwen3_06b_paths, qwen3_06b_tp_plan, qwen3_06b_ground_truth, world_size=2)

    def test_qwen3_06b_tp4(self, qwen3_06b_paths, qwen3_06b_tp_plan, qwen3_06b_ground_truth):
        self._verify(qwen3_06b_paths, qwen3_06b_tp_plan, qwen3_06b_ground_truth, world_size=4)

    def test_qwen25_3b_tp2(self, qwen25_3b_paths, qwen25_3b_tp_plan, qwen25_3b_ground_truth):
        self._verify(qwen25_3b_paths, qwen25_3b_tp_plan, qwen25_3b_ground_truth, world_size=2)


# =============================================================================
# 8. TP colwise reconstruction: cat(rank shards) == full tensor
# =============================================================================


class TestTPColwiseReconstruction:
    """Concatenating all ranks' colwise pread shards must reconstruct the original."""

    def _verify(self, shard_paths, tp_plan, ground_truth, world_size=2):
        index = SafetensorsIndex.from_shard_paths(shard_paths)
        all_shards: dict[str, list[torch.Tensor]] = {}
        shard_dims: dict[str, int] = {}

        for rank in range(world_size):
            io_plan = IOPlanBuilder.build(
                index, tp_plan=tp_plan, rank=rank, world_size=world_size,
            )
            by_shard: dict[str, list] = {}
            for name, entry in io_plan.items():
                if entry.strategy == "colwise_shard":
                    by_shard.setdefault(entry.shard_path, []).append((name, entry))

            for shard_path, entries in by_shard.items():
                fd = os.open(shard_path, os.O_RDONLY)
                try:
                    for name, entry in entries:
                        if entry.read_length == 0:
                            shard_t = torch.empty(entry.output_shape, dtype=entry.output_dtype)
                        else:
                            buf = bytearray(os.pread(fd, entry.read_length, entry.read_offset))
                            shard_t = torch.frombuffer(
                                buf, dtype=entry.output_dtype
                            ).reshape(entry.output_shape).clone()
                        all_shards.setdefault(name, []).append(shard_t)

                        ndim = len(entry.output_shape)
                        full = ground_truth[name]
                        is_bias = name.endswith(".bias") and full.dim() == 1
                        shard_dims[name] = ndim - 1 if is_bias else max(0, ndim - 2)
                finally:
                    os.close(fd)

        errors = []
        for name in sorted(all_shards.keys()):
            reconstructed = torch.cat(all_shards[name], dim=shard_dims[name])
            full = ground_truth[name]
            if not torch.equal(reconstructed, full):
                d = (reconstructed.float() - full.float()).abs().max().item()
                errors.append(f"{name}: cat(shards) != full (max_diff={d:.6e})")
        assert not errors, f"{len(errors)} reconstruction errors:\n" + "\n".join(errors[:20])

    def test_qwen3_06b_tp2(self, qwen3_06b_paths, qwen3_06b_tp_plan, qwen3_06b_ground_truth):
        self._verify(qwen3_06b_paths, qwen3_06b_tp_plan, qwen3_06b_ground_truth, world_size=2)

    def test_qwen3_06b_tp4(self, qwen3_06b_paths, qwen3_06b_tp_plan, qwen3_06b_ground_truth):
        self._verify(qwen3_06b_paths, qwen3_06b_tp_plan, qwen3_06b_ground_truth, world_size=4)

    def test_qwen25_3b_tp2(self, qwen25_3b_paths, qwen25_3b_tp_plan, qwen25_3b_ground_truth):
        self._verify(qwen25_3b_paths, qwen25_3b_tp_plan, qwen25_3b_ground_truth, world_size=2)


# =============================================================================
# 9. TP rowwise scatter simulation: pread full tensor, chunk, verify each
#    rank's chunk matches the expected slice.  Tests the EXACT same math
#    that _read_rowwise_scatter uses (pread → frombuffer → reshape → chunk)
#    without requiring torch.distributed.
# =============================================================================


class TestTPRowwiseScatterSimulation:
    """Simulate rowwise scatter: pread full tensor, chunk, verify each rank's shard."""

    def _verify(self, shard_paths, tp_plan, ground_truth, world_size=2):
        index = SafetensorsIndex.from_shard_paths(shard_paths)
        errors = []

        # Use rank=0 plan to find rowwise entries (classification is rank-independent
        # except for output_shape on the last rank)
        io_plan = IOPlanBuilder.build(
            index, tp_plan=tp_plan, rank=0, world_size=world_size,
        )

        rowwise_entries = [
            (name, entry) for name, entry in io_plan.items()
            if entry.strategy == "rowwise_scatter"
        ]
        assert len(rowwise_entries) > 0, "No rowwise entries — plan misconfigured?"

        # Open shard files
        fds: dict[str, int] = {}
        try:
            for path in shard_paths:
                fds[path] = os.open(path, os.O_RDONLY)

            for name, entry in rowwise_entries:
                # 1. pread the full tensor (same as reader_rank would do)
                fd = fds[entry.shard_path]
                buf = bytearray(os.pread(fd, entry.read_length, entry.read_offset))
                full_pread = torch.frombuffer(
                    buf, dtype=entry.output_dtype
                ).reshape(entry.full_shape).clone()

                # Verify pread matches safe_open ground truth
                if not torch.equal(full_pread, ground_truth[name]):
                    errors.append(f"{name}: pread full != safe_open ground truth")
                    continue

                # 2. chunk (same as _read_rowwise_scatter)
                shards = list(full_pread.chunk(world_size, dim=entry.shard_dim))

                # 3. Verify each rank's shard matches manual slice
                for rank in range(world_size):
                    shard = shards[rank]
                    shard_size = math.ceil(
                        entry.full_shape[entry.shard_dim] / world_size
                    )
                    start = rank * shard_size
                    end = min(start + shard_size, entry.full_shape[entry.shard_dim])
                    slices = [slice(None)] * len(entry.full_shape)
                    slices[entry.shard_dim] = slice(start, end)
                    expected = ground_truth[name][tuple(slices)]

                    if not torch.equal(shard, expected):
                        d = (shard.float() - expected.float()).abs().max().item()
                        errors.append(
                            f"rank={rank} {name}: "
                            f"chunk[{rank}] != full[..., {start}:{end}] "
                            f"(max_diff={d:.6e})"
                        )

                # 4. Verify reconstruction
                reconstructed = torch.cat(shards, dim=entry.shard_dim)
                if not torch.equal(reconstructed, ground_truth[name]):
                    errors.append(f"{name}: cat(chunks) != full")

                # 5. Verify reader_rank is valid and rotates
                assert 0 <= entry.reader_rank < world_size, (
                    f"{name}: invalid reader_rank={entry.reader_rank}"
                )

        finally:
            for fd in fds.values():
                os.close(fd)

        assert not errors, f"{len(errors)} rowwise errors:\n" + "\n".join(errors[:20])

    def test_qwen3_06b_tp2(self, qwen3_06b_paths, qwen3_06b_tp_plan, qwen3_06b_ground_truth):
        self._verify(qwen3_06b_paths, qwen3_06b_tp_plan, qwen3_06b_ground_truth, world_size=2)

    def test_qwen3_06b_tp4(self, qwen3_06b_paths, qwen3_06b_tp_plan, qwen3_06b_ground_truth):
        self._verify(qwen3_06b_paths, qwen3_06b_tp_plan, qwen3_06b_ground_truth, world_size=4)

    def test_qwen25_3b_tp2(self, qwen25_3b_paths, qwen25_3b_tp_plan, qwen25_3b_ground_truth):
        self._verify(qwen25_3b_paths, qwen25_3b_tp_plan, qwen25_3b_ground_truth, world_size=2)


# =============================================================================
# 10. TP rowwise plan metadata correctness
# =============================================================================


class TestTPRowwisePlanMetadata:
    """Rowwise IO entries must have correct full_shape, output_shape, read_length."""

    def _verify(self, shard_paths, tp_plan, ground_truth, world_size=2):
        index = SafetensorsIndex.from_shard_paths(shard_paths)
        errors = []

        for rank in range(world_size):
            io_plan = IOPlanBuilder.build(
                index, tp_plan=tp_plan, rank=rank, world_size=world_size,
            )
            for name, entry in io_plan.items():
                if entry.strategy != "rowwise_scatter":
                    continue
                full = ground_truth[name]

                if list(full.shape) != entry.full_shape:
                    errors.append(f"rank={rank} {name}: full_shape wrong")
                    continue

                shard_size = math.ceil(full.shape[entry.shard_dim] / world_size)
                start = rank * shard_size
                end = min(start + shard_size, full.shape[entry.shard_dim])
                expected_shape = list(full.shape)
                expected_shape[entry.shard_dim] = end - start
                if entry.output_shape != expected_shape:
                    errors.append(
                        f"rank={rank} {name}: output_shape={entry.output_shape} "
                        f"!= expected={expected_shape}"
                    )

                expected_bytes = full.numel() * full.element_size()
                if entry.read_length != expected_bytes:
                    errors.append(
                        f"rank={rank} {name}: read_length={entry.read_length} "
                        f"!= {expected_bytes}"
                    )

                if not (0 <= entry.reader_rank < world_size):
                    errors.append(f"rank={rank} {name}: bad reader_rank={entry.reader_rank}")

        assert not errors, f"{len(errors)} errors:\n" + "\n".join(errors[:20])

    def test_qwen3_06b(self, qwen3_06b_paths, qwen3_06b_tp_plan, qwen3_06b_ground_truth):
        self._verify(qwen3_06b_paths, qwen3_06b_tp_plan, qwen3_06b_ground_truth)

    def test_qwen25_3b(self, qwen25_3b_paths, qwen25_3b_tp_plan, qwen25_3b_ground_truth):
        self._verify(qwen25_3b_paths, qwen25_3b_tp_plan, qwen25_3b_ground_truth)


# =============================================================================
# 11. Replicated tensors byte-identical across ranks
# =============================================================================


class TestReplicatedTensors:
    """Replicated tensors (norms, embeddings) must be identical to ground truth
    and have consistent IO plans across all ranks."""

    def _verify(self, shard_paths, tp_plan, ground_truth, world_size=2):
        index = SafetensorsIndex.from_shard_paths(shard_paths)
        errors = []

        for rank in range(world_size):
            io_plan = IOPlanBuilder.build(
                index, tp_plan=tp_plan, rank=rank, world_size=world_size,
            )
            for name, entry in io_plan.items():
                if entry.strategy != "replicated":
                    continue

                # Verify the bytes match ground truth via direct pread
                meta = index.tensors[name]
                fd = os.open(meta.shard_path, os.O_RDONLY)
                try:
                    pread_t = _pread_tensor(fd, meta)
                finally:
                    os.close(fd)

                if not torch.equal(pread_t, ground_truth[name]):
                    errors.append(f"rank={rank} {name}: replicated != ground truth")

                # Verify output_shape == full shape (replicated = not sharded)
                if entry.output_shape != list(ground_truth[name].shape):
                    errors.append(
                        f"rank={rank} {name}: output_shape={entry.output_shape} "
                        f"!= full={list(ground_truth[name].shape)}"
                    )

                # Verify read covers full tensor
                expected_bytes = ground_truth[name].numel() * ground_truth[name].element_size()
                if entry.read_length != expected_bytes:
                    errors.append(f"rank={rank} {name}: read_length wrong")

        assert not errors, f"{len(errors)} errors:\n" + "\n".join(errors[:20])

    def test_qwen3_06b(self, qwen3_06b_paths, qwen3_06b_tp_plan, qwen3_06b_ground_truth):
        self._verify(qwen3_06b_paths, qwen3_06b_tp_plan, qwen3_06b_ground_truth)

    def test_qwen25_3b(self, qwen25_3b_paths, qwen25_3b_tp_plan, qwen25_3b_ground_truth):
        self._verify(qwen25_3b_paths, qwen25_3b_tp_plan, qwen25_3b_ground_truth)


# =============================================================================
# 12. Reader rank rotation — rowwise tensors distributed across ranks
# =============================================================================


class TestReaderRankRotation:
    """Rowwise reader_rank must rotate across ranks to distribute IO load."""

    def _verify(self, shard_paths, tp_plan, world_size=2):
        index = SafetensorsIndex.from_shard_paths(shard_paths)
        io_plan = IOPlanBuilder.build(
            index, tp_plan=tp_plan, rank=0, world_size=world_size,
        )

        reader_ranks = [
            entry.reader_rank
            for entry in io_plan.values()
            if entry.strategy == "rowwise_scatter"
        ]
        assert len(reader_ranks) > 0, "No rowwise entries"

        # With enough rowwise tensors, multiple reader ranks should appear
        if len(reader_ranks) >= world_size:
            unique = set(reader_ranks)
            assert len(unique) >= min(world_size, 2), (
                f"Reader ranks not rotating: {sorted(unique)} "
                f"for {len(reader_ranks)} rowwise tensors"
            )

    def test_qwen3_06b(self, qwen3_06b_paths, qwen3_06b_tp_plan):
        self._verify(qwen3_06b_paths, qwen3_06b_tp_plan)

    def test_qwen25_3b(self, qwen25_3b_paths, qwen25_3b_tp_plan):
        self._verify(qwen25_3b_paths, qwen25_3b_tp_plan)


# =============================================================================
# 13. LazyAsyncTensor interface on real tensors
# =============================================================================


class TestLazyTensorInterfaceReal:
    def test_interface_qwen3_06b(self, qwen3_06b_paths):
        state_dict = build_lazy_state_dict(qwen3_06b_paths)

        for name in list(state_dict.keys())[:5]:
            lazy = state_dict[name]
            assert isinstance(lazy.shape, torch.Size)
            assert isinstance(lazy.dim(), int)
            assert len(lazy.size()) == lazy.dim()
            assert len(lazy.stride()) == lazy.dim()
            assert isinstance(lazy.get_shape(), list)
            assert isinstance(lazy.get_dtype(), str)
            assert isinstance(lazy.is_floating_point(), bool)
            assert lazy.to("cpu") is lazy

            t = lazy[...]
            assert isinstance(t, torch.Tensor)
            assert t.shape == lazy.shape
            assert t.dtype == lazy.dtype
