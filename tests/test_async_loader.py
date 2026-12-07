"""Tests for the pread-based async tensor loader.

Verifies SafetensorsIndex, IOPlanBuilder, AsyncShardReader, LazyAsyncTensor,
and end-to-end correctness vs safe_open.
"""

import json
import math
import os
import struct
import tempfile

import pytest
import torch
from safetensors.torch import save_file, safe_open

from nnsight.modeling.loader import (
    SafetensorsIndex,
    IOPlanBuilder,
    IOEntry,
    AsyncShardReader,
    LazyAsyncTensor,
    ReaderResult,
    build_lazy_state_dict,
    _match_tp_plan,
    _SAFETENSORS_DTYPE,
)


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def model_tensors():
    """Minimal model-like tensors for testing."""
    torch.manual_seed(42)
    return {
        "model.layers.0.self_attn.q_proj.weight": torch.randn(128, 64),
        "model.layers.0.self_attn.q_proj.bias": torch.randn(128),
        "model.layers.0.self_attn.k_proj.weight": torch.randn(128, 64),
        "model.layers.0.self_attn.o_proj.weight": torch.randn(64, 128),
        "model.layers.0.mlp.gate_proj.weight": torch.randn(256, 64),
        "model.layers.0.mlp.down_proj.weight": torch.randn(64, 256),
        "model.embed_tokens.weight": torch.randn(1000, 64),
        "model.norm.weight": torch.randn(64),
        "lm_head.weight": torch.randn(1000, 64),
    }


@pytest.fixture
def shard_dir(model_tensors, tmp_path):
    """Save tensors as safetensors shards and return the directory."""
    # Split into two shards
    keys = list(model_tensors.keys())
    mid = len(keys) // 2
    shard0 = {k: model_tensors[k] for k in keys[:mid]}
    shard1 = {k: model_tensors[k] for k in keys[mid:]}

    save_file(shard0, str(tmp_path / "model-00001-of-00002.safetensors"))
    save_file(shard1, str(tmp_path / "model-00002-of-00002.safetensors"))
    return tmp_path


@pytest.fixture
def shard_paths(shard_dir):
    """Return sorted shard paths."""
    return sorted(str(p) for p in shard_dir.glob("*.safetensors"))


@pytest.fixture
def tp_plan():
    """Standard Llama-like TP plan."""
    return {
        "model.layers.*.self_attn.q_proj": "colwise",
        "model.layers.*.self_attn.k_proj": "colwise",
        "model.layers.*.self_attn.o_proj": "rowwise",
        "model.layers.*.mlp.gate_proj": "colwise",
        "model.layers.*.mlp.down_proj": "rowwise",
        "lm_head": "colwise_rep",
    }


# =============================================================================
# SafetensorsIndex
# =============================================================================


class TestSafetensorsIndex:
    def test_from_shard_paths(self, shard_paths, model_tensors):
        index = SafetensorsIndex.from_shard_paths(shard_paths)
        assert set(index.tensors.keys()) == set(model_tensors.keys())

    def test_byte_offsets(self, shard_paths, model_tensors):
        """Byte offsets must match actual tensor data positions."""
        index = SafetensorsIndex.from_shard_paths(shard_paths)

        for name, meta in index.tensors.items():
            expected_tensor = model_tensors[name]
            byte_length = meta.byte_end - meta.byte_start
            expected_bytes = expected_tensor.numel() * expected_tensor.element_size()
            assert byte_length == expected_bytes, (
                f"{name}: byte_length={byte_length} != expected={expected_bytes}"
            )

    def test_pread_matches_safe_open(self, shard_paths, model_tensors):
        """Direct pread using index offsets must match safe_open."""
        index = SafetensorsIndex.from_shard_paths(shard_paths)

        for name, meta in index.tensors.items():
            # Read via pread
            fd = os.open(meta.shard_path, os.O_RDONLY)
            buf = bytearray(os.pread(fd, meta.byte_end - meta.byte_start, meta.byte_start))
            os.close(fd)

            dtype = _SAFETENSORS_DTYPE[meta.dtype_str]
            pread_tensor = torch.frombuffer(buf, dtype=dtype).reshape(meta.shape).clone()

            # Read via safe_open
            with safe_open(meta.shard_path, framework="pt") as f:
                safe_tensor = f.get_tensor(name)

            assert torch.equal(pread_tensor, safe_tensor), f"{name}: pread != safe_open"

    def test_offset_ordered_keys(self, shard_paths):
        """Keys within a shard must be sorted by byte offset."""
        index = SafetensorsIndex.from_shard_paths(shard_paths)

        for shard_path in shard_paths:
            keys = index.offset_ordered_keys(shard_path)
            offsets = [index.tensors[k].byte_start for k in keys]
            assert offsets == sorted(offsets), f"Not sorted in {shard_path}"

    def test_shard_key_counts(self, shard_paths, model_tensors):
        index = SafetensorsIndex.from_shard_paths(shard_paths)
        counts = index.shard_key_counts()
        total = sum(counts.values())
        assert total == len(model_tensors)


# =============================================================================
# _match_tp_plan
# =============================================================================


class TestMatchTPPlan:
    def test_colwise_weight(self, tp_plan):
        assert _match_tp_plan("model.layers.0.self_attn.q_proj.weight", tp_plan) == "colwise"

    def test_colwise_bias(self, tp_plan):
        assert _match_tp_plan("model.layers.0.self_attn.q_proj.bias", tp_plan) == "colwise"

    def test_rowwise_weight(self, tp_plan):
        assert _match_tp_plan("model.layers.0.self_attn.o_proj.weight", tp_plan) == "rowwise"

    def test_replicated(self, tp_plan):
        assert _match_tp_plan("model.norm.weight", tp_plan) is None
        assert _match_tp_plan("model.embed_tokens.weight", tp_plan) is None

    def test_lm_head(self, tp_plan):
        assert _match_tp_plan("lm_head.weight", tp_plan) == "colwise_rep"

    def test_multi_layer(self, tp_plan):
        assert _match_tp_plan("model.layers.15.self_attn.q_proj.weight", tp_plan) == "colwise"
        assert _match_tp_plan("model.layers.31.mlp.down_proj.weight", tp_plan) == "rowwise"


# =============================================================================
# IOPlanBuilder
# =============================================================================


class TestIOPlanBuilder:
    def test_non_tp_all_full(self, shard_paths, model_tensors):
        """Without TP, every tensor should be strategy='full'."""
        index = SafetensorsIndex.from_shard_paths(shard_paths)
        plan = IOPlanBuilder.build(index, tp_plan=None, rank=0, world_size=1)
        for name, entry in plan.items():
            assert entry.strategy == "full"
            assert entry.is_preshard is False
            assert entry.output_shape == list(model_tensors[name].shape)

    def test_tp_colwise_classification(self, shard_paths, tp_plan):
        """Colwise weights should get 'colwise_shard' strategy."""
        index = SafetensorsIndex.from_shard_paths(shard_paths)
        plan = IOPlanBuilder.build(index, tp_plan=tp_plan, rank=0, world_size=2)

        entry = plan["model.layers.0.self_attn.q_proj.weight"]
        assert entry.strategy == "colwise_shard"
        assert entry.is_preshard is True
        # q_proj.weight is [128, 64], colwise dim=-2 → dim 0
        # shard_size = ceil(128/2) = 64
        assert entry.output_shape == [64, 64]

    def test_tp_colwise_bias(self, shard_paths, tp_plan):
        """Colwise 1D bias should get 'colwise_shard' strategy."""
        index = SafetensorsIndex.from_shard_paths(shard_paths)
        plan = IOPlanBuilder.build(index, tp_plan=tp_plan, rank=0, world_size=2)

        entry = plan["model.layers.0.self_attn.q_proj.bias"]
        assert entry.strategy == "colwise_shard"
        assert entry.is_preshard is True
        # bias is [128], dim 0 shard: ceil(128/2) = 64
        assert entry.output_shape == [64]

    def test_tp_rowwise_classification(self, shard_paths, tp_plan):
        """Rowwise weights should get 'rowwise_scatter' strategy."""
        index = SafetensorsIndex.from_shard_paths(shard_paths)
        plan = IOPlanBuilder.build(index, tp_plan=tp_plan, rank=0, world_size=2)

        entry = plan["model.layers.0.self_attn.o_proj.weight"]
        assert entry.strategy == "rowwise_scatter"
        assert entry.is_preshard is True
        # o_proj.weight is [64, 128], rowwise dim=-1 → dim 1
        # shard_size = ceil(128/2) = 64
        assert entry.output_shape == [64, 64]
        assert entry.full_shape == [64, 128]

    def test_tp_replicated(self, shard_paths, tp_plan):
        """Non-TP tensors should be 'replicated'."""
        index = SafetensorsIndex.from_shard_paths(shard_paths)
        plan = IOPlanBuilder.build(index, tp_plan=tp_plan, rank=0, world_size=2)

        for name in ("model.embed_tokens.weight", "model.norm.weight"):
            entry = plan[name]
            assert entry.strategy == "replicated"
            assert entry.is_preshard is False

    def test_tp_byte_range_correctness(self, shard_paths, tp_plan, model_tensors):
        """Colwise shard byte range must select the correct rows."""
        index = SafetensorsIndex.from_shard_paths(shard_paths)

        for rank in range(2):
            plan = IOPlanBuilder.build(index, tp_plan=tp_plan, rank=rank, world_size=2)
            entry = plan["model.layers.0.self_attn.q_proj.weight"]

            # Read the shard bytes
            fd = os.open(entry.shard_path, os.O_RDONLY)
            buf = bytearray(os.pread(fd, entry.read_length, entry.read_offset))
            os.close(fd)

            dtype = entry.output_dtype
            pread_tensor = torch.frombuffer(buf, dtype=dtype).reshape(entry.output_shape).clone()

            # Compare to manual slicing
            full_tensor = model_tensors["model.layers.0.self_attn.q_proj.weight"]
            shard_size = math.ceil(128 / 2)
            start = rank * shard_size
            end = min(start + shard_size, 128)
            expected = full_tensor[start:end, :]

            assert torch.equal(pread_tensor, expected), (
                f"rank={rank}: pread shard != manual slice"
            )

    def test_reader_rank_rotation(self, shard_paths, tp_plan):
        """Rowwise reader_rank should rotate across ranks."""
        index = SafetensorsIndex.from_shard_paths(shard_paths)
        plan = IOPlanBuilder.build(index, tp_plan=tp_plan, rank=0, world_size=2)

        rowwise_entries = [
            e for e in plan.values() if e.strategy == "rowwise_scatter"
        ]
        if len(rowwise_entries) >= 2:
            ranks = [e.reader_rank for e in rowwise_entries]
            # At least two different reader ranks should appear
            assert len(set(ranks)) > 1, "Reader rank not rotating"

    def test_last_rank_smaller_shard(self, shard_paths, tp_plan):
        """When world_size doesn't divide evenly, last rank gets fewer rows."""
        index = SafetensorsIndex.from_shard_paths(shard_paths)
        # Use world_size=3 for uneven split of 128-dim q_proj
        plan = IOPlanBuilder.build(index, tp_plan=tp_plan, rank=2, world_size=3)

        entry = plan["model.layers.0.self_attn.q_proj.weight"]
        # shard_size = ceil(128/3) = 43
        # rank 2: start=86, end=min(129,128)=128, actual=42
        assert entry.output_shape[0] == 128 - 2 * math.ceil(128 / 3)


# =============================================================================
# AsyncShardReader + LazyAsyncTensor
# =============================================================================


@pytest.fixture
def colwise_only_tp_plan():
    """TP plan with only colwise entries (no rowwise scatter needed)."""
    return {
        "model.layers.*.self_attn.q_proj": "colwise",
        "model.layers.*.self_attn.k_proj": "colwise",
        "model.layers.*.mlp.gate_proj": "colwise",
        "lm_head": "colwise_rep",
    }


class TestAsyncShardReader:
    def test_full_read_matches_safe_open(self, shard_paths, model_tensors):
        """Non-TP: full reads must match safe_open exactly."""
        index = SafetensorsIndex.from_shard_paths(shard_paths)
        io_plan = IOPlanBuilder.build(index, tp_plan=None, rank=0, world_size=1)
        reader = AsyncShardReader(index, io_plan)

        for name, expected in model_tensors.items():
            result = reader.get(name)
            assert torch.equal(result.tensor, expected), f"{name}: mismatch"
            assert result.is_preshard is False

    def test_colwise_shard_matches_slice(self, shard_paths, model_tensors, colwise_only_tp_plan):
        """Colwise pre-sharded tensors must match manual slicing."""
        for rank in range(2):
            index = SafetensorsIndex.from_shard_paths(shard_paths)
            io_plan = IOPlanBuilder.build(index, tp_plan=colwise_only_tp_plan, rank=rank, world_size=2)
            reader = AsyncShardReader(index, io_plan, rank=rank, world_size=2)

            # Check q_proj.weight (colwise, dim 0)
            result = reader.get("model.layers.0.self_attn.q_proj.weight")
            assert result.is_preshard is True

            full = model_tensors["model.layers.0.self_attn.q_proj.weight"]
            shard_size = math.ceil(full.shape[0] / 2)
            start = rank * shard_size
            end = min(start + shard_size, full.shape[0])
            expected = full[start:end, :]

            assert torch.equal(result.tensor, expected), f"rank={rank}: colwise mismatch"


class TestLazyAsyncTensor:
    def test_getitem_full(self, shard_paths, model_tensors):
        """Non-TP: __getitem__ with [...] should return full tensor."""
        state_dict = build_lazy_state_dict(shard_paths)

        for name, expected in model_tensors.items():
            lazy = state_dict[name]
            materialized = lazy[...]
            assert torch.equal(materialized, expected), f"{name}: mismatch"

    def test_getitem_slice(self, shard_paths, model_tensors):
        """Non-TP: __getitem__ with slices should work like normal tensors."""
        state_dict = build_lazy_state_dict(shard_paths)

        lazy = state_dict["model.layers.0.self_attn.q_proj.weight"]
        # Slice first 10 rows
        result = lazy[:10, :]
        expected = model_tensors["model.layers.0.self_attn.q_proj.weight"][:10, :]
        assert torch.equal(result, expected)

    def test_getitem_preshard_ignores_idx(self, shard_paths, colwise_only_tp_plan, model_tensors):
        """TP: preshard __getitem__ should return shard regardless of idx."""
        state_dict = build_lazy_state_dict(
            shard_paths, tp_plan=colwise_only_tp_plan, rank=0, world_size=2,
        )
        lazy = state_dict["model.layers.0.self_attn.q_proj.weight"]
        # Even though we pass a weird index, preshard returns the shard
        result = lazy[(slice(0, 10), slice(None))]
        # Should be the pre-computed shard (64 rows), not 10 rows
        assert result.shape[0] == 64

    def test_shape_returns_full(self, shard_paths, colwise_only_tp_plan, model_tensors):
        """Shape must return FULL tensor shape (for HF's shard computation)."""
        state_dict = build_lazy_state_dict(
            shard_paths, tp_plan=colwise_only_tp_plan, rank=0, world_size=2,
        )
        lazy = state_dict["model.layers.0.self_attn.q_proj.weight"]
        assert lazy.shape == torch.Size([128, 64])  # Full shape, not shard shape

    def test_dtype_property(self, shard_paths, model_tensors):
        state_dict = build_lazy_state_dict(shard_paths)
        for name, expected in model_tensors.items():
            assert state_dict[name].dtype == expected.dtype

    def test_dim(self, shard_paths, model_tensors):
        state_dict = build_lazy_state_dict(shard_paths)
        for name, expected in model_tensors.items():
            assert state_dict[name].dim() == expected.dim()

    def test_size(self, shard_paths, model_tensors):
        state_dict = build_lazy_state_dict(shard_paths)
        lazy = state_dict["model.layers.0.self_attn.q_proj.weight"]
        assert lazy.size() == torch.Size([128, 64])
        assert lazy.size(0) == 128
        assert lazy.size(1) == 64

    def test_stride(self, shard_paths, model_tensors):
        state_dict = build_lazy_state_dict(shard_paths)
        lazy = state_dict["model.layers.0.self_attn.q_proj.weight"]
        assert lazy.stride() == (64, 1)
        assert lazy.stride(0) == 64
        assert lazy.stride(1) == 1

    def test_get_shape(self, shard_paths, model_tensors):
        state_dict = build_lazy_state_dict(shard_paths)
        lazy = state_dict["model.layers.0.self_attn.q_proj.weight"]
        assert lazy.get_shape() == [128, 64]

    def test_get_dtype(self, shard_paths, model_tensors):
        state_dict = build_lazy_state_dict(shard_paths)
        lazy = state_dict["model.layers.0.self_attn.q_proj.weight"]
        assert lazy.get_dtype() == "F32"

    def test_is_floating_point(self, shard_paths):
        state_dict = build_lazy_state_dict(shard_paths)
        lazy = state_dict["model.layers.0.self_attn.q_proj.weight"]
        assert lazy.is_floating_point() is True

    def test_to_returns_self(self, shard_paths):
        state_dict = build_lazy_state_dict(shard_paths)
        lazy = state_dict["model.layers.0.self_attn.q_proj.weight"]
        assert lazy.to("cpu") is lazy


# =============================================================================
# build_lazy_state_dict end-to-end
# =============================================================================


class TestBuildLazyStateDict:
    def test_all_keys_present(self, shard_paths, model_tensors):
        state_dict = build_lazy_state_dict(shard_paths)
        assert set(state_dict.keys()) == set(model_tensors.keys())

    def test_all_tensors_correct(self, shard_paths, model_tensors):
        """Every tensor must match the original when materialized."""
        state_dict = build_lazy_state_dict(shard_paths)
        for name, expected in model_tensors.items():
            materialized = state_dict[name][...]
            assert torch.equal(materialized, expected), f"{name}: mismatch"

    def test_tp_colwise_shards_cover_full(self, shard_paths, model_tensors, colwise_only_tp_plan):
        """Concatenating all ranks' colwise shards must reconstruct full tensor."""
        full = model_tensors["model.layers.0.self_attn.q_proj.weight"]
        shards = []
        for rank in range(2):
            sd = build_lazy_state_dict(
                shard_paths, tp_plan=colwise_only_tp_plan, rank=rank, world_size=2,
            )
            # Preshard returns shard directly regardless of idx
            shard = sd["model.layers.0.self_attn.q_proj.weight"][...]
            shards.append(shard)
        reconstructed = torch.cat(shards, dim=0)
        assert torch.equal(reconstructed, full)

    def test_tp_replicated_same_on_all_ranks(self, shard_paths, model_tensors, colwise_only_tp_plan):
        """Replicated tensors must be identical across ranks."""
        tensors = []
        for rank in range(2):
            sd = build_lazy_state_dict(
                shard_paths, tp_plan=colwise_only_tp_plan, rank=rank, world_size=2,
            )
            t = sd["model.norm.weight"][...]
            tensors.append(t)
        assert torch.equal(tensors[0], tensors[1])
        assert torch.equal(tensors[0], model_tensors["model.norm.weight"])

    def test_different_dtypes(self, tmp_path):
        """Should handle BF16 and F16 tensors correctly."""
        tensors = {
            "w_bf16": torch.randn(32, 32, dtype=torch.bfloat16),
            "w_f16": torch.randn(32, 32, dtype=torch.float16),
            "w_f32": torch.randn(32, 32, dtype=torch.float32),
            "idx_i32": torch.randint(0, 100, (32,), dtype=torch.int32),
        }
        path = str(tmp_path / "test.safetensors")
        save_file(tensors, path)

        state_dict = build_lazy_state_dict([path])
        for name, expected in tensors.items():
            materialized = state_dict[name][...]
            assert materialized.dtype == expected.dtype
            assert torch.equal(materialized, expected), f"{name}: dtype mismatch"
