"""Unit tests for VLLMBatcher token-layout normalization (no GPU, no engine).

Native vLLM implementations run the forward on flat [total_tokens, ...]
tensors; vLLM's transformers modeling backend runs the HF module tree on
[1, total_tokens, ...]. The batcher presents the flat convention in both
cases: it slices dim 1 behind the size-1 leading dim, squeezes on read,
and restores the leading dim on write-back.
"""

import pytest
import torch

try:
    from nnsight.modeling.vllm.batching import VLLMBatcher
except Exception as e:
    pytest.skip(f"Skipping VLLMBatcher tests: \n{e}", allow_module_level=True)


def make_batcher(*, token_dim_batched, flatten_active, total, needs_batching):
    b = VLLMBatcher()
    b.token_dim_batched = token_dim_batched
    b.flatten_active = flatten_active
    b.last_batch_group = [0, total]
    b.needs_batching = needs_batching
    return b


class TestTransformersBackendLayout:
    """Forward-phase activations shaped [1, total_tokens, hidden]."""

    def test_multi_invoke_narrow_slices_own_tokens(self):
        b = make_batcher(token_dim_batched=True, flatten_active=True, total=17, needs_batching=True)
        b.current_value = torch.arange(17 * 4, dtype=torch.float32).reshape(1, 17, 4)

        first = b.narrow([0, 9])
        second = b.narrow([9, 8])

        assert first.shape == (9, 4)
        assert second.shape == (8, 4)
        assert torch.equal(first, b.current_value[0, :9])
        assert torch.equal(second, b.current_value[0, 9:])

    def test_multi_invoke_swap_writes_own_slice_only(self):
        b = make_batcher(token_dim_batched=True, flatten_active=True, total=17, needs_batching=True)
        b.current_value = torch.ones(1, 17, 4)

        b.swap([9, 8], torch.zeros(8, 4))

        assert torch.equal(b.current_value[0, :9], torch.ones(9, 4))
        assert torch.equal(b.current_value[0, 9:], torch.zeros(8, 4))

    def test_single_invoke_narrow_presents_flat(self):
        b = make_batcher(token_dim_batched=True, flatten_active=True, total=5, needs_batching=False)
        b.current_value = torch.randn(1, 5, 4)

        got = b.narrow([0, 5])

        assert got.shape == (5, 4)
        assert torch.equal(got, b.current_value[0])

    def test_single_invoke_swap_restores_leading_dim(self):
        b = make_batcher(token_dim_batched=True, flatten_active=True, total=5, needs_batching=False)
        b.current_value = torch.ones(1, 5, 4)

        b.swap([0, 5], torch.zeros(5, 4))

        assert b.current_value.shape == (1, 5, 4)
        assert torch.equal(b.current_value, torch.zeros(1, 5, 4))

    def test_tensor_without_leading_dim_uses_flat_path(self):
        # positions/index tensors are [total_tokens] even on the
        # transformers backend — they slice on dim 0 as before.
        b = make_batcher(token_dim_batched=True, flatten_active=True, total=17, needs_batching=True)
        b.current_value = torch.arange(17)

        got = b.narrow([9, 8])

        assert torch.equal(got, torch.arange(9, 17))

    def test_logits_phase_untouched(self):
        # After unflatten(), batch groups are per-request rows and
        # flatten_active is off — [n_reqs, vocab] slices on dim 0.
        b = make_batcher(token_dim_batched=True, flatten_active=False, total=2, needs_batching=True)
        b.current_value = torch.randn(2, 8)

        got = b.narrow([1, 1])

        assert got.shape == (1, 8)
        assert torch.equal(got, b.current_value[1:2])

    def test_view_swap_takes_concat_path(self):
        b = make_batcher(token_dim_batched=True, flatten_active=True, total=6, needs_batching=True)
        base = torch.ones(1, 12, 4)
        b.current_value = base[:, :6]  # a view — in-place splice is unsafe

        b.swap([2, 2], torch.zeros(2, 4))

        assert b.current_value.shape == (1, 6, 4)
        assert torch.equal(b.current_value[0, 2:4], torch.zeros(2, 4))
        assert torch.equal(b.current_value[0, :2], torch.ones(2, 4))
        assert torch.equal(base, torch.ones(1, 12, 4))


class TestNativeLayoutUnchanged:
    """token_dim_batched=False must reproduce the flat dim-0 behavior."""

    def test_narrow_dim0(self):
        b = make_batcher(token_dim_batched=False, flatten_active=False, total=17, needs_batching=True)
        b.current_value = torch.arange(17 * 4, dtype=torch.float32).reshape(17, 4)

        got = b.narrow([9, 8])

        assert got.shape == (8, 4)
        assert torch.equal(got, b.current_value[9:])

    def test_swap_dim0(self):
        b = make_batcher(token_dim_batched=False, flatten_active=False, total=17, needs_batching=True)
        b.current_value = torch.ones(17, 4)

        b.swap([9, 8], torch.zeros(8, 4))

        assert torch.equal(b.current_value[:9], torch.ones(9, 4))
        assert torch.equal(b.current_value[9:], torch.zeros(8, 4))

    def test_ambiguous_single_row_tensor_untouched(self):
        # A [1, total, ...] tensor with the layout flag OFF must not be
        # sliced on dim 1 (native models can legitimately produce it).
        b = make_batcher(token_dim_batched=False, flatten_active=False, total=17, needs_batching=True)
        b.current_value = torch.randn(1, 17, 4)

        got = b.narrow([9, 8])

        assert got.shape == (1, 17, 4)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
