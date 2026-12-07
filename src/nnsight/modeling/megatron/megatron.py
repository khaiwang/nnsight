"""Megatron-Core backend for nnsight. v0: TP=EP=PP=1, single GPU, trace-only.

Pinned against megatron-core==0.16.1. Same-process execution: the mcore model
lives in the user's process and the inherited Envoy.__call__/interleave path
runs it, exactly like LanguageModel. Only the loading, the HF->mcore calling
convention, and the [seq, batch, hidden] activation layout are new.
"""

import os
import socket
from typing import Any, Dict, Optional

import torch

from ...intervention.batching import Batcher
from ..language import LanguageModel
from . import loading


def _find_free_port() -> int:
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _ensure_megatron_init(seed: int = 1234):
    """Single-process megatron init. Idempotent.

    parallel_state.initialize_model_parallel asserts torch.distributed is
    initialized even at world size 1, and DotProductAttention forks the CUDA
    RNG tracker unconditionally (even at dropout 0.0), so the seed call is
    required before any forward.
    """

    import torch.distributed as dist
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(_find_free_port()))
        dist.init_process_group(backend="gloo", rank=0, world_size=1)

    if not parallel_state.model_parallel_is_initialized():
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=1, pipeline_model_parallel_size=1
        )

    model_parallel_cuda_manual_seed(seed)


class MegatronCausalLM(torch.nn.Module):
    """HF-style calling convention around a megatron.core GPTModel.

    Absorbs the kwargs LanguageModel._prepare_input produces (input_ids,
    attention_mask, labels) and translates the HF 2D mask (1 = keep) into
    mcore's bool [b, 1, sq, sk] mask (True = masked out), OR'd with causal.
    Returns logits [b, s, vocab].
    """

    def __init__(self, gpt: torch.nn.Module):
        super().__init__()
        self.gpt = gpt

    def forward(
        self,
        input_ids: torch.Tensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        b, s = input_ids.shape
        device = input_ids.device

        if position_ids is None:
            position_ids = torch.arange(s, device=device).unsqueeze(0).expand(b, s)

        causal = torch.triu(
            torch.ones(s, s, dtype=torch.bool, device=device), diagonal=1
        )
        if attention_mask is not None:
            pad = (attention_mask == 0)[:, None, None, :]
            mask4d = causal[None, None] | pad
        else:
            mask4d = causal[None, None].expand(b, 1, s, s)

        return self.gpt(
            input_ids=input_ids, position_ids=position_ids, attention_mask=mask4d
        )


class MegatronBatcher(Batcher):
    """Batcher aware of mcore's [seq, batch, hidden] decoder-internal layout.

    Wrapper-boundary tensors (input_ids, logits) are batch-first; decoder
    activations carry the batch on dim 1. Detect by matching total_batch_size,
    preferring dim 0 on ambiguity (same heuristic class as the stock batcher's
    shape[0] check).
    """

    def _batch_dim(self, acts: torch.Tensor) -> Optional[int]:
        tbs = self.total_batch_size
        if acts.dim() >= 1 and acts.shape[0] == tbs:
            return 0
        if acts.dim() >= 2 and acts.shape[1] == tbs:
            return 1
        return None

    def _narrow(self, batch_group, acts: torch.Tensor) -> torch.Tensor:
        dim = self._batch_dim(acts)
        if dim is None:
            return acts
        batch_start, batch_size = batch_group
        return acts.narrow(dim, batch_start, batch_size)

    def _swap(self, batch_group, current_value: torch.Tensor, swap_value: torch.Tensor) -> torch.Tensor:
        dim = self._batch_dim(current_value)
        if dim is None:
            return current_value

        batch_start, batch_size = batch_group

        needs_concat = (
            current_value.requires_grad and current_value.is_leaf
        ) or current_value._base is not None
        # Same self-referential-view guard as Batcher._swap: assigning a view
        # of current_value back into itself segfaults during backward.
        if not needs_concat and swap_value._base is current_value:
            needs_concat = True

        if needs_concat:
            pre = current_value.narrow(dim, 0, batch_start)
            post = current_value.narrow(
                dim,
                batch_start + batch_size,
                current_value.shape[dim] - batch_start - batch_size,
            )
            return torch.cat([pre, swap_value, post], dim=dim)

        index = [slice(None)] * dim + [slice(batch_start, batch_start + batch_size)]
        current_value[tuple(index)] = swap_value
        return current_value


class MegatronLM(LanguageModel):
    """nnsight wrapper backing a HF repo id with a megatron.core GPTModel.

    v0 scope: single GPU, no parallelism, .trace() only (no generate).
    Envoy paths follow the mcore tree: model.gpt.decoder.layers[i].self_attention...
    """

    @classmethod
    def _batcher_class(cls):
        return MegatronBatcher

    def _load_meta(
        self,
        repo_id: str,
        revision: Optional[str] = None,
        tokenizer_kwargs: Optional[Dict[str, Any]] = {},
        dtype: torch.dtype = torch.float32,
        **kwargs,
    ):
        self._load_config(repo_id, revision=revision)
        self._load_tokenizer(
            repo_id, revision=revision, padding_side="right", **tokenizer_kwargs
        )
        return MegatronCausalLM(self._build_gpt(dtype))

    def _load(
        self,
        repo_id: str,
        revision: Optional[str] = None,
        tokenizer_kwargs: Optional[Dict[str, Any]] = {},
        dtype: torch.dtype = torch.float32,
        **kwargs,
    ):
        self._load_config(repo_id, revision=revision)
        self._load_tokenizer(
            repo_id, revision=revision, padding_side="right", **tokenizer_kwargs
        )
        gpt = self._build_gpt(dtype)
        loading.convert(gpt, self.config, repo_id, revision, dtype)
        return MegatronCausalLM(gpt).cuda()

    def _build_gpt(self, dtype: torch.dtype):
        try:
            from megatron.core.models.gpt import GPTModel
            from megatron.core.models.gpt.gpt_layer_specs import (
                get_gpt_layer_local_spec,
            )
        except ImportError as e:
            raise ImportError(
                "The Megatron backend requires megatron-core: "
                "pip install megatron-core==0.16.1"
            ) from e

        _ensure_megatron_init()

        return GPTModel(
            config=loading.mcore_config_from_hf(self.config, dtype),
            transformer_layer_spec=get_gpt_layer_local_spec(normalization="RMSNorm"),
            vocab_size=self.config.vocab_size,
            max_sequence_length=self.config.max_position_embeddings,
            position_embedding_type="rope",
            # transformers 5.x: rope settings live in config.rope_parameters
            rotary_base=int(self.config.rope_parameters["rope_theta"]),
            share_embeddings_and_output_weights=self.config.tie_word_embeddings,
            parallel_output=False,
        )

    def _load_tokenizer(self, repo_id: str, **kwargs):
        # RoPE in mcore's non-packed path is computed from arange(seq_len) and
        # ignores position_ids: real tokens must sit at positions 0..len-1,
        # so padding must be on the right (LanguageModel defaults to left).
        kwargs.setdefault("padding_side", "right")
        super()._load_tokenizer(repo_id, **kwargs)

    def __nnsight_generate__(self, *args, **kwargs):
        raise NotImplementedError(
            "The v0 Megatron backend supports .trace() only; GPTModel has no generate."
        )

    def _remoteable_model_key(self) -> str:
        raise NotImplementedError(
            "The v0 Megatron backend is local-only; remote=True is not supported."
        )
