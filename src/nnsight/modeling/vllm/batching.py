from functools import partial
from typing import Any, Union
import torch
from ...intervention.batching import Batcher, apply, applyn
from ...intervention.envoy import Envoy
from ...intervention.hooks import add_ordered_hook
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
    tensor_model_parallel_all_gather,
    split_tensor_along_last_dim,
    tensor_model_parallel_all_reduce,
)


class VLLMBatcher(Batcher):
    """Batcher that handles tensor-parallel gather/split for vLLM.

    vLLM's ``ColumnParallelLinear`` and ``RowParallelLinear`` layers
    shard tensors across GPUs. When NNsight intervention code accesses
    inputs or outputs of these layers, this batcher transparently
    gathers the sharded tensors so the user sees the full (unsharded)
    values, then splits them back before returning control to vLLM.

    It also normalizes the token layout. Native vLLM model
    implementations run the forward pass on flat ``[total_tokens, ...]``
    tensors, and that flat shape is the convention intervention code
    sees. vLLM's transformers modeling backend (``model_impl=
    "transformers"``) instead runs the HuggingFace module tree on
    ``[1, total_tokens, ...]`` tensors. ``token_dim_batched`` records
    which layout the loaded model uses (set once in
    ``NNsightGPUModelRunner.load_model``), and ``flatten_active`` is
    True only during the forward phase, where that layout applies (the
    logits/samples phases are per-request rows in both layouts).
    ``narrow``/``swap`` slice dim 1 behind the size-1 leading dim and
    present the flat tensor, so user code sees one convention on every
    ``model_impl``.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.current_module = None
        self.parallel = False
        self.gathered = False
        self.type = None

        self.token_dim_batched = False
        self.flatten_active = False

    def wrap(self, model: Envoy):

        def pre_input_hook(module: torch.nn.Module, args: Any, kwargs: Any):
            self.current_module = module
            self.type = "input"

            if isinstance(module, RowParallelLinear):
                self.parallel = module.input_is_parallel

        def post_input_hook(module: torch.nn.Module, args: Any, kwargs: Any):

            if self.parallel and self.gathered:

                if isinstance(self.current_module, RowParallelLinear):

                    args, kwargs = apply(
                        (args, kwargs),
                        lambda x: split_tensor_along_last_dim(
                            x, num_partitions=self.current_module.tp_size
                        )[self.current_module.tp_rank].contiguous(),
                        torch.Tensor,
                    )

            self.parallel = False
            self.gathered = False
            self.current_module = None
            self.type = None

            return args, kwargs

        def pre_output_hook(module: torch.nn.Module, args: Any, output: Any):

            self.current_module = module
            self.type = "output"

            if isinstance(module, ColumnParallelLinear):
                self.parallel = not module.gather_output
            elif isinstance(module, RowParallelLinear):
                self.parallel = not module.reduce_results

        def post_output_hook(module: torch.nn.Module, args: Any, output: Any):

            if self.parallel and self.gathered:

                if isinstance(self.current_module, ColumnParallelLinear):

                    # Undo tensor_model_parallel_all_gather by splitting back along last dimension
                    output = apply(
                        output,
                        lambda x: split_tensor_along_last_dim(
                            x, num_partitions=self.current_module.tp_size
                        )[self.current_module.tp_rank].contiguous(),
                        torch.Tensor,
                    )

                elif isinstance(self.current_module, RowParallelLinear):

                    # Undo tensor_model_parallel_all_reduce by dividing by tp_size
                    # Since all_reduce sums across ranks, dividing gives each rank 1/tp_size of the sum
                    output = apply(
                        output, lambda x: x / self.current_module.tp_size, torch.Tensor
                    )

            self.parallel = False
            self.gathered = False
            self.current_module = None
            self.type = None

            return output

        # Mark the hooks with mediator_idx so they sort correctly when
        # add_ordered_hook rebuilds the hook dict for intervention hooks:
        #
        # - pre_* hooks use -inf so they fire BEFORE any mediator hook
        #   (they set up the batcher state that narrow/gather depend on).
        # - post_* hooks use +inf so they fire AFTER every mediator hook
        #   (they clean up after all interventions have read/modified
        #   the potentially-gathered values, and split the tensors
        #   back to their sharded form before vLLM resumes).
        pre_input_hook.mediator_idx = float("-inf")
        post_input_hook.mediator_idx = float("inf")
        pre_output_hook.mediator_idx = float("-inf")
        post_output_hook.mediator_idx = float("inf")

        for module in model.modules():
            if isinstance(module._module, (RowParallelLinear, ColumnParallelLinear)):
                add_ordered_hook(module._module, pre_input_hook, "input")
                add_ordered_hook(module._module, post_input_hook, "input")
                add_ordered_hook(module._module, pre_output_hook, "output")
                add_ordered_hook(module._module, post_output_hook, "output")

    def check_gathered(self):

        if self.parallel and not self.gathered:

            if isinstance(self.current_module, ColumnParallelLinear):

                if self.type == "output":

                    self.current_value = apply(
                        self.current_value,
                        lambda x: tensor_model_parallel_all_gather(x),
                        torch.Tensor,
                    )

            elif isinstance(self.current_module, RowParallelLinear):

                if self.type == "input":

                    self.current_value = apply(
                        self.current_value,
                        lambda x: tensor_model_parallel_all_gather(x),
                        torch.Tensor,
                    )

                elif self.type == "output":

                    self.current_value = apply(
                        self.current_value,
                        lambda x: tensor_model_parallel_all_reduce(x),
                        torch.Tensor,
                    )

            self.gathered = True

    def _is_token_dim_batched(self, tensor: torch.Tensor) -> bool:
        """True when ``tensor`` is a forward-phase activation in the
        transformers-backend layout: token dim at dim 1 behind a size-1
        leading dim. Tensors without the leading dim (positions, index
        tensors) fall through to the flat dim-0 handling."""
        return (
            tensor.dim() >= 2
            and tensor.shape[0] == 1
            and tensor.shape[1] == self.total_batch_size
        )

    def _narrow(self, batch_group, acts: torch.Tensor) -> torch.Tensor:
        if self.flatten_active and self._is_token_dim_batched(acts):
            batch_start, batch_size = batch_group
            return acts.narrow(1, batch_start, batch_size).squeeze(0)
        return super()._narrow(batch_group, acts)

    def _flatten(self, acts: torch.Tensor) -> torch.Tensor:
        if self._is_token_dim_batched(acts):
            return acts.squeeze(0)
        return acts

    def _unflatten_swap(
        self, current_value: torch.Tensor, swap_value: torch.Tensor
    ) -> torch.Tensor:
        """Restore the leading dim on a user-provided flat replacement so
        it matches what the model's forward actually carries."""
        if (
            self._is_token_dim_batched(current_value)
            and swap_value.dim() == current_value.dim() - 1
        ):
            return swap_value.unsqueeze(0)
        return swap_value

    def _swap(
        self,
        batch_group,
        current_value: torch.Tensor,
        swap_value: torch.Tensor,
    ) -> torch.Tensor:
        if self.flatten_active and self._is_token_dim_batched(current_value):
            batch_start, batch_size = batch_group
            swap_value = self._unflatten_swap(current_value, swap_value)

            needs_concat = (
                (current_value.requires_grad and current_value.is_leaf)
                or current_value._base is not None
                or swap_value._base is current_value
            )
            if needs_concat:
                pre = current_value.narrow(1, 0, batch_start)
                post = current_value.narrow(
                    1,
                    batch_start + batch_size,
                    current_value.shape[1] - batch_start - batch_size,
                )
                return torch.cat([pre, swap_value, post], dim=1)

            current_value[:, batch_start : batch_start + batch_size] = swap_value
            return current_value
        return super()._swap(batch_group, current_value, swap_value)

    def narrow(self, batch_group: Union[int, None]):

        self.check_gathered()

        # The base narrow returns current_value untouched for empty
        # invokes and single-invoke traces — flatten those too so the
        # presented convention is uniform.
        if self.flatten_active and (
            not self.needs_batching or batch_group is None or batch_group[0] == -1
        ):
            return apply(self.current_value, self._flatten, torch.Tensor)

        return super().narrow(batch_group)

    def swap(self, batch_group: Union[int, None], swap_value: Any):

        self.check_gathered()

        # Mirror of the narrow() flatten: a full-batch replacement comes
        # in flat, so restore the leading dim before handing it back.
        if self.flatten_active and (
            not self.needs_batching or batch_group is None or batch_group[0] == -1
        ):
            self.current_value = applyn(
                [self.current_value, swap_value],
                self._unflatten_swap,
                torch.Tensor,
            )
            return

        return super().swap(batch_group, swap_value)
