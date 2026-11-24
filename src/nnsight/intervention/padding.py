"""Scope a worker to its own tokens inside a batch that was padded on its behalf.

The base [`Batcher`][nnsight.intervention.batching.Batcher] gives each invoke a
row range and leaves the padding the model added in view: an index counted from
the padded side names a different token depending on what else is in the
batch. That is the contract for a trace whose author wrote the invokes.

A session loop's traces share a forward without their author having asked
(intervention/loops.py), so each block has to see what it sees alone. This is
the layout [`VLLMBatcher`][nnsight.modeling.vllm.batching.VLLMBatcher] has for a
scheduled step, applied to a padded stack: a worker's group is a *token span*
as well as a row range (`Span`), the token axes of a value are found by their
length (`PaddedBatcher._token_dims`), a read is a view of the span, so an
in-place edit lands where the model reads it, and an assigned value is spliced
back over the span.

Experimental, and narrow: one forward of a text model whose `_batch` pads every
row to the longest (`Envoy._padding`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

import torch

from .batching import Batcher

if TYPE_CHECKING:
    from .envoy import Envoy


class Span(list):
    """A worker's ``[start, size]`` rows, and its own tokens within them.

    Attributes:
        tokens: How many tokens the worker's input has.
        side: ``"left"`` or ``"right"``: where the model put the padding.
    """

    def __init__(self, start: int, size: int, tokens: int, side: str) -> None:
        super().__init__([start, size])
        self.tokens = tokens
        self.side = side


class PaddedBatcher(Batcher):
    """A batcher whose workers each see only their own tokens of a padded batch.

    Attributes:
        padded: The number of tokens every row was padded to: the longest
            worker's.
    """

    def __init__(self, envoy: "Envoy", kwargs: Optional[dict] = None) -> None:
        super().__init__(envoy, kwargs)
        self.padded = 0

    @classmethod
    def of(cls, envoy: "Envoy", groups: list) -> Batcher:
        """The batcher for workers with these groups, in a process that was handed them.

        NDIF's sandbox host builds its batcher from the groups a runner sends:
        a `PaddedBatcher` when any is a `Span`, the base one otherwise.
        """
        spans = [group for group in groups if isinstance(group, Span)]
        if not spans:
            return Batcher(envoy)
        batcher = cls(envoy)
        batcher.padded = max(span.tokens for span in spans)
        return batcher

    def span(self, group: list, tokens: int, side: str) -> Span:
        """``group``'s rows as a `Span` of ``tokens`` tokens."""
        self.padded = max(self.padded, tokens)
        return Span(*group, tokens, side)

    def _token_dims(self, tensor: torch.Tensor) -> list:
        """The dimensions of a batched tensor that run over tokens.

        The ones as long as the padded input. `nnsight.intervention.loops`
        refuses a padded length that one of the model's own dimensions has, so
        a match is a token axis: dim 1 of hidden states, dims 2 and 3 of
        attention weights.
        """
        return [dim for dim in range(1, tensor.dim()) if tensor.shape[dim] == self.padded]

    def _own(self, rows: torch.Tensor, group: Span) -> torch.Tensor:
        """``rows`` (the group's rows) as a view of the group's own tokens."""
        offset = self.padded - group.tokens if group.side == "left" else 0
        for dim in self._token_dims(rows):
            rows = rows.narrow(dim, offset, group.tokens)
        return rows

    def _narrow_tensor(self, tensor: torch.Tensor, group: list) -> torch.Tensor:
        """Slice one batched tensor down to ``group``'s rows and its own tokens.

        A view, marked like the base's so a backward pass reads its gradient off
        the model's tensor.
        """
        view = super()._narrow_tensor(tensor, group)
        if view is tensor or not isinstance(group, Span) or group.tokens == self.padded:
            return view
        view = self._own(view, group)
        view._nnsight_batch = True
        return view

    def _widen_tensor(self, full: torch.Tensor, group: list, edited: torch.Tensor) -> torch.Tensor:
        """Splice ``edited`` over ``group``'s rows of ``full``, at the group's own tokens."""
        if isinstance(group, Span) and group.tokens != self.padded and full.shape[0] == self.total:
            # A copy of the rows, so the padding stays as the model made it and
            # `edited`, often a view of `full`, is not written into itself.
            rows = full.narrow(0, *group).clone()
            own = self._own(rows, group)
            if own.shape == edited.shape:
                own.copy_(edited)
                edited = rows
        return super()._widen_tensor(full, group, edited)
