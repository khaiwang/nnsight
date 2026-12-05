"""What a vectorized edit saved for the tokens of a prompt prefix, kept for the requests that find that prefix cached.

With prefix caching, the tokens of a cached prefix never run, so a block that
saves a value for every token has no rows for them. The rows exist, though:
the request that first computed the prefix ran the same edits over the same
tokens and saved them. [`PrefixStore`][nnsight.modeling.vllm.prefix_store.PrefixStore]
keeps them, one entry per full cache block, and a later request's rows for its
cached prefix are read from it and joined with the rows of the tokens it does
run (``Requests.deliver``), the way the rows of a split prompt's pieces are.

An entry is named by ``scope`` and by a hash of the prompt up to the end of
its block. ``scope`` is the edit, the saved name, and the set of edits the
request runs: the values an edit reads depend on the edits that wrote before
it, which is also what the request's ``cache_salt`` says (``bind_edits``).

ponytail: held in this process's memory with no limit and no eviction. An
entry depends only on the tokens and the edits, so it stays valid when vLLM
evicts the block; move it to disk, with a size limit, when the store is kept.

Not covered: a cached prefix that reaches into tokens an earlier request
generated. A block that saves at the prefill only never saw those tokens, so
no rows exist; that request gets an error and its edit takes ``cache=False``.
"""

from __future__ import annotations

import hashlib
from functools import reduce
from typing import Any

import numpy as np

from .vectorized import cut, joined


class PrefixStore:
    """Rows saved for full blocks of ``block`` tokens, by scope and prompt prefix."""

    def __init__(self, block: int) -> None:
        self.block = block
        self.rows: dict[tuple, Any] = {}

    def keys(self, tokens: list, upto: int) -> list[bytes]:
        """One key per full block of ``tokens[:upto]``: a hash of the prompt through that block."""
        digest, out = hashlib.blake2b(digest_size=16), []
        for start in range(0, upto - upto % self.block, self.block):
            digest.update(np.asarray(tokens[start : start + self.block], dtype=np.int64).tobytes())
            out.append(digest.digest())
        return out

    def put(self, scope: tuple, tokens: list, covered: int, part: Any) -> None:
        """Keep ``part``, a request's saved value whose rows are those of ``tokens[:covered]``."""
        for index, key in enumerate(self.keys(tokens, covered)):
            if (scope, key) not in self.rows:
                self.rows[scope, key] = cut(part, index * self.block, (index + 1) * self.block)

    def get(self, scope: tuple, tokens: list, cached: int) -> Any:
        """The saved value's rows for ``tokens[:cached]``, or ``None`` when a block of them was never kept."""
        blocks = [self.rows.get((scope, key)) for key in self.keys(tokens, cached)]
        if not blocks or cached % self.block or any(block is None for block in blocks):
            return None
        return reduce(joined, blocks)
