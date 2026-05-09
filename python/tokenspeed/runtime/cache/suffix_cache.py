# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Suffix tree cache for the model-free SUFFIX speculative-decoding drafter.

A per-request suffix tree is incrementally built from each request's accepted
output tokens. At each decode step, the drafter takes the trailing
``match_window`` tokens of the request as a context suffix, finds the longest
match in the tree, and emits the next ``max_draft_len`` continuation tokens
(ranked greedily by per-edge frequency counts) as the draft.

An optional global tree, opt-in via :class:`SuffixCache` constructor, accepts
contributions from completed requests so that long-lived servers benefit from
cross-request pattern reuse — the regime that motivates suffix decoding for
agentic workloads.

This module is **pure-Python and torch-free** by design: the cache lives on
CPU and is queried between forward steps. The drafter is responsible for the
H2D copy of proposed drafts into device-resident scratch.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Iterable, Sequence

__all__ = ["SuffixNode", "SuffixCache", "SuffixCacheStats"]


@dataclass(slots=True)
class SuffixNode:
    """Single node in a suffix tree.

    ``children`` maps a token id to the child node reached by appending that
    token. ``count`` is the number of times this node has been visited during
    insertion — the per-edge frequency the greedy proposer uses to rank
    continuations.
    """

    children: dict[int, "SuffixNode"] = field(default_factory=dict)
    count: int = 0


@dataclass
class SuffixCacheStats:
    """Lightweight metrics snapshot for telemetry and debugging."""

    update_count: int = 0
    query_count: int = 0
    query_hit_count: int = 0  # queries that returned at least one token
    total_tokens_emitted: int = 0
    active_request_count: int = 0
    global_completed_in_window: int = 0


class SuffixCache:
    """In-memory per-request (and optionally global) suffix tree.

    Single-threaded by contract: the drafter calls :meth:`update`,
    :meth:`query`, and :meth:`end_request` from the scheduler thread between
    forward steps. No locking is performed inside.

    Args:
        max_tree_depth: maximum depth of inserted suffix paths. Bounds memory
            per request to ``O(L * max_tree_depth)`` nodes worst case.
        max_active_requests: cap on the number of per-request trees retained
            simultaneously. When exceeded, the least-recently-touched tree
            that has not been explicitly :meth:`end_request`-ed is dropped
            with a warning log emitted by the caller.
        enable_global: when ``True``, completed-request contributions are
            folded into a global tree shared across new requests.
        global_max_completed: cap on the number of completed-request
            contributions remembered in the FIFO that backs the global tree.
            Eviction triggers an amortized rebuild of the global tree from
            the FIFO snapshot.
        global_fallback_threshold: minimum per-request match length above
            which the global tree is NOT consulted. Below this threshold,
            the per-request match is checked against the global tree's
            match and the longer one wins.
    """

    def __init__(
        self,
        max_tree_depth: int = 24,
        max_active_requests: int = 1024,
        enable_global: bool = False,
        global_max_completed: int = 10_000,
        global_fallback_threshold: int = 4,
    ) -> None:
        if max_tree_depth < 1:
            raise ValueError("max_tree_depth must be >= 1")
        if max_active_requests < 1:
            raise ValueError("max_active_requests must be >= 1")
        if global_max_completed < 1:
            raise ValueError("global_max_completed must be >= 1")
        self._max_depth = int(max_tree_depth)
        self._max_active = int(max_active_requests)
        self._enable_global = bool(enable_global)
        self._global_max_completed = int(global_max_completed)
        self._global_fallback_threshold = int(global_fallback_threshold)

        # Per-request trees keyed by request id. OrderedDict gives us O(1)
        # LRU-bump (move_to_end) on touch and O(1) eviction at the front.
        self._per_request: OrderedDict[str, SuffixNode] = OrderedDict()

        # Optional global tree built from completed-request contributions.
        # We hold contributions verbatim in a deque so eviction can rebuild
        # the global tree without per-edge decrement bookkeeping (which
        # would cost as much as a rebuild but be more error-prone).
        self._global: SuffixNode | None = SuffixNode() if self._enable_global else None
        self._global_completed: deque[list[int]] = deque(
            maxlen=self._global_max_completed if self._enable_global else 1
        )

        # Stats
        self._stats = SuffixCacheStats()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, rid: str, new_tokens: Sequence[int]) -> None:
        """Insert all suffixes anchored within ``new_tokens`` (up to
        ``max_tree_depth`` long) into the per-request tree.

        Idempotency: a tree is created on first call for a fresh ``rid``.
        Subsequent calls extend the same tree.
        """
        if not new_tokens:
            return
        self._stats.update_count += 1

        node = self._per_request.get(rid)
        if node is None:
            node = SuffixNode()
            self._per_request[rid] = node
            self._evict_per_request_if_needed()
        else:
            self._per_request.move_to_end(rid)

        n = len(new_tokens)
        depth = self._max_depth
        for start in range(n):
            self._insert_substring(node, new_tokens, start, min(start + depth, n))

    def query(
        self,
        rid: str,
        context_suffix: Sequence[int],
        max_draft_len: int,
    ) -> list[int]:
        """Return up to ``max_draft_len`` greedy-best continuation tokens for
        the given context.

        ``context_suffix`` is the trailing portion of the request's accepted
        token stream. The longest matching suffix of ``context_suffix`` is
        located in the per-request tree; from the terminal node, children
        are emitted greedily by ``count`` until ``max_draft_len`` tokens are
        produced or the walk has no children.

        When :attr:`_enable_global` is set and the per-request match is
        shorter than :attr:`_global_fallback_threshold`, the global tree is
        consulted and the longer continuation wins.
        """
        if max_draft_len <= 0 or not context_suffix:
            return []

        self._stats.query_count += 1

        per_req_root = self._per_request.get(rid)
        if per_req_root is not None:
            self._per_request.move_to_end(rid)

        per_req_draft = (
            self._best_continuation(per_req_root, context_suffix, max_draft_len)
            if per_req_root is not None
            else []
        )

        if (
            self._enable_global
            and self._global is not None
            and len(per_req_draft) < self._global_fallback_threshold
        ):
            global_draft = self._best_continuation(
                self._global, context_suffix, max_draft_len
            )
            if len(global_draft) > len(per_req_draft):
                per_req_draft = global_draft

        if per_req_draft:
            self._stats.query_hit_count += 1
            self._stats.total_tokens_emitted += len(per_req_draft)
        return per_req_draft

    def end_request(
        self, rid: str, full_token_stream: Sequence[int] | None = None
    ) -> None:
        """Drop the per-request tree for ``rid``. Idempotent.

        When :attr:`_enable_global` is set and ``full_token_stream`` is
        provided, the stream is folded into the global tree (FIFO of
        completed-request contributions, bounded by
        :attr:`_global_max_completed`). When the FIFO evicts an old entry,
        the global tree is rebuilt from the current snapshot.
        """
        if rid in self._per_request:
            del self._per_request[rid]

        if self._enable_global and full_token_stream:
            tokens = list(full_token_stream)
            previously_full = len(self._global_completed) >= self._global_max_completed
            self._global_completed.append(tokens)
            if previously_full:
                # FIFO evicted at least one old contribution; rebuild the
                # global tree from the deque snapshot.
                self._rebuild_global()
            else:
                # Just incrementally insert the new contribution.
                assert self._global is not None
                self._insert_into_tree(self._global, tokens)

    def stats(self) -> SuffixCacheStats:
        """Snapshot current stats. Returned object is a copy."""
        return SuffixCacheStats(
            update_count=self._stats.update_count,
            query_count=self._stats.query_count,
            query_hit_count=self._stats.query_hit_count,
            total_tokens_emitted=self._stats.total_tokens_emitted,
            active_request_count=len(self._per_request),
            global_completed_in_window=len(self._global_completed),
        )

    @property
    def max_tree_depth(self) -> int:
        return self._max_depth

    @property
    def enable_global(self) -> bool:
        return self._enable_global

    @property
    def active_request_count(self) -> int:
        return len(self._per_request)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _insert_substring(
        self,
        root: SuffixNode,
        tokens: Sequence[int],
        start: int,
        end: int,
    ) -> None:
        """Walk ``tokens[start:end]`` from ``root``, creating children as
        needed and incrementing each visited child's ``count`` by 1."""
        node = root
        for i in range(start, end):
            tok = tokens[i]
            child = node.children.get(tok)
            if child is None:
                child = SuffixNode()
                node.children[tok] = child
            child.count += 1
            node = child

    def _insert_into_tree(self, root: SuffixNode, tokens: Sequence[int]) -> None:
        """Insert all suffixes anchored within ``tokens`` into ``root``.

        Used for both per-request inserts (via :meth:`update`) and global
        rebuild (via :meth:`_rebuild_global`).
        """
        n = len(tokens)
        depth = self._max_depth
        for start in range(n):
            self._insert_substring(root, tokens, start, min(start + depth, n))

    def _evict_per_request_if_needed(self) -> None:
        """When the per-request map exceeds the cap, drop the oldest entry.

        This only fires if the caller forgets to call :meth:`end_request` for
        a finished request. Active requests are not detectable from inside
        the cache, so we evict by access recency. Drafters that follow the
        documented lifecycle should never hit this path.
        """
        while len(self._per_request) > self._max_active:
            self._per_request.popitem(last=False)

    def _best_continuation(
        self,
        root: SuffixNode | None,
        context_suffix: Sequence[int],
        max_draft_len: int,
    ) -> list[int]:
        """Find the longest matching suffix of ``context_suffix`` in the tree
        rooted at ``root``, then greedy-emit children by ``count``.
        """
        if root is None or not context_suffix:
            return []

        # Walk the longest matching suffix. We try the longest prefix of the
        # context (limited by tree depth) first, falling back to shorter ones.
        ctx_len = len(context_suffix)
        # Cap the walk at max_depth - 1 so there is at least one level left
        # below the walk terminus to emit a continuation child.
        walk_cap = max(1, self._max_depth - 1)
        max_walk = min(ctx_len, walk_cap)

        for walk in range(max_walk, 0, -1):
            terminus = root
            ok = True
            for i in range(ctx_len - walk, ctx_len):
                child = terminus.children.get(context_suffix[i])
                if child is None:
                    ok = False
                    break
                terminus = child
            if ok and terminus.children:
                return self._greedy_emit(terminus, max_draft_len)

        # No match at any walk length. Try emitting from the root itself —
        # this is essentially "what's the most-frequent first token across
        # everything we've seen", which is sometimes useful for a global
        # tree fallback but trivial / noisy for per-request trees. For
        # safety we do NOT emit from root unless the per-request tree is
        # the global tree (i.e. cross-request frequency).
        # We err on the side of returning [] here — a non-match is reported
        # as an empty draft, and the drafter falls back to no-draft.
        return []

    def _greedy_emit(self, node: SuffixNode, max_draft_len: int) -> list[int]:
        """Emit up to ``max_draft_len`` tokens, picking the highest-count
        child at each step. Stops when the current node has no children.
        """
        out: list[int] = []
        for _ in range(max_draft_len):
            if not node.children:
                break
            # Largest count wins; tiebreak by smallest token id for
            # determinism.
            best_tok = -1
            best_count = -1
            for tok, child in node.children.items():
                if child.count > best_count or (
                    child.count == best_count and (best_tok < 0 or tok < best_tok)
                ):
                    best_tok = tok
                    best_count = child.count
            if best_tok < 0:
                break
            out.append(best_tok)
            node = node.children[best_tok]
        return out

    def _rebuild_global(self) -> None:
        """Rebuild the global tree from the current FIFO snapshot.

        Amortized: invoked only on FIFO eviction, with cost ``O(N * D)``
        where ``N`` is the number of tokens across all retained
        contributions and ``D`` is :attr:`max_tree_depth`. Smaller than the
        per-step decode cost in any realistic configuration.
        """
        new_root = SuffixNode()
        for contribution in self._global_completed:
            self._insert_into_tree(new_root, contribution)
        self._global = new_root


def iter_emit_path(root: SuffixNode, max_len: int, picker=None) -> Iterable[int]:
    """Convenience iterator: greedy-emit from a root node.

    Exported for tests and for callers that want a different emission policy
    than :meth:`SuffixCache._greedy_emit`. ``picker`` selects the next child
    given the current node's ``children`` dict; default is highest count
    with tiebreak by smallest id.
    """
    if picker is None:

        def picker(children: dict[int, SuffixNode]) -> tuple[int, SuffixNode] | None:
            best_tok = -1
            best_count = -1
            best_child = None
            for tok, child in children.items():
                if child.count > best_count or (
                    child.count == best_count and (best_tok < 0 or tok < best_tok)
                ):
                    best_tok = tok
                    best_count = child.count
                    best_child = child
            if best_tok < 0:
                return None
            return best_tok, best_child

    node = root
    for _ in range(max_len):
        if not node.children:
            return
        choice = picker(node.children)
        if choice is None:
            return
        tok, node = choice
        yield tok
