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

"""SuffixCache invariant tests — pure CPU, no torch imports.

Locks the public contract of :class:`SuffixCache`:

- insert + greedy-emit: tokens following the longest matching suffix come back
  in frequency order;
- per-request isolation: with global disabled, request A's data does not
  affect request B's queries;
- end-of-life: ``end_request`` drops a tree; idempotent;
- LRU eviction at the per-request map level for callers that forget to call
  ``end_request``;
- global cache: opt-in; FIFO over completed-request contributions; rebuild
  on eviction; per-request match still wins above the fallback threshold;
- max_tree_depth truncation.
"""

from __future__ import annotations

import os
import sys
import unittest

# CI registration (AST-parsed, runtime no-op). Registered on runtime-1gpu
# because the broader CI runner expects every test file in test/runtime to
# be tagged; this file itself does not touch the GPU.
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=15, suite="runtime-1gpu")

from tokenspeed.runtime.cache.suffix_cache import (  # noqa: E402
    SuffixCache,
    SuffixNode,
    iter_emit_path,
)


class TestSuffixCacheInsertAndQuery(unittest.TestCase):
    def test_no_match_returns_empty(self) -> None:
        cache = SuffixCache(max_tree_depth=8)
        cache.update("rid-0", [10, 20, 30])
        # Context that has never been seen → empty draft.
        self.assertEqual(cache.query("rid-0", [99, 98, 97], max_draft_len=4), [])

    def test_max_draft_len_zero_returns_empty(self) -> None:
        cache = SuffixCache(max_tree_depth=8)
        cache.update("rid-0", [1, 2, 3, 4])
        self.assertEqual(cache.query("rid-0", [1, 2], max_draft_len=0), [])

    def test_basic_continuation(self) -> None:
        cache = SuffixCache(max_tree_depth=8)
        cache.update("rid-0", [1, 2, 3, 4, 5])
        # After context [1, 2], the next token in the only sequence is 3.
        self.assertEqual(cache.query("rid-0", [1, 2], max_draft_len=3), [3, 4, 5])

    def test_greedy_picks_highest_frequency_branch(self) -> None:
        cache = SuffixCache(max_tree_depth=8)
        # token 7 -> 100 appears 3 times; token 7 -> 200 appears 1 time.
        cache.update("rid-0", [7, 100, 9])
        cache.update("rid-0", [7, 100, 9])
        cache.update("rid-0", [7, 100, 9])
        cache.update("rid-0", [7, 200, 8])
        out = cache.query("rid-0", [7], max_draft_len=2)
        self.assertEqual(out, [100, 9])

    def test_longest_suffix_match_preferred(self) -> None:
        cache = SuffixCache(max_tree_depth=8)
        # Very different continuations after [9] alone vs. [4, 5, 6, 9].
        cache.update("rid-0", [4, 5, 6, 9, 100, 101])
        cache.update("rid-0", [11, 12, 9, 200, 201])
        # Walk picks the longer matching suffix [4, 5, 6, 9] first.
        out = cache.query("rid-0", [4, 5, 6, 9], max_draft_len=2)
        self.assertEqual(out, [100, 101])
        # Bare [9] context: shorter walk falls through to the [9, ...] root.
        # Both [9, 100, ...] (count 1 by way of the longer chain) and
        # [9, 200, ...] (count 1) are seen; tiebreaker is smallest token.
        out_short = cache.query("rid-0", [99, 98, 9], max_draft_len=1)
        self.assertEqual(out_short, [100])

    def test_max_tree_depth_truncates_inserts(self) -> None:
        cache = SuffixCache(max_tree_depth=2)
        cache.update("rid-0", [1, 2, 3, 4])
        # With depth=2, paths from the root only go 2 levels deep:
        # 1 -> 2, 2 -> 3, 3 -> 4 are inserted but
        # 1 -> 2 -> 3 is NOT (start=0 truncates after [1, 2]).
        # So query [1, 2] sees terminus at depth 2 with no children.
        # Walk shorter: [2] terminates at node 2, child 3 exists.
        self.assertEqual(cache.query("rid-0", [1, 2], max_draft_len=3), [3])
        self.assertEqual(cache.query("rid-0", [2], max_draft_len=3), [3])
        self.assertEqual(cache.query("rid-0", [3], max_draft_len=3), [4])

    def test_per_request_isolation(self) -> None:
        cache = SuffixCache(max_tree_depth=8, enable_global=False)
        cache.update("rid-A", [1, 2, 100])
        cache.update("rid-B", [1, 2, 200])
        # Each request only sees its own continuations.
        self.assertEqual(cache.query("rid-A", [1, 2], max_draft_len=1), [100])
        self.assertEqual(cache.query("rid-B", [1, 2], max_draft_len=1), [200])

    def test_query_unknown_rid_returns_empty(self) -> None:
        cache = SuffixCache(max_tree_depth=8)
        self.assertEqual(cache.query("ghost", [1, 2], max_draft_len=4), [])


class TestSuffixCacheLifecycle(unittest.TestCase):
    def test_end_request_drops_tree(self) -> None:
        cache = SuffixCache(max_tree_depth=8)
        cache.update("rid-0", [1, 2, 3])
        self.assertEqual(cache.active_request_count, 1)
        cache.end_request("rid-0")
        self.assertEqual(cache.active_request_count, 0)
        # Subsequent query on the dead rid returns empty.
        self.assertEqual(cache.query("rid-0", [1, 2], max_draft_len=2), [])

    def test_end_request_idempotent(self) -> None:
        cache = SuffixCache(max_tree_depth=8)
        cache.end_request("never-existed")  # should not raise
        cache.update("rid-0", [1, 2])
        cache.end_request("rid-0")
        cache.end_request("rid-0")  # second call is a no-op
        self.assertEqual(cache.active_request_count, 0)

    def test_update_after_end_reinitializes(self) -> None:
        cache = SuffixCache(max_tree_depth=8)
        cache.update("rid-0", [1, 2, 3])
        cache.end_request("rid-0")
        cache.update("rid-0", [9, 8, 7])
        # New tree, only the second update visible.
        self.assertEqual(cache.query("rid-0", [9], max_draft_len=2), [8, 7])
        self.assertEqual(cache.query("rid-0", [1], max_draft_len=2), [])

    def test_lru_eviction_when_max_active_exceeded(self) -> None:
        cache = SuffixCache(max_tree_depth=8, max_active_requests=2)
        cache.update("rid-A", [1, 2])
        cache.update("rid-B", [3, 4])
        # Touching rid-A bumps it to most-recent.
        cache.query("rid-A", [1], max_draft_len=1)
        cache.update("rid-C", [5, 6])  # exceeds cap → drop oldest (rid-B)
        self.assertEqual(cache.active_request_count, 2)
        self.assertEqual(cache.query("rid-A", [1], max_draft_len=1), [2])
        self.assertEqual(cache.query("rid-C", [5], max_draft_len=1), [6])
        # rid-B was evicted.
        self.assertEqual(cache.query("rid-B", [3], max_draft_len=1), [])


class TestSuffixCacheGlobal(unittest.TestCase):
    def test_global_disabled_by_default(self) -> None:
        cache = SuffixCache(max_tree_depth=8)
        # Even after end_request with stream, querying a fresh rid returns
        # nothing because global is disabled.
        cache.update("rid-A", [1, 2, 3, 4])
        cache.end_request("rid-A", full_token_stream=[1, 2, 3, 4])
        self.assertEqual(cache.query("rid-fresh", [1, 2], max_draft_len=2), [])

    def test_global_carries_completed_data(self) -> None:
        cache = SuffixCache(
            max_tree_depth=8,
            enable_global=True,
            global_fallback_threshold=4,  # ensure global is consulted
        )
        cache.update("rid-A", [1, 2, 3, 4, 5])
        cache.end_request("rid-A", full_token_stream=[1, 2, 3, 4, 5])
        # Fresh rid, no per-request data, falls back to global.
        out = cache.query("rid-fresh", [1, 2], max_draft_len=3)
        self.assertEqual(out, [3, 4, 5])

    def test_global_fifo_eviction_rebuild(self) -> None:
        cache = SuffixCache(
            max_tree_depth=8,
            enable_global=True,
            global_max_completed=2,
            global_fallback_threshold=4,
        )
        # Three completions → first one falls out of the FIFO and is gone.
        cache.update("r0", [1, 2, 100])
        cache.end_request("r0", full_token_stream=[1, 2, 100])
        cache.update("r1", [1, 2, 200])
        cache.end_request("r1", full_token_stream=[1, 2, 200])
        cache.update("r2", [1, 2, 300])
        cache.end_request("r2", full_token_stream=[1, 2, 300])
        # After eviction + rebuild: only [1, 2, 200] and [1, 2, 300] remain,
        # so children of (1, 2) are 200 and 300, both count 1.
        out = cache.query("rid-fresh", [1, 2], max_draft_len=1)
        self.assertIn(out, ([200], [300]))

    def test_per_request_match_wins_above_threshold(self) -> None:
        cache = SuffixCache(
            max_tree_depth=8,
            enable_global=True,
            global_fallback_threshold=2,
        )
        # Build a global with one continuation; build a per-request with a
        # different continuation that is at least threshold long.
        cache.update("seed", [1, 2, 3, 99])
        cache.end_request("seed", full_token_stream=[1, 2, 3, 99])
        cache.update("rid-A", [1, 2, 3, 88, 89])
        # Per-request returns [88, 89] (length 2 >= threshold);
        # global is NOT consulted, even though it would propose 99.
        out = cache.query("rid-A", [1, 2, 3], max_draft_len=2)
        self.assertEqual(out, [88, 89])


class TestSuffixCacheStats(unittest.TestCase):
    def test_stats_track_queries_and_hits(self) -> None:
        cache = SuffixCache(max_tree_depth=8)
        cache.update("rid-0", [1, 2, 3])
        # Hit + miss + hit.
        cache.query("rid-0", [1], max_draft_len=2)
        cache.query("rid-0", [99], max_draft_len=2)
        cache.query("rid-0", [2], max_draft_len=2)

        stats = cache.stats()
        self.assertEqual(stats.update_count, 1)
        self.assertEqual(stats.query_count, 3)
        self.assertEqual(stats.query_hit_count, 2)
        # First hit emits 2 tokens [2, 3], second hit emits [3].
        self.assertEqual(stats.total_tokens_emitted, 3)
        self.assertEqual(stats.active_request_count, 1)


class TestSuffixCacheValidation(unittest.TestCase):
    def test_max_tree_depth_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            SuffixCache(max_tree_depth=0)

    def test_max_active_requests_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            SuffixCache(max_active_requests=0)

    def test_global_max_completed_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            SuffixCache(global_max_completed=0)


class TestIterEmitPath(unittest.TestCase):
    def test_emit_from_root(self) -> None:
        root = SuffixNode()
        a = SuffixNode(count=2)
        b = SuffixNode(count=5)
        root.children[1] = a
        root.children[2] = b
        a.children[10] = SuffixNode(count=2)
        b.children[20] = SuffixNode(count=5)
        # Highest count first (token 2 -> 5 beats 1 -> 2).
        out = list(iter_emit_path(root, max_len=3))
        self.assertEqual(out, [2, 20])


if __name__ == "__main__":
    unittest.main(verbosity=2)
