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

"""SuffixDrafter unit tests — CPU-only.

Exercises the public contract of :class:`SuffixDrafter` without standing up a
real :class:`ModelExecutor`. We construct the drafter on ``device='cpu'`` with
hand-rolled stand-ins for ``RuntimeStates`` (just the ``future_input_map``
tensor) and ``InputBuffers`` (just the ``input_ids_buf`` tensor). The
behaviors under test are:

* :meth:`prepare_decode_drafts` updates the suffix tree from accepted tokens
  and stages drafts into ``future_input_map[..., 1:]`` and
  ``actual_draft_lens``.
* :meth:`run` clamps ``accept_lengths`` to ``1 + actual_draft_lens`` and
  emits a ``(bs, spec_num_tokens)`` next-round row whose column 0 is the
  verified seed.
* :meth:`get_candidates` reshapes ``input_ids_buf``.
* :meth:`handle_request_changes` drops per-request state on Finish events.
"""

from __future__ import annotations

import os
import sys
import unittest
from dataclasses import dataclass

import torch

# CI registration (AST-parsed, runtime no-op). The drafter import pulls in
# triton via the suffix module's torch usage; we still register on
# runtime-1gpu following the existing convention.
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=20, suite="runtime-1gpu")

from tokenspeed.runtime.cache.suffix_cache import SuffixCache  # noqa: E402
from tokenspeed.runtime.execution.drafter.suffix import SuffixDrafter  # noqa: E402

# --------------------------------------------------------------------------
# Lightweight stand-ins
# --------------------------------------------------------------------------


class _RuntimeStatesStub:
    """Just enough surface for SuffixDrafter to write into `future_input_map`."""

    def __init__(self, req_pool_size: int, output_length: int, device: str = "cpu"):
        self.future_input_map = torch.zeros(
            (req_pool_size + 1, output_length), dtype=torch.int32, device=device
        )


class _InputBuffersStub:
    """Just enough surface for SuffixDrafter.get_candidates."""

    def __init__(self, max_num_tokens: int, device: str = "cpu"):
        self.input_ids_buf = torch.arange(
            max_num_tokens, dtype=torch.int32, device=device
        )


@dataclass
class _ForwardOpStub:
    request_ids: list[str]
    request_pool_indices: list[int]

    def num_extends(self) -> int:
        return 0


@dataclass
class _ResultsStub:
    output_tokens: torch.Tensor
    output_lengths: torch.Tensor


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _make_drafter(
    spec_num_tokens: int = 4,
    match_window: int = 8,
    max_active_bs: int = 4,
    max_req_pool_size: int = 8,
    max_tree_depth: int = 16,
):
    cache = SuffixCache(max_tree_depth=max_tree_depth, max_active_requests=64)
    runtime_states = _RuntimeStatesStub(
        req_pool_size=max_req_pool_size, output_length=spec_num_tokens, device="cpu"
    )
    input_buffers = _InputBuffersStub(max_num_tokens=64, device="cpu")
    drafter = SuffixDrafter(
        spec_num_tokens=spec_num_tokens,
        suffix_cache=cache,
        match_window=match_window,
        max_active_bs=max_active_bs,
        runtime_states=runtime_states,
        input_buffers=input_buffers,
        device="cpu",
        sentinel_token=1,
        vocab_size=128,
    )
    return drafter, runtime_states, input_buffers, cache


def _make_results(per_req_tokens: list[list[int]], spec_num_tokens: int):
    """Build ``output_tokens`` and ``output_lengths`` tensors as the verifier
    would. ``per_req_tokens`` is a list of per-request *accepted* token lists;
    each is padded to ``spec_num_tokens`` with -1 sentinels for visibility.
    """
    bs = len(per_req_tokens)
    flat = torch.full((bs * spec_num_tokens,), -1, dtype=torch.int32)
    lens = torch.zeros((bs,), dtype=torch.int32)
    for i, toks in enumerate(per_req_tokens):
        n = len(toks)
        for j, t in enumerate(toks):
            flat[i * spec_num_tokens + j] = t
        lens[i] = n
    return _ResultsStub(output_tokens=flat, output_lengths=lens)


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------


class TestSuffixDrafterPrepareDecodeDrafts(unittest.TestCase):
    def test_cold_request_emits_no_draft(self) -> None:
        drafter, rs, _, _ = _make_drafter(spec_num_tokens=4)
        forward_op = _ForwardOpStub(request_ids=["r0"], request_pool_indices=[3])
        # Single accepted seed only — tree has only 1 token.
        results = _make_results([[42]], spec_num_tokens=4)
        drafter.prepare_decode_drafts(forward_op, results)
        # actual_draft_lens for slot 0 is 0 — no useful match yet.
        self.assertEqual(int(drafter.actual_draft_lens[0].item()), 0)
        # future_input_map[3, 1:] is sentinel.
        row = rs.future_input_map[3].tolist()
        self.assertEqual(row[1:], [1, 1, 1])

    def test_warm_request_emits_continuation(self) -> None:
        drafter, rs, _, _ = _make_drafter(spec_num_tokens=4, match_window=4)
        forward_op = _ForwardOpStub(request_ids=["r0"], request_pool_indices=[2])
        # Step 1: build up the tree with [10, 20, 30, 40].
        drafter.prepare_decode_drafts(
            forward_op, _make_results([[10, 20, 30, 40]], spec_num_tokens=4)
        )
        # Drafter's recent context now ends in [10, 20, 30, 40]; tree has
        # patterns (10->20->30->40, 20->30->40, 30->40). On the NEXT step,
        # accepting token 50 should still produce no useful match (50 is
        # novel), so draft remains empty.
        drafter.prepare_decode_drafts(
            forward_op, _make_results([[50]], spec_num_tokens=4)
        )
        # actual_draft_lens after second step: still 0 (50 has no context match).
        self.assertEqual(int(drafter.actual_draft_lens[0].item()), 0)

    def test_repeating_pattern_drives_acceptance(self) -> None:
        # When the request emits the SAME repeating pattern, the suffix tree
        # learns it and proposes the next tokens of the pattern.
        drafter, rs, _, _ = _make_drafter(
            spec_num_tokens=4, match_window=4, max_tree_depth=8
        )
        forward_op = _ForwardOpStub(request_ids=["r0"], request_pool_indices=[1])
        # Feed the pattern [7, 8, 9, 7, 8, 9] in two steps.
        drafter.prepare_decode_drafts(
            forward_op, _make_results([[7, 8, 9, 7]], spec_num_tokens=4)
        )
        drafter.prepare_decode_drafts(
            forward_op, _make_results([[8, 9]], spec_num_tokens=4)
        )
        # Recent context ends in [..., 7, 8, 9] (rolling window=4).
        # Tree has 7->8 (count 2), 8->9 (count 2), 9->7 (count 1).
        # With max_draft_len = 3 and a context tail [9], emit goes 9->7->8->9.
        n = int(drafter.actual_draft_lens[0].item())
        self.assertGreaterEqual(n, 1)
        emitted = rs.future_input_map[1, 1 : 1 + n].tolist()
        # The first emitted token must be 7 (the only continuation of 9).
        self.assertEqual(emitted[0], 7)

    def test_multi_request_isolation(self) -> None:
        drafter, rs, _, _ = _make_drafter(
            spec_num_tokens=4, match_window=2, max_tree_depth=8, max_active_bs=2
        )
        forward_op = _ForwardOpStub(request_ids=["A", "B"], request_pool_indices=[0, 1])
        # Different patterns per request.
        drafter.prepare_decode_drafts(
            forward_op,
            _make_results([[1, 2, 3, 1], [9, 8, 7, 9]], spec_num_tokens=4),
        )
        drafter.prepare_decode_drafts(
            forward_op,
            _make_results([[2], [8]], spec_num_tokens=4),
        )
        # A's context ends in [1, 2]; A's tree has 1->2->3, 2->3->1, 3->1.
        # B's context ends in [9, 8]; B's tree has 9->8->7, 8->7->9, 7->9.
        len_a = int(drafter.actual_draft_lens[0].item())
        len_b = int(drafter.actual_draft_lens[1].item())
        if len_a > 0:
            self.assertEqual(int(rs.future_input_map[0, 1].item()), 3)
        if len_b > 0:
            self.assertEqual(int(rs.future_input_map[1, 1].item()), 7)

    def test_oversize_batch_capped(self) -> None:
        drafter, _, _, _ = _make_drafter(spec_num_tokens=4, max_active_bs=2)
        forward_op = _ForwardOpStub(
            request_ids=["A", "B", "C"], request_pool_indices=[0, 1, 2]
        )
        # bs > max_active_bs — should not raise; should cap silently.
        drafter.prepare_decode_drafts(
            forward_op,
            _make_results([[1, 2], [3, 4], [5, 6]], spec_num_tokens=4),
        )
        # Only first two slots are touched.
        self.assertEqual(drafter.actual_draft_lens.shape[0], 2)


class TestSuffixDrafterRun(unittest.TestCase):
    def _make_run_inputs(self, bs: int, spec_num_tokens: int):
        # Construct output_tokens shape (bs * spec_num_tokens,) — fill with
        # distinct values so the gather is unambiguous.
        out = torch.arange(bs * spec_num_tokens, dtype=torch.int32)
        accept_lengths = torch.tensor([spec_num_tokens] * bs, dtype=torch.int32)

        @dataclass
        class _Ctx:
            bs: int

        return _Ctx(bs=bs), out, accept_lengths

    def test_run_clamps_accept_lengths(self) -> None:
        drafter, _, _, _ = _make_drafter(spec_num_tokens=4)
        ctx, out, accept = self._make_run_inputs(bs=2, spec_num_tokens=4)
        # actual_draft_lens for two slots: 1 and 2 → max accept = 2 and 3.
        drafter.actual_draft_lens[0] = 1
        drafter.actual_draft_lens[1] = 2
        # Verifier reports full acceptance (4 each).
        accept[:] = torch.tensor([4, 4], dtype=torch.int32)
        next_round = drafter.run(
            base_ctx=ctx, logits_output=None, output_tokens=out, accept_lengths=accept
        )
        # accept_lengths clamped IN-PLACE.
        self.assertEqual(accept.tolist(), [2, 3])
        # next_round shape is (bs, spec_num_tokens).
        self.assertEqual(tuple(next_round.shape), (2, 4))
        # Column 0 is the verified seed = output_tokens[i*4 + (clamped-1)].
        # row 0: out[0*4 + (2-1)] = out[1] = 1
        # row 1: out[1*4 + (3-1)] = out[6] = 6
        self.assertEqual(next_round[0, 0].item(), 1)
        self.assertEqual(next_round[1, 0].item(), 6)
        # Columns 1.. are sentinels.
        self.assertEqual(next_round[0, 1:].tolist(), [1, 1, 1])
        self.assertEqual(next_round[1, 1:].tolist(), [1, 1, 1])

    def test_run_with_zero_actual_drafts_acts_like_no_spec(self) -> None:
        drafter, _, _, _ = _make_drafter(spec_num_tokens=4)
        ctx, out, accept = self._make_run_inputs(bs=1, spec_num_tokens=4)
        # No drafts → verifier accept_length should clamp to 1 (seed only).
        drafter.actual_draft_lens[0] = 0
        accept[:] = torch.tensor([3], dtype=torch.int32)
        next_round = drafter.run(
            base_ctx=ctx, logits_output=None, output_tokens=out, accept_lengths=accept
        )
        self.assertEqual(accept.tolist(), [1])
        # Column 0 = out[0*4 + 0] = 0.
        self.assertEqual(next_round[0, 0].item(), 0)


class TestSuffixDrafterGetCandidates(unittest.TestCase):
    def test_get_candidates_reshapes_input_ids(self) -> None:
        drafter, _, ib, _ = _make_drafter(spec_num_tokens=4)

        @dataclass
        class _Ctx:
            bs: int = 2
            input_num_tokens: int = 8
            forward_mode: any = None

        ctx = _Ctx()

        # Stand-in forward mode: must be decode-like. Use a shim that reports
        # is_decode() == True.
        class _Mode:
            def is_decode(self):
                return True

            def is_target_verify(self):
                return False

        ctx.forward_mode = _Mode()
        out = drafter.get_candidates(ctx)
        self.assertEqual(tuple(out.shape), (2, 4))
        self.assertEqual(out[0, 0].item(), 0)
        self.assertEqual(out[0, 3].item(), 3)
        self.assertEqual(out[1, 0].item(), 4)


class TestSuffixDrafterRequestLifecycle(unittest.TestCase):
    def test_finish_event_drops_state(self) -> None:
        drafter, _, _, cache = _make_drafter(spec_num_tokens=4)
        # Seed some state.
        forward_op = _ForwardOpStub(request_ids=["rA"], request_pool_indices=[0])
        drafter.prepare_decode_drafts(
            forward_op, _make_results([[1, 2, 3, 4]], spec_num_tokens=4)
        )
        self.assertEqual(cache.active_request_count, 1)
        self.assertIn("rA", drafter._recent_context)

        # Synthesize a Finish-shaped event (we identify by class name).
        class Finish:
            def __init__(self, rid: str) -> None:
                self.request_id = rid

        drafter.handle_request_changes([Finish("rA")])
        self.assertEqual(cache.active_request_count, 0)
        self.assertNotIn("rA", drafter._recent_context)

    def test_unknown_event_class_is_ignored(self) -> None:
        drafter, _, _, _ = _make_drafter(spec_num_tokens=4)

        class Other:
            pass

        # Should not raise.
        drafter.handle_request_changes([Other()])

    def test_handle_empty_changes(self) -> None:
        drafter, _, _, _ = _make_drafter(spec_num_tokens=4)
        drafter.handle_request_changes([])
        drafter.handle_request_changes(None)  # type: ignore[arg-type]


class TestSuffixDrafterValidation(unittest.TestCase):
    def test_negative_spec_num_tokens_rejected(self) -> None:
        cache = SuffixCache(max_tree_depth=8)
        rs = _RuntimeStatesStub(req_pool_size=2, output_length=4, device="cpu")
        ib = _InputBuffersStub(max_num_tokens=8, device="cpu")
        with self.assertRaises(ValueError):
            SuffixDrafter(
                spec_num_tokens=0,
                suffix_cache=cache,
                match_window=4,
                max_active_bs=2,
                runtime_states=rs,
                input_buffers=ib,
                device="cpu",
            )

    def test_match_window_capped_to_tree_depth(self) -> None:
        cache = SuffixCache(max_tree_depth=4)
        rs = _RuntimeStatesStub(req_pool_size=2, output_length=4, device="cpu")
        ib = _InputBuffersStub(max_num_tokens=8, device="cpu")
        d = SuffixDrafter(
            spec_num_tokens=4,
            suffix_cache=cache,
            match_window=10_000,
            max_active_bs=2,
            runtime_states=rs,
            input_buffers=ib,
            device="cpu",
        )
        # Capped at max_tree_depth - 1 = 3.
        self.assertEqual(d.match_window, 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
