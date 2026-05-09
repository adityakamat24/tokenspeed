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

"""Model-free suffix-decoding drafter.

Architecture (see ``tasks/suffix_decoding_design.md``):

The drafter splits work between CPU and GPU phases to keep the captured CUDA
graph fully GPU-resident:

* :meth:`prepare_decode_drafts` — runs in the event loop **outside** the
  captured forward, between commits. Reads CPU-side accepted tokens, updates
  the per-request suffix tree, queries new drafts, and stages them via H2D
  into ``runtime_states.future_input_map[..., 1:]`` plus an internal
  ``actual_draft_lens`` GPU buffer.

* :meth:`get_candidates` — pure GPU reshape of ``input_ids_buf``; symmetric
  with :class:`Eagle`.

* :meth:`run` — pure GPU op that (a) clamps ``accept_lengths`` to
  ``1 + actual_draft_lens`` so sentinel-padded positions cannot be falsely
  accepted, (b) gathers the verified seed token, and (c) writes
  ``future_input_map[..., 0] = seed`` and the rest of the row to the sentinel
  value (overwritten by the next ``prepare_decode_drafts``).

* :meth:`handle_request_changes` — drops per-request tree state on
  ``ForwardEvent.Finish`` events emitted by the output processor.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import torch
from typing_extensions import override

from tokenspeed.runtime.cache.suffix_cache import SuffixCache
from tokenspeed.runtime.execution.drafter.base import ModelFreeDrafter

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.runtime_stats import RuntimeStates
    from tokenspeed.runtime.execution.types import ModelExecutionResult
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput

# Stdlib logging keeps this module importable on platforms without the
# tokenspeed.runtime.utils chain (which transitively imports the unix-only
# ``resource`` module). Production runs route through the standard logging
# handlers configured by the engine.
logger = logging.getLogger(__name__)


# Sentinel token written to the sentinel-padded positions of
# ``future_input_map[..., 1:]`` when no useful draft exists. Kept consistent
# with ``input_buffer.fill_input_buffers`` (token id ``1``) so any shared
# downstream "padding token id" assumption stays uniform.
_DEFAULT_SENTINEL_TOKEN: int = 1


class SuffixDrafter(ModelFreeDrafter):
    """Suffix-decoding drafter (chain-verified).

    Args:
        spec_num_tokens: total per-request slot count = 1 verified seed +
            ``spec_num_tokens - 1`` draft positions.
        suffix_cache: shared CPU-side suffix tree.
        match_window: number of trailing accepted tokens used as the query
            context. Bounded above by :attr:`SuffixCache.max_tree_depth - 1`.
        max_active_bs: max concurrent batch size — sizes the
            ``actual_draft_lens`` GPU buffer.
        runtime_states: shared :class:`RuntimeStates` (for
            ``future_input_map``).
        input_buffers: shared :class:`InputBuffers` (only ``input_ids_buf``
            is read in :meth:`get_candidates`).
        device: torch device string (typically ``"cuda"``).
        sentinel_token: token id used to pad unused draft positions. Default
            ``1`` matches the existing convention in
            ``input_buffer.fill_input_buffers``.
        vocab_size: target vocab size (validation only).
    """

    def __init__(
        self,
        spec_num_tokens: int,
        suffix_cache: SuffixCache,
        match_window: int,
        max_active_bs: int,
        runtime_states: RuntimeStates,
        input_buffers: InputBuffers,
        device: str = "cuda",
        sentinel_token: int = _DEFAULT_SENTINEL_TOKEN,
        vocab_size: int | None = None,
    ) -> None:
        super().__init__(spec_num_tokens=spec_num_tokens, vocab_size=vocab_size)

        if spec_num_tokens < 1:
            raise ValueError("spec_num_tokens must be >= 1")
        if match_window < 1:
            raise ValueError("match_window must be >= 1")
        if max_active_bs < 1:
            raise ValueError("max_active_bs must be >= 1")
        # Effective query window cannot exceed tree depth - 1 (we need at
        # least one level below the walk terminus to emit a child).
        self.match_window = int(
            min(match_window, max(1, suffix_cache.max_tree_depth - 1))
        )
        self.spec_num_draft_positions = int(spec_num_tokens - 1)
        self.max_active_bs = int(max_active_bs)

        self.suffix_cache = suffix_cache
        self.runtime_states = runtime_states
        self.input_buffers = input_buffers
        self.device = device
        self.sentinel_token = int(sentinel_token)

        # Per-request CPU-side rolling buffer of accepted tokens. Stores at
        # most ``match_window`` trailing tokens — enough for the query;
        # tree contents persist beyond this in :class:`SuffixCache`.
        self._recent_context: dict[str, list[int]] = {}

        # GPU-resident actual_draft_lens, one int32 per slot in the batch.
        # Filled per-step from CPU in :meth:`prepare_decode_drafts`. Read
        # in-graph by :meth:`run`.
        self.actual_draft_lens: torch.Tensor = torch.zeros(
            (self.max_active_bs,), dtype=torch.int32, device=self.device
        )

        # Pinned-CPU staging for H2D batch copy of drafts into
        # ``future_input_map[..., 1:]``. Reused across steps to avoid
        # per-step allocation. Shape: (max_active_bs, spec_num_draft_positions).
        # Pinned-memory only relevant on CUDA; on CPU torch ignores the flag.
        self._draft_staging_cpu = torch.full(
            (self.max_active_bs, max(self.spec_num_draft_positions, 1)),
            fill_value=self.sentinel_token,
            dtype=torch.int32,
            pin_memory=(device != "cpu" and torch.cuda.is_available()),
        )
        self._actual_draft_lens_cpu = torch.zeros(
            (self.max_active_bs,),
            dtype=torch.int32,
            pin_memory=(device != "cpu" and torch.cuda.is_available()),
        )

    # ------------------------------------------------------------------
    # Lifecycle hooks (called from event loop)
    # ------------------------------------------------------------------

    @override
    def prepare_decode_drafts(
        self,
        forward_op: Any,
        results: ModelExecutionResult,
    ) -> None:
        """CPU-side draft proposal for the next decode step.

        Called once per step from :meth:`event_loop._commit_forward_results`'s
        wake-up point, after the forward results are synced to CPU. Writes
        new drafts into ``runtime_states.future_input_map[req_pool_idx, 1:]``
        for every request in ``forward_op``, and into ``actual_draft_lens``.

        No-op for non-decode forward ops (prefill / mixed) since spec decode
        does not run for those.
        """
        if forward_op is None or results is None:
            return
        # Spec decode only fires on decode steps; ignore prefill / mixed
        # (extends > 0). The verifier path won't run for those either.
        if forward_op.num_extends() > 0:
            return

        request_ids: list[str] = list(forward_op.request_ids)
        bs = len(request_ids)
        if bs == 0 or self.spec_num_draft_positions == 0:
            return

        if bs > self.max_active_bs:
            logger.warning(
                "SuffixDrafter: batch size %d exceeds max_active_bs %d; "
                "capping draft preparation to the first %d requests.",
                bs,
                self.max_active_bs,
                self.max_active_bs,
            )
            bs = self.max_active_bs

        # CPU-side accepted tokens per request.
        # ``output_tokens`` shape: (bs * spec_num_tokens,) flat, int32 on CPU.
        # ``output_lengths`` shape: (bs,) int32 on CPU — number of accepted
        # tokens per request (always >= 1, includes the verified seed).
        output_tokens = results.output_tokens
        output_lengths = results.output_lengths
        if output_tokens is None or output_lengths is None:
            return
        # Defensive: results are post-sync, so .tolist() is cheap.
        out_t = output_tokens.tolist()
        out_l = output_lengths.tolist()

        spec_num_tokens = self.spec_num_tokens

        # 1) Update per-request trees + rolling context.
        for i in range(bs):
            rid = request_ids[i]
            n_accept = int(out_l[i])
            if n_accept <= 0:
                continue
            base = i * spec_num_tokens
            accepted = out_t[base : base + n_accept]
            self.suffix_cache.update(rid, accepted)
            ctx = self._recent_context.setdefault(rid, [])
            ctx.extend(accepted)
            # Keep only the trailing match_window tokens.
            if len(ctx) > self.match_window:
                del ctx[: len(ctx) - self.match_window]

        # 2) Query suffix cache for each request and stage into pinned CPU.
        # Reset to sentinels first.
        self._draft_staging_cpu[:bs].fill_(self.sentinel_token)
        self._actual_draft_lens_cpu[:bs].zero_()
        max_draft_len = self.spec_num_draft_positions
        for i in range(bs):
            rid = request_ids[i]
            ctx = self._recent_context.get(rid)
            if not ctx:
                continue
            draft = self.suffix_cache.query(rid, ctx, max_draft_len)
            if not draft:
                continue
            n = min(len(draft), max_draft_len)
            for j in range(n):
                self._draft_staging_cpu[i, j] = draft[j]
            self._actual_draft_lens_cpu[i] = n

        # 3) H2D — single batched copy of the (bs, max_draft_len) chunk and
        # the (bs,) length vector. Use ``req_pool_indices`` from the
        # forward_op to scatter into ``future_input_map``.
        req_pool_indices_cpu = torch.tensor(
            forward_op.request_pool_indices[:bs], dtype=torch.int64, pin_memory=False
        )
        req_pool_indices_dev = req_pool_indices_cpu.to(self.device, non_blocking=True)

        # future_input_map[req_pool_idx, 1:] = drafts
        # future_input_map shape is (req_pool_size+1, spec_num_tokens).
        drafts_dev = self._draft_staging_cpu[:bs].to(self.device, non_blocking=True)
        self.runtime_states.future_input_map[
            req_pool_indices_dev, 1 : 1 + max_draft_len
        ] = drafts_dev

        # actual_draft_lens[:bs] = lengths
        lens_dev = self._actual_draft_lens_cpu[:bs].to(self.device, non_blocking=True)
        self.actual_draft_lens[:bs].copy_(lens_dev)
        # Zero out the tail so any captured graph that reads stale tail
        # values cannot pick up a previous step's longer draft for a vacated
        # slot.
        if bs < self.max_active_bs:
            self.actual_draft_lens[bs:].zero_()

    @override
    def handle_request_changes(self, request_changes: list[Any]) -> None:
        """Drop per-request tree + rolling context on FinishEvent.

        Called from the event loop after :meth:`prepare_decode_drafts`.
        The caller guarantees ``request_changes`` is the merged list of
        events emitted by this step's ``post_process_forward_op``.
        """
        if not request_changes:
            return
        for ev in request_changes:
            # ``ForwardEvent.Finish`` is a pybind11-bound C++ class; check
            # by class name to avoid importing the symbol at module load.
            if type(ev).__name__ != "Finish":
                continue
            rid = getattr(ev, "request_id", None)
            if rid is None:
                continue
            self.suffix_cache.end_request(rid)
            self._recent_context.pop(rid, None)

    # ------------------------------------------------------------------
    # In-graph GPU ops (captured)
    # ------------------------------------------------------------------

    @override
    def get_candidates(self, base_ctx: ForwardContext) -> torch.Tensor | None:
        """Reshape current ``input_ids_buf`` into per-request candidate rows.

        Symmetric with :meth:`Eagle.get_candidates`. Pure GPU op, captured.
        """
        if not (
            base_ctx.forward_mode.is_decode()
            or base_ctx.forward_mode.is_target_verify()
        ):
            return None
        return self.input_buffers.input_ids_buf[: base_ctx.input_num_tokens].reshape(
            base_ctx.bs, self.spec_num_tokens
        )

    @override
    def run(
        self,
        base_ctx: ForwardContext,
        logits_output: LogitsProcessorOutput,
        output_tokens: torch.Tensor,
        accept_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Clamp acceptance, build the next-round seed row.

        This runs INSIDE the captured CUDA graph. Three GPU ops:

        1. Clamp ``accept_lengths`` in place to ``1 + actual_draft_lens[:bs]``
           so any sentinel position the model coincidentally argmaxed
           cannot be reported as accepted.

        2. Gather the verified seed token (the last accepted token per
           request from the flat ``output_tokens``).

        3. Build a ``(bs, spec_num_tokens)`` next-round row with the seed
           in column 0 and ``sentinel_token`` in columns ``1..N-1``. The
           sentinel positions are overwritten by the next call to
           :meth:`prepare_decode_drafts` between forward steps.
        """
        bs = base_ctx.bs

        # 1. Clamp accept_lengths in place. accept_lengths is shape (bs,)
        # int32, and is the buffer the verifier filled. Subsequent reads
        # by ``_update_runtime_state`` and the post-process pipeline see
        # the clamped values.
        if self.spec_num_draft_positions > 0:
            cap = self.actual_draft_lens[:bs] + 1
            accept_lengths.copy_(torch.minimum(accept_lengths, cap))

        # 2. Gather verified seed: per request, take output_tokens at
        # column accept_lengths-1 of the flat (bs, spec_num_tokens) layout.
        flat_per_req = output_tokens.reshape(bs, self.spec_num_tokens)
        offsets = (accept_lengths.to(torch.int64) - 1).clamp_min(0)
        seed_ids = flat_per_req.gather(1, offsets.unsqueeze(1)).squeeze(1)

        # 3. Build (bs, spec_num_tokens) next_round_input_ids. Column 0 =
        # verified seed, columns 1..N-1 = sentinel. The next
        # prepare_decode_drafts overwrites the sentinel positions with
        # real drafts before the next forward.
        next_round = torch.full(
            (bs, self.spec_num_tokens),
            fill_value=self.sentinel_token,
            dtype=torch.int32,
            device=self.device,
        )
        next_round[:, 0] = seed_ids.to(torch.int32)
        return next_round

    @override
    def draft(self, *args, **kwargs):
        # ModelFreeDrafter contract: ModelExecutor never calls this.
        raise RuntimeError(
            "SuffixDrafter.draft() should not be called; "
            "model_executor must dispatch on ModelFreeDrafter."
        )
