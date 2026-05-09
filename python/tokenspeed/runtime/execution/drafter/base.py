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

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.execution.input_buffer import InputBuffers
    from tokenspeed.runtime.execution.model_runner import ModelRunner
    from tokenspeed.runtime.execution.runtime_stats import RuntimeStates
    from tokenspeed.runtime.execution.types import ModelExecutionResult
    from tokenspeed.runtime.layers.attention.backends.base import AttentionBackend
    from tokenspeed.runtime.layers.attention.kv_cache.base import BaseTokenToKVPool
    from tokenspeed.runtime.layers.logits_processor import LogitsProcessorOutput


class BaseDrafter:
    """Common interface for every speculative drafter.

    Two concrete subclasses are expected:
      - :class:`ModelBasedDrafter` — a drafter that owns a draft ``ModelRunner``
        and runs draft forwards on GPU (e.g. EAGLE3, MTP).
      - :class:`ModelFreeDrafter` — a drafter that proposes drafts without a
        draft model (e.g. suffix decoding). Its CPU-side proposal work is
        scheduled via :meth:`prepare_decode_drafts` from the event loop, OUTSIDE
        the captured CUDA graph; only small in-graph GPU ops happen during the
        captured forward (clamp + future-input-map writeback).
    """

    def __init__(
        self,
        spec_num_tokens: int,
        vocab_size: int | None = None,
    ):
        self.spec_num_tokens = spec_num_tokens
        self.vocab_size = vocab_size

    @abstractmethod
    def get_candidates(
        self,
        base_ctx: ForwardContext,
    ) -> torch.Tensor | None:
        raise NotImplementedError

    @abstractmethod
    def run(
        self,
        base_ctx: ForwardContext,
        logits_output: LogitsProcessorOutput,
        output_tokens: torch.Tensor,
        accept_lengths: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError

    @abstractmethod
    def draft(self, *args, **kwargs) -> torch.Tensor | None:
        raise NotImplementedError


class ModelBasedDrafter(BaseDrafter):
    """Drafter backed by a draft ``ModelRunner`` (Eagle3, MTP, future)."""

    def __init__(
        self,
        spec_num_tokens: int,
        spec_num_steps: int | None = None,
        draft_model_runner: ModelRunner | None = None,
        runtime_states: RuntimeStates | None = None,
        input_buffers: InputBuffers | None = None,
        page_size: int | None = None,
        req_to_page: torch.Tensor | None = None,
        attn_backend: AttentionBackend | None = None,
        token_to_kv_pool: BaseTokenToKVPool | None = None,
        vocab_size: int | None = None,
    ):
        super().__init__(spec_num_tokens=spec_num_tokens, vocab_size=vocab_size)
        self.spec_num_steps = spec_num_steps
        self.draft_model_runner = draft_model_runner
        self.runtime_states = runtime_states
        self.input_buffers = input_buffers
        self.page_size = page_size
        self.req_to_page = req_to_page
        self.attn_backend = attn_backend
        self.token_to_kv_pool = token_to_kv_pool


class ModelFreeDrafter(BaseDrafter):
    """Drafter without a draft model.

    The captured CUDA graph cannot host CPU-side proposal work, so concrete
    subclasses do their CPU draft generation in :meth:`prepare_decode_drafts`,
    invoked between forward steps from the event loop. The GPU side stays
    captured: :meth:`get_candidates` and :meth:`run` are pure GPU ops over
    pre-staged buffers.

    Per-request lifecycle hooks (:meth:`handle_request_changes`) let the
    drafter drop per-request state when a request finishes, aborts, or errors.
    """

    def prepare_decode_drafts(
        self,
        forward_op: Any,
        results: ModelExecutionResult,
    ) -> None:
        """Pre-stage drafts for the NEXT forward step.

        Called from the event loop after a forward's results have been synced
        to CPU and committed. Default is a no-op so subclasses can override
        only what they need.
        """

    def handle_request_changes(self, request_changes: list[Any]) -> None:
        """React to per-request state changes (FinishEvent, AbortEvent, ...).

        Called from the event loop after :meth:`prepare_decode_drafts`. Default
        is a no-op.
        """

    def draft(self, *args, **kwargs) -> torch.Tensor | None:
        """Model-free drafters do not run a multi-step draft model forward.

        ``ModelExecutor`` skips this code path for ``ModelFreeDrafter`` instances.
        """
        raise RuntimeError(
            "ModelFreeDrafter.draft() should not be called; "
            "model_executor must dispatch on isinstance(drafter, ModelFreeDrafter)."
        )
