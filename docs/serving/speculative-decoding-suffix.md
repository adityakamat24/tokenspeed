# Suffix Decoding (Model-Free Speculative Decoding)

Suffix decoding is a CPU-side, training-free speculative decoding method: it
proposes draft tokens by walking a per-request **suffix tree** of accepted
output tokens and emitting the most-frequent continuation. No draft model,
no extra weights, no extra training step.

It is particularly effective on **agentic workloads**, where tool inputs,
tool outputs, structured arguments, and retrieved context get echoed back
into the response — the regime where suffix-tree matches are long and
frequent.

## Quick start

```bash
tokenspeed serve <model> \
  --speculative-algorithm SUFFIX \
  --speculative-num-draft-tokens 4
```

That's it — there is no draft model to download or configure.

## When to use it

| Workload | Use SUFFIX? |
|---|---|
| Code editing, structured output (JSON, XML, etc.) | **Yes** — high acceptance |
| RAG / agentic responses that echo tool output | **Yes** — high acceptance |
| Multi-turn agent loops with repeated patterns | **Yes** (consider `--speculative-suffix-enable-global`) |
| Long, creative generation with diverse tokens | Marginal — acceptance is low; EAGLE3 if you have a draft model is better |
| Latency-bound greedy chat with one-off prompts | Marginal — falls through to no-spec on cold requests |

Suffix decoding **complements** but does not replace EAGLE3 / MTP. If you
have a trained draft model, use it. SUFFIX is for the no-draft-model case.

## How it works

For every request, the runtime maintains a suffix tree over the most recent
accepted output tokens (up to `--speculative-suffix-max-tree-depth`). At each
decode step:

1. Take the trailing `--speculative-suffix-match-window` tokens as the
   *context suffix*.
2. Find the **longest match** of the context suffix in the tree.
3. From the terminal node, greedy-emit children by per-edge frequency count
   for up to `--speculative-num-draft-tokens - 1` positions. This is the
   draft.
4. The draft is verified by the existing chain verifier alongside the
   verified seed token. Sentinel-padded positions cannot be falsely
   accepted (the runtime clamps acceptance to the actual draft length).

Tree updates are **CPU-side** and happen between forward steps. The captured
CUDA graph stays fully GPU-resident.

## Tuning

### `--speculative-num-draft-tokens` (default `4` for SUFFIX)

The total per-request slot count = 1 verified seed + `N - 1` draft slots.
**Recommended: keep this low (4–6) for SUFFIX.** Unlike EAGLE3, where every
slot is a real draft token, SUFFIX often has shorter actual matches, and any
unused slots are sentinel-padded. The padded positions still consume GPU
verifier compute, so larger values amortize poorly. If you observe a low
mean accept length, *lower* this value rather than raising it.

### `--speculative-suffix-match-window` (default `8`)

Length of the trailing-token query. Longer = more selective matches (fewer
false hits). Capped above by `max_tree_depth - 1`.

### `--speculative-suffix-max-tree-depth` (default `24`)

Maximum depth of inserted suffix paths. Bounds memory per request to
`O(L * max_tree_depth)` nodes worst-case. For very long-context deployments,
lowering to `8` keeps most of the win at a fraction of the memory cost.

### `--speculative-suffix-max-active-requests` (default `1024`)

Cap on simultaneous per-request suffix trees. The runtime drops a request's
tree on completion / abort / error; this cap is a defense against forgotten
state.

### `--speculative-suffix-enable-global` (default off)

When set, completed-request output streams are folded into a global suffix
tree, FIFO-evicted. New requests benefit from cross-request pattern reuse —
the regime where suffix decoding wins biggest on multi-turn agentic loops
that share boilerplate (system prompts, tool schemas, JSON skeletons).

Memory grows with `--speculative-suffix-global-max-completed`. Default is
off because the rebuild on FIFO eviction takes a few milliseconds; turn it
on once you've measured the per-step cost on your workload.

## Constraints

- `--speculative-draft-model-path` is **rejected** — SUFFIX is model-free.
- `--speculative-num-steps` must be `1` (the drafter emits its full draft
  in a single proposal). The runtime sets this automatically and rejects
  other values.
- All other speculative-decoding flags (e.g. `--speculative-eagle-topk`)
  are EAGLE3-specific and ignored under SUFFIX.

## What's coming next

The current implementation is **chain-verified**: drafts are emitted as a
linear sequence and verified by the existing chain verifier. The full
Snowflake-paper configuration adds **tree attention** + **top-k tree
proposals** for higher acceptance. That lands in a follow-up PR; the chain
path above is the foundation it builds on.
