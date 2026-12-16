# E-evict-reason: why vLLM and SGLang evict a session's prefix (spec)

Agreed 2026-12-15 in a /grill-with-docs session. Nothing here is built yet.

**Question.** When a self-hosted engine evicts a session's cached prefix, why did it pick that one, and how do the
reasons shift from 1 GPU to 2 (tensor parallel vs data parallel)? The goal is to find and label the reason, not
to fix it. This extends upstream #29/#34 (eviction confirmed from KV events, one L4) and #44/#45
(`routing_miss` across several caches), which stop at "block removed".

## Terms (see GLOSSARY.md)

- **Eviction**: the engine removed a session's cached prefix between two of its turns. Preemption (a running request
  paused for lack of memory) is not an eviction. It is only recorded on the side.
- **Eviction reason**: a detail under the cause `evicted`, like `host_restored`. It is not a cause of its own.
  `routing_miss` stays a separate cause, because nothing was evicted.

## Eviction reasons

One **primary** reason per eviction, taken in this order (most specific first). Every other rule that matches is
recorded as a **secondary** reason. `pressure` is the fallback.

| order | reason | setups | rule |
|---|---|---|---|
| 1 | `self_growth` | all | the blocks that pushed the prefix out were mostly the same session's |
| 2 | `cache_duplication` | DP=2 | the rank's memory went to copies of sessions' *own* history that another rank also holds (shared prefixes such as a common system prompt don't count) |
| 3 | `load_imbalance` | DP=2 | the other rank had enough free blocks to keep the prefix when it was evicted |
| 4 | `burst` | all | in the 5 s before the eviction, requests running at once > 2x the run's median, or any preemption in that window |
| 5 | `idle_gap` | all | this session's pause was > 3x its dataset's median pause |
| 6 | `pressure` | all | none of the above: other sessions needed the room, and this one lost the least-recently-used race in the normal way |

The window and thresholds get tuned after the calibration phase if needed.

## Setup

- **Engines**: vLLM and SGLang, KV events on, no offload tier (no LMCache, no HiCache). Model: Qwen3-4B.
- **Hardware**: TAMU ACES H100s. The KV cache is capped at ~32k tokens per GPU (as in `e_evict`):
  - 1 GPU: 32k
  - TP=2: one shared 64k pool
  - DP=2: 2 x 32k separate pools behind a router
- **DP=2 routing**: round-robin (worst case) and sticky by session (best case). Both engines use the same router (reuse
  `experiments/e_route`'s).
- **To check on ACES**: whether compute nodes have internet. If not, download the model and datasets on a login node
  first.

## Workload

- ShareGPT (`anon8231489123/ShareGPT_Vicuna_unfiltered`): chat, short to medium prompts.
- SWE-agent trajectories (`nebius/SWE-agent-trajectories`): agent sessions with long, growing prompts.
- A few hundred sessions each. Both datasets are open on Hugging Face.
- **Pauses between turns**: sampled, with a ~20 s median for chat and ~2 s for agents. The loop is closed: each pause
  starts after the previous turn finishes. Pauses are sped up to keep runs short, about 10x for chat and less for
  agents (about 1 s instead of 0.2 s), so turns don't overlap artificially. Check the preemption rate in the first run
  to confirm the GPU isn't saturated by the speedup.

## Phases

1. **Calibrate.** Trigger each reason on purpose, 5 times each, on each setup where it applies, and check that the
   labeller names it. Don't go on until this passes.
2. **Replay** both datasets across engine x GPU setup (1, TP=2, DP=2) x routing (DP only).

## Output

- `runs/<date>-aces-h100.md`: evictions by primary reason for each engine x setup x routing (each row sums to 100%),
  plus preemption counts and `routing_miss` counts, in the style of the other `experiments/*/runs/*.md`.
- `runs/<date>-aces-h100.csv`: one row per eviction with session, turn, engine, setup, routing, primary reason,
  secondary reasons, and evidence (blocks removed, who stored the displacing blocks, idle gap, concurrency, free
  blocks on the other rank).

Code lives in Pranav's fork (pranavbidve/prefixwise). A PR upstream comes later, only if the results are worth it.
