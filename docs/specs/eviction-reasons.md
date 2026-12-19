# Spec: why vLLM and SGLang evict a session's prefix, on 1 vs 2 GPUs

Tracking issue (on the author's fork): https://github.com/pranavbidve/prefixwise/issues/3

> Draft for review by the upstream owner (Teja). Everything below is open to change.

## Upstream today

Upstream does not cover this benchmark yet. What exists:

- **#29 and #34** (merged) confirm *that* an eviction happened, from KV events, on one GPU (vLLM and SGLang on a single L4).
- **#44** counts a miss across several caches as `routing_miss`, not as an eviction.

Nothing upstream covers:

- tensor parallel
- a comparison of evictions on one GPU versus several GPUs
- *why* the engine evicted a prefix
- a live data-parallel eviction run

This benchmark extends #29 and #44.

## Problem Statement

When a self-hosted engine (vLLM or SGLang) runs out of KV memory and drops a session's cached prefix, Prefixwise names the **Cause** `evicted` and, with KV events, confirms it ("N of the previous request's KV blocks removed"). It stops there. A user looking at a pile of `evicted` turns cannot tell whether the session grew too large for the cache, whether other traffic crowded it out, whether a spike of concurrent requests forced it out, or, on several GPUs, whether the router spread or duplicated the session's history. Without that, there is no intuition about how to fix evictions, and no evidence about how the picture changes between one GPU and several (tensor parallel vs data parallel).

## Solution

A small, end-to-end benchmark that gives every **Eviction** an **Eviction reason**: a finer label under the Cause `evicted`, in the same way `host_restored` is a detail. It replays real multi-turn sessions from Hugging Face (ShareGPT chat and SWE-agent trajectories) against vLLM and SGLang, with KV events on, on 1 GPU, 2 GPUs tensor parallel and 2 GPUs data parallel. It outputs a table of evictions by reason for each setup, plus one row per eviction with its evidence. Before the replay, it triggers each reason on purpose, to prove the labeller names it correctly.

Terms:

- **Eviction**: the engine removed a session's cached prefix from GPU memory between two of its turns, so the next turn recomputes it. A preemption (a running request paused for lack of memory) is not an Eviction. It is only recorded on the side.
- **Eviction reason**: why the engine removed that prefix. It is a detail under the Cause `evicted`, never a Cause of its own. `routing_miss` stays a separate Cause, because nothing was evicted.

Eviction reasons. Each Eviction gets one **primary** reason, the first one in this order that matches (most specific first). Every other match is recorded as **secondary**. `pressure` is the fallback.

| order | reason | setups | rule |
|---|---|---|---|
| 1 | `self_growth` | all | most of the blocks that pushed the prefix out belonged to the same session |
| 2 | `cache_duplication` | DP=2 | the rank's memory was taken by copies of sessions' *own* history that another rank also holds. Prefixes every session shares, such as a common system prompt, don't count |
| 3 | `load_imbalance` | DP=2 | the other rank had enough free blocks to keep the prefix at the moment of the Eviction |
| 4 | `burst` | all | in the 5 s before the Eviction, the number of requests running at once was more than 2x the run's median |
| 5 | `pressure` | all | none of the above: other sessions needed the room, and this one lost the least-recently-used race in the normal way |

A preemption in the 5 s window is not part of `burst`. It is recorded as secondary evidence on the Eviction (a `preemption_nearby` flag), so a reader can see it without it deciding the label.

There is no `idle_gap` reason. Evictions that would have qualified stay `pressure`, which is the baseline. Instead, every Eviction records its raw idle time and its LRU rank (#1 = the oldest session in that rank's cache) as evidence, whatever its reason, so staleness can be analysed after the replay without re-running. If the analysis shows a clear staleness pattern, `idle_gap` can be added back as a reason in a later round.

The 5 s window and the 2x threshold are tuned after the calibration phase if needed.

## User Stories

1. As a Prefixwise user on vLLM, I want each `evicted` turn to carry an eviction reason, so that I know why my session's prefix was dropped.
2. As a Prefixwise user on SGLang, I want the same eviction reasons as on vLLM, so that I can compare the two engines with the same words.
3. As an engine operator, I want to know when an Eviction happened because a session outgrew the cache (`self_growth`), so that I can raise the cache size or shorten sessions instead of blaming other traffic.
4. As an engine operator, I want to know when an Eviction happened because other sessions crowded this one out (`pressure`), so that I can size the cache for the number of sessions I serve.
5. As an engine operator, I want to know when an Eviction happened during a spike of concurrent requests (`burst`), so that I can smooth admission instead of buying memory.
6. As an engine operator, I want the idle time and LRU rank of every evicted session recorded, so that I can see for myself whether stale sessions are the ones being dropped, without a separate reason for it.
7. As an operator running data-parallel replicas, I want to know when an Eviction happened because one rank was full while the other had room (`load_imbalance`), so that I can fix the routing policy rather than the memory.
8. As an operator running data-parallel replicas, I want to know when an Eviction happened because ranks were filled with duplicate copies of the same sessions' history (`cache_duplication`), so that I can see what non-sticky routing costs me.
9. As an operator, I want prefixes that every session shares (a common system prompt) left out of `cache_duplication`, so that a copy every rank legitimately needs isn't counted as waste.
10. As an operator, I want a miss on a rank that never held the prefix to stay `routing_miss`, so that routing misses and evictions are never mixed.
11. As an analyst, I want exactly one primary reason per Eviction, so that the breakdown for each setup sums to 100%.
12. As an analyst, I want every other matching reason kept as a secondary reason, so that a more specific primary reason doesn't hide the rest.
13. As an analyst, I want `pressure` used only when nothing more specific matches, so that it acts as the baseline.
14. As an analyst, I want preemptions counted on the side, so that I can see whether the load itself is distorting the results.
15. As a benchmark author, I want each reason triggered on purpose 5 times on every setup where it applies, and the labeller checked against it, so that I can trust the labels before reading the replay.
16. As a benchmark author, I want the replay to run only after that calibration passes, so that wrong labels never reach the results.
17. As a benchmark author, I want to replay real ShareGPT conversations, so that the results reflect short-to-medium chat traffic.
18. As a benchmark author, I want to replay real SWE-agent trajectories, so that the results reflect long, fast-growing agent prompts like Prefixwise's real users.
19. As a benchmark author, I want a few hundred sessions per dataset, so that the run stays small and fast.
20. As a benchmark author, I want pauses between turns drawn around a ~20 s median for chat and ~2 s for agents, so that idle times are realistic.
21. As a benchmark author, I want each pause to start after the previous turn finishes (a closed loop), so that speeding up time never makes one session's turns overlap.
22. As a benchmark author, I want pauses sped up (about 10x for chat, gentler for agents, about 1 s instead of 0.2 s), so that runs are short without saturating the GPU artificially.
23. As a benchmark author, I want the first run's preemption rate checked, so that I know the speedup didn't create artificial bursts.
24. As a benchmark author, I want each GPU's KV cache capped at about 32k tokens, so that Evictions happen without huge traffic even on an 80 GB GPU.
25. As a benchmark author, I want 1 GPU (32k), TP=2 (one shared 64k pool) and DP=2 (two separate 32k pools) compared, so that I can separate the effect of a larger shared cache from the effect of separate caches behind a router.
26. As a benchmark author, I want DP=2 run with round-robin routing and with sticky-by-session routing, so that I see both the worst and the best case.
27. As a benchmark author, I want the same router used for both engines, so that engine differences aren't routing differences.
28. As a benchmark author, I want KV events on, and no offload tier (no LMCache, no HiCache), so that every removed block is seen rather than guessed, and nothing is restored behind my back.
29. As a benchmark author, I want one model (Qwen3-4B, as in the earlier eviction runs), so that results line up with #29 and #34.
30. As a reader, I want a run record with a table of evictions by primary reason for each engine x setup x routing, plus preemption and `routing_miss` counts, so that I can see the picture at a glance.
31. As a reader, I want a per-eviction CSV with session, turn, engine, setup, routing, primary reason, secondary reasons and evidence, so that I can audit or re-analyze without re-running.
32. As a reader, I want the evidence for each label (blocks removed, who stored the displacing blocks, the idle gap, concurrency, free blocks on the other rank), so that I can check any single label by hand.
33. As a developer, I want the whole labeller tested without a GPU, so that CI can run it.
34. As a maintainer, I want the labeller to live in the experiment first, so that the product's classifier doesn't change until the results justify it.
35. As a maintainer, I want the option to move eviction reasons into the product later, as details on `evicted`, so that this work can become a product feature without a redesign.
36. As a user of the HPC cluster (TAMU ACES, H100s), I want the model and datasets downloaded before the job starts if compute nodes have no internet, so that a job never fails on a download.
37. As a benchmark author, I want the SWE-agent token-length distribution measured with the Qwen3-4B tokenizer before the replay, then oversized sessions dropped and the rest truncated at about half the cap, so that sessions too long to ever fit don't flood `self_growth` and hide the other reasons, and so that the run record says exactly what was cut.
38. As an analyst, I want the raw idle time and LRU rank (#1 = oldest in the cache) recorded on every Eviction, so that staleness can be analysed after the fact without re-running.
39. As an analyst, I want a warm-up phase at the start of every replay run, until the KV cache reaches steady state (or the first N turns, whichever the calibration shows is longer), whose evictions and hit-rate stats are discarded from the summary tables, so that cold-start overload doesn't distort the run.
40. As an analyst, I want at least 3 seeded runs (fixed seeds 1, 2, 3) for every setup (engine x GPU layout x routing x dataset), reported as a median with its min-max range across seeds rather than one run's numbers, so that I can tell a stable share from noise.
41. As a reader, I want every run record to log the exact vLLM and SGLang versions and all relevant serving flags (block size, KV cache cap, chunked prefill on/off, prefix-caching flags, tensor-parallel and data-parallel flags), plus the seed, so that engine differences can be attributed cleanly and a run can be reproduced.
42. As a benchmark author, I want the calibration phase to trigger a known number of evictions and check that SGLang reports every single block removal in its KV-event stream, stopping if any removal is missing, and the same check run on vLLM, so that missing events are never read as "no eviction".
43. As the maintainer of a public repo, I want published run artifacts and outputs to contain only counts, timestamps, labels and hashes, never raw ShareGPT or SWE-agent prompt text, so that no conversation content is redistributed.

## Implementation Decisions

- **Where it lives.** A new experiment next to the existing eviction and routing experiments, following their layout: a script, a README, and a `runs/` folder for records. Nothing changes in Prefixwise's product code in this round.
- **The labeller** takes the recorded timeline of a run (requests with their sessions, start and end times, per-turn idle gaps, which rank served them, concurrency over time, preemptions) together with each cache's KV-event stream (blocks stored and removed, per rank). For each Eviction it returns a primary reason, its secondary reasons and its evidence. It is a pure function of that recorded data, so a run can be relabelled without re-running.
- **Eviction detection** reuses what Prefixwise already has. The Cause `evicted` comes with confirmation from KV events. Several caches are followed per rank (the fleet support built for `routing_miss` in #44). Block hashes are identical across ranks, which is what makes `cache_duplication` detectable. The idle gap per turn is already stored in the ledger.
- **Shared prefixes.** For `cache_duplication`, a block that every session's prompt begins with (such as a common system prompt) is excluded before counting duplicates.
- **Router.** The minimal router already used in the routing experiment, with two modes: round-robin and sticky by session. It is used for both engines.
- **Load generator.** Loads ShareGPT (`anon8231489123/ShareGPT_Vicuna_unfiltered`) and SWE-agent trajectories (`nebius/SWE-agent-trajectories`), both open. It replays a few hundred sessions per dataset as closed-loop sessions with sampled pauses, sped up as described above.
- **Engines and setup.** vLLM and SGLang, KV events on, no offload tier, Qwen3-4B. The KV cache is capped at about 32k tokens per GPU (vLLM: a fixed GPU block count; SGLang: its maximum total tokens). Setups: 1 GPU, TP=2, DP=2.
- **Phases.** (0) Preflight, measure then cut: before any replay, tokenize every SWE-agent session with the Qwen3-4B tokenizer and record the distribution of per-turn prompt lengths and final prompt lengths (p10, p50, p90, max, and the share over 16k, 32k and 64k). The distribution is written into the run record. Then apply two rules, in this order: (a) **drop** sessions that are unusable, meaning fewer than 3 turns, or a first prompt that already exceeds the cap; (b) **truncate** each remaining session at the last turn whose prompt is at most about half the cap (about 16k tokens at a 32k cap), so other sessions can still share the cache and a single session can never fill it alone. The truncation point is tuned after the measurement, not before. The run record states how many sessions were dropped, how many were truncated, and the mean number of turns kept, so a reader knows what the agent results represent. ShareGPT gets the same check, though few sessions are expected to be affected. (1) Calibrate: trigger each reason on purpose, 5 repetitions, on each setup where it applies, and stop if any label is wrong. (2) Replay: both datasets across engine x setup x routing, at least 3 seeded runs (seeds 1, 2, 3) per cell, with the spread across seeds reported. Every run starts with a warm-up phase, lasting until the KV cache reaches steady state (the cache has filled once and occupancy stops rising) or the first N turns, whichever is later. Its evictions and hit-rate stats are discarded from the summary tables: they are neither counted nor labelled. N is set during calibration.
- **Evidence recorded per Eviction.** Raw idle time of the session, its LRU rank on its rank's cache, and a `preemption_nearby` flag, in addition to the evidence already listed.
- **Run record.** Engine name and exact version for both vLLM and SGLang, all serving flags (block size, KV cache cap, chunked prefill on/off, prefix-caching flags, tensor-parallel and data-parallel flags), model, dataset revisions, router mode, and the seed of each run (1, 2, 3). Summary tables report the median with its min-max range across seeds.
- **Event completeness.** In phase 1 (calibrate), a check triggers a known number of evictions and verifies that every single block removal appears in the engine's KV-event stream. It runs on SGLang and on vLLM. If any removal is missing, the run stops, and the affected cells are not labelled until it is explained.
- **Published data.** Published run artifacts and outputs (the per-eviction CSV, run records, tables) contain only counts, timestamps, labels and hashes. Raw ShareGPT or SWE-agent prompt text is never written to the repo or released. The replay downloads the datasets from Hugging Face at run time.
- **Hardware.** TAMU ACES H100s (PCIe). Whether compute nodes have internet access must be checked before the first job.

## Testing Decisions

- **One seam:** the experiment script's mock mode, which simulates engines that report KV events in each engine's own format. This is how the eviction and routing experiments are already tested (their mock runs are part of the engine tests), so no new seam is added.
- **What a good test checks:** only external behaviour. For a scenario set up in the mock, the test checks the label and evidence the run reports for each Eviction, never internal data structures.
- **One test per eviction reason.** Each sets up that reason on purpose in the mock and asserts that it is the primary reason. Tests also cover: the priority order when two reasons match (the more specific one is primary and the other is secondary); shared prefixes not counted as duplication; a miss on a rank that never held the prefix staying `routing_miss`; a preemption being recorded without becoming an Eviction; a preemption near an Eviction setting only the `preemption_nearby` flag, never `burst`; and idle time and LRU rank being recorded on every Eviction.
- **Prior art:** the mock runs of the eviction experiment (GPU-only is `evicted`, an offload tier recovers) and of the routing experiment (round-robin gives `routing_miss`, sticky gives a hit), both run in CI as part of the engine tests.

## Out of Scope

- Fixing evictions, or any change to `--optimize` or the fixes.
- Changes to Prefixwise's product classifier or ledger. Eviction reasons stay in the experiment for now.
- Offload tiers (LMCache, SGLang HiCache) and `host_restored`.
- Hosted providers' cache expiry (`ttl_expired`).
- More than 2 GPUs, other models, and other routing policies (for example, SGLang's cache-aware router).
- Mid-request preemption as a subject of its own. It is only counted.

## Further Notes

- The benchmark was suggested by the upstream owner, using Hugging Face datasets. The aim is intuition about the causes, not a fix.
- Results that disagree with the labeller are findings, recorded as runs, never "adjusted until green" (CONTRIBUTING).
- A later step, if the results are worth it: promote eviction reasons into the product as details on `evicted`.
