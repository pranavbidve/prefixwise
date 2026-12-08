# Dogfood 4: why the cache expired, on a real Claude Code session

Run on 2026-12-08: first with 0.14.0 from PyPI, then with the `waited_on` change (schema 14) on the same logs.

**The data.** The Claude Code logs of a cloud session Prefixwise was developed in (Claude Code on the web,
2026-12-05 to 2026-12-08): one main conversation and 51 general-purpose subagents, 3,452 distinct API
calls, 881 million prompt tokens, on Claude Opus 5.5. The logs are private: this record holds counts,
dollars, gaps and tool names only. The work was on a subscription; the dollars are API prices, what the
usage is worth, not what was paid.

## What 0.14.0 said

98% served from cache, $343.59 at API prices, half of it re-reading context the cache held. No avoidable
waste. 58 requests missed because the cache had expired: $67.99 sent again above a cache read, 20% of the
bill. It said nothing about why the conversations had waited that long, and "No avoidable waste found"
came first.

## What it says now

    No avoidable waste found: every miss had a legitimate cause. But the cache expired between turns often
    enough to cost 20% of the bill: not waste, but the first thing to look at (below: what the
    conversations were waiting on).

| What the conversation waited on | Requests | Sent again, above a read | Median wait |
|---|---|---|---|
| a Bash tool call | 31 | $28.59 | 7.5 min |
| a person's message | 7 | $18.17 | 2.6 h |
| a background job's notice that it finished | 15 | $15.01 | 7.5 min |
| a message from the parent agent | 5 | $6.23 | 27.3 min |

46 of the 58 were subagents waiting on the project's own test suite, which takes about 7.5 minutes (4,430
tests, timed the same day), run in the foreground through Bash or in the background: every run outlived
the 5-minute cache, so the turn after it re-sent the whole conversation. The 7 person waits are hours
away from the keyboard; nothing to fix.

## Checked by hand

Before the change, each of the 58 was matched to the transcript step before it by a separate script: 39
waits on the test suite (Bash, a monitor or a background command), 8 on the person, 6 on long benchmark
runs, 5 on a subagent's parent. The label differs where two inputs arrived in one gap (the import takes
what came last, the hand count the tool call), and the hand count put the GitHub-connector notice in the
person's group. The totals agree: 58 requests, $67.99.
