# Prefixwise

Prefixwise explains why an LLM request missed the provider's prompt cache and what the miss cost. These are the words
it uses for who sent a request and where it was seen.

## Where a request is seen

**Edge**:
The program that saw a request on its way to the model and recorded it: Prefixwise's proxy, a wrapped client, the
LiteLLM callback inside a gateway, or an import of a gateway's log. Named with its version (`litellm/1.113.2`), so a
change in caching can be laid beside a change of the edge.
_Avoid_: gateway (a gateway is one kind of edge), middleware, sensor

**Collector**:
The program that compares each request an **Edge** recorded with its conversation's previous turn, names the cause,
prices it and keeps the result. One process can be both.
_Avoid_: server, backend

## Who a request belongs to

**Owner**:
Who a request's cost and waste are put down to: its **Team**, **Organization** and **Project**, as the customer named
them. A request with no owner still counts; it shows as "(no team)".
_Avoid_: tenant, customer, user, account

**Team**:
The group of people who sent the request, as the gateway or the caller names it: the part of an **Owner** most reports
are grouped by.
_Avoid_: group, squad, department

**Organization**:
The larger unit a **Team** belongs to, where a gateway has one (LiteLLM's organizations). Written `org` in data.
_Avoid_: company, tenant

**Project**:
The piece of work a request was for, where the caller or gateway names one. Independent of **Team**: one team can have
many projects, and a project can span teams.
_Avoid_: app, workload, product

## Why a request missed

**Cause**:
The one named verdict on how a request used its conversation's cache, with its evidence and its cost: `none` for a
hit, `first_write` when there is no previous turn to read, otherwise why it missed, such as `evicted` or `routing_miss`.
_Avoid_: reason, root cause, miss type

**Eviction**:
A self-hosted engine removing a session's cached prefix from GPU memory between two of its turns, so the next turn
recomputes it. Its **Cause** is `evicted`. A request paused mid-run for lack of memory (a preemption) is not an eviction.
_Avoid_: session eviction, cache drop, expiry (expiry is a hosted provider's time limit)

**Eviction reason**:
Why the engine chose to remove that prefix: what took the room, or why this session was the one that lost it. A finer
label under the **Cause** `evicted`, never a **Cause** of its own.
_Avoid_: root cause, eviction cause
