# Dated evidence replay

Releases after 0.11.0 include this fixture. If you use 0.11.0, follow the
[source checkout setup](../CONTRIBUTING.md#development-setup) first.

Run the replay and save the receipt to `dated-replay.json`.

```bash
python -m kb_arena.benchmark.dated_replay > dated-replay.json
```

The command exits nonzero if a fixture result disagrees with its expected
evidence or if retrieval fails. Its JSON receipt distinguishes
`answered`, `abstained`, and `failed`. Each case records the target date,
the evidence cutoff, a SHA-256 of the eligible inputs, and the exact
source and turn used for the answer. Candidate IDs, ranks and BM25 scores
are separate from the answer decision.

## What the case checks

For an October 5 question, a correction may have been effective on
October 1, published on October 12, and ingested on October 15. A replay
with an October 13 cutoff cannot use it; an October 16 replay can. Unknown
publication or ingestion dates never enter the index. The upper date of
an effective interval is exclusive. Among applicable records for the same
fixture subject, the latest publication wins; a tie is ambiguous.

The lexical index is built anew from records visible at the cutoff.
Filtering only after ranking is not equivalent: future passages can change
inverse document frequency and reorder even the older hits. The acceptance
test appends four future records and requires identical earlier inputs,
ranks and scores; changing the cutoff to expose them changes the ordering.

## Scope

The 24 authored cases share a versioned fixture with Memory Arena. They
check observation and applicability, not corpus coverage, model quality,
or production latency. All eligible candidates are scored in this small
fixture; the answer policy uses authored subject and validity metadata,
not an LLM or a top-k quality claim. Neither project needs a model key or
network request to run its replay.
