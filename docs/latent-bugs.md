# Latent bugs found during the 0.10.0 review

The 0.10.0 review found five pre-existing defects that the release itself did not introduce. They
stayed out of that release so the in-flight change kept its scope. All five are fixed now, and this
file records what they were.

Source: cross-model adversarial review of the 0.10.0 branch diff, 2026-08-06.

## Fixed after 0.10.0

### Arena matches accepted mock answers and moved persistent ELO ratings

`kb_arena/arena/engine.py` recorded whatever `query()` returned. With Neo4j down,
`KnowledgeGraphStrategy.query()` returns a mock-data message with `mock=True`, and `create_match()`
stored it without checking the flag. A later vote wrote that outcome into `arena_state.json`, so an
outage permanently changed the leaderboard.

`create_match()` now raises `ArenaError` when either result carries `mock=True`, and
`POST /api/arena/match` answers 503 `strategy_unavailable` rather than 500.

### The Arena page sent no corpus, so the backend used its aws-compute default

`web/app/arena/page.tsx` posted only the question, and `ArenaMatchRequest` defaults `corpus` to
`aws-compute`. A deployment carrying only `nist-800-171-r3` answered from a corpus the operator
never chose. The page now carries a corpus selector fed by `GET /api/corpora` and sends the choice.

### A slow first graph fetch could overwrite a completed live build

`web/app/graph/page.tsx` invalidated the first `GET /api/graph/data` response only on a corpus
change. A live build did not stop that request, and both paths wrote the same nodes, edges, and
connected state. The effect now captures `buildEpochRef` when it starts. It drops its response when
a build advanced the epoch.

### ArenaEngine startup failures looked like ordinary unavailability

`kb_arena/chatbot/api.py` turned any `ArenaEngine(...)` construction failure into `arena = None`,
which is also what a deployment without an arena looks like. The original exception was lost.
`_build_arena()` now logs the exception before it returns None, so the two cases stay apart in the
log.

### Q&A generation accepted the all-corpora sentinel and wrote a phantom corpus

`POST /api/tools/generate` accepted `corpus: "all"`, read sections from every corpus, then wrote one
joint file to `datasets/all/qa-pairs/qa_pairs.jsonl`. No per-corpus read uses that directory, so the
pairs lost the link to the corpora their sections came from. `GenerateRequest` now rejects the
sentinel. The read-only audit and fix endpoints still accept it.

## Open, found by the 2026-09-03 review of the SSRF DNS-rebinding pin

A cross-model review of the DNS-rebinding fix in `kb_arena/ingest/parsers/web.py` found three
pre-existing defects that the fix did not introduce. They stayed out of that PR to keep its scope.
Each one has a ledger row in the enhancement train, N-12 to N-14. All three are fixed now: the URL
ingest defect in PR 32, the crawl cap and the resolver failure in the section below.

### `kb-arena ingest https://example.com` never sends a request, because `Path()` turns `https://` into `https:/`

`kb_arena/ingest/pipeline.py` wraps every source in `Path()` before it calls the parser.
`Path("https://example.com")` normalises to `https:/example.com`. `WebParser.parse` then sees a
string that does not start with `http://` or `https://`, tries to read it as a file that holds a
URL, fails, and returns an empty list. The CLI reports that no documents came out of the source.
A URL only works today when it sits inside a file.

## Fixed by the 2026-09-04 web-parser slice

The slice on branch `slice-b2-web-parser` closes the two items below. The crawl cap now counts
every fetch the crawler starts. A resolver failure, `EAI_AGAIN` or `EAI_FAIL`, raises
`DNSFailureError` and reaches the operator as a failed ingest. An unreachable entry page does
the same. A name that does not exist stays a refusal.

### The crawler's page cap counts extracted pages, so failed fetches let it send more requests than `max_pages`

`WebParser._crawl` loops while `len(pages) < max_pages`. A fetch that fails, or a page with no
text, adds nothing to `pages` but still adds its links to the queue. With `max_pages=1` and
`max_depth=3`, a site whose pages each link to two empty pages draws 15 requests and returns
nothing. The cap must count every fetch it starts.

### A temporary DNS failure reads as an SSRF refusal and an empty corpus

`_validate_url` turns every `socket.gaierror` into `SSRFBlocked`, including `EAI_AGAIN`, the
resolver's "try again later" code. `_scrape` catches that, logs a refusal, and returns an empty
list. An outage and a source with no documents look the same to the operator. A retryable
resolver error must surface as its own failure.

## Open, found while adding the D-01 to D-06 dataset adapters

### `kb-arena datasets` prints "may ship: yes" for an adapter its own code refuses to vendor

`cli.py`'s `datasets_command` sets the "may ship" column from `template.redistributable`, which
reads only the licence. `multihop-rag`, `frames`, `bright`, `beir-scifact`, `miracl`, and
`longbench-v2` carry open licences, so that column prints "yes", while each adapter still sets
`download_only = True` and its own `check_destination` refuses an in-repo destination. The column
should read `download_only` instead of `redistributable`, or check both.

## Open, found while adding the MCP registry entry

### `kb-arena quantum-diagnostics` drops the extra name from its install line

`cli.py` prints `"[red]The [quantum] extra is required.[/red] Install with: pip install
'kb-arena[quantum]'"` through Rich. Rich reads `[quantum]` as markup and removes it, so the operator
reads "The  extra is required. Install with: pip install 'kb-arena'", which names no extra and
installs the wrong thing. The brackets need the Rich escape, the way the new `kb-arena mcp` command
escapes them.

## Fixed in 0.12.0, found while testing the keyless agent path on 2026-11-01

### A question with only section-level `source_refs` scores zero, even when the retriever finds its section

`compute_all` in `kb_arena/benchmark/ir_metrics.py` falls back to document matching when a question
has no `expected_chunks`. The fallback compares each chunk's `doc_id` with `expected_doc_ids`. A
corpus question stores `source_refs` in the `doc::section` form, so `methodology` never matches
`methodology::retrieval-only`. `_match_expected` strips suffixes from the retrieved id only, and a
document id has no suffix to strip.

The 0.11.0 wheel shows it on a three-file corpus with three hand-written questions and BM25. For
question `mydocs-t1-002`, BM25 returned `methodology::retrieval-only` at rank 4, and the question's
only reference is `methodology::retrieval-only`. Recall@5, Hit@5 and MRR all read 0.0.
`retriever-lab` printed `bm25: n=3, mean Recall@5=0.000` and gave no sign that no chunk labels
existed. An agent that reads that line concludes that BM25 failed.

0.12.0 matches a section reference to the retrieved section and to any chunk inside it, and never to
a sibling section. Each record in `retriever_lab.json` has a `match_level` field, and the console
says "scored without chunk labels". A question with no ground truth stays out of the means, and a
run with nothing to score prints "cannot score" and exits 3.
`tests/test_keyless_scoring_acceptance.py` drives this through the CLI on a three-file corpus.

### Retriever Lab turns off the model calls that HyDE, Multi-Query and Agentic need to retrieve

`_PatchLLMClient` in `kb_arena/benchmark/retriever_lab.py` sets `_retrieval_only_mode` for every
model call inside `query()`. That mode exists to skip the final answer. HyDE, Multi-Query and
Agentic also call the model to choose what to retrieve. `_retrieve_only` refuses only `pageindex`.
HyDE raises when its rewrite is empty, and the Agentic judge (`kb_arena/strategies/agentic.py:188`)
gets empty text. So a Retriever Lab number for Agentic does not measure an agentic loop.

0.12.0 skips only a call marked as the final answer. An unmarked `generate()`, `classify()` or
`extract()` call skips too. The HyDE rewrite, the Multi-Query split, the Agentic judge, the Hybrid
router call and the QISS split (when `KB_ARENA_QISS_DECOMPOSE` is on) run. The trace records their
tokens and cost. So Retriever Lab numbers for those strategies before 0.12.0 measured them without
that step. `tests/test_retrieval_time_calls_acceptance.py` holds the contract.

## Open, found by the review of the section-reference scoring

### `benchmark` counts an unscored question as 0.0

Without chunk labels or source references, retrieval quality is unknown. Retriever Lab and
`optimize` exclude those questions from retrieval means. `kb_arena/benchmark/runner.py` still adds
their zeros when it reports retrieval quality from `benchmark`.

### A QISS benchmark row omits the cost of the split

`_maybe_decompose` in `kb_arena/strategies/quantum/qiss.py` drops the usage of its model call. With
`KB_ARENA_QISS_DECOMPOSE` on, `kb-arena benchmark` reports a lower cost than the run spent, and its
cost cap does not count that call. Retriever Lab counts it.

## Found during preparation for the December support study

### Built-in BM25 splits on whitespace

`kb_arena/strategies/bm25.py` lowercases text and splits on whitespace for both indexing and
querying. Punctuation can make two uses of the same term produce different tokens. A tokenizer
change means rebuilding BM25 indexes and rerunning the affected baselines.

### Git status timeouts could make a dirty checkout look clean

The manifest reader treated a two-second Git status timeout as confirmation that the tracked
files matched the commit. The status command could also leave an optional index lock behind.
The manifest now leaves the Git revision unrecorded when it cannot inspect the working tree.
