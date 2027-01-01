# Does a support agent need an index?

On 100 Wix support tickets, Claude Code found 81.8% of the reference articles
with file search and 82.2% with an index. The pilot leaves room for a useful
gain or loss. It measured which articles the agent returned. It cannot tell
us whether customers got good answers.

## Replay both pilots without a model

From a checkout of KB Arena, run these commands with Python 3.11 or later.

```sh
python3 studies/2026-12/replay.py
python3 studies/2026-12/replay.py --question wixqa-expert-036
```

The second command shows how a higher average can hide a regression. For a
question about currency, the answer key points to Wix Events. BM25 found that
article fourth. The embedding search returned articles about billing, invoices,
regional settings, multilingual sites and music. Combining the lists brought
the Events article back at rank three.

To find regressions across all three collections, choose two of `bm25`,
`dense` and `hybrid` in before-and-after order.

```sh
python3 studies/2026-12/replay.py --changes dense hybrid
python3 studies/2026-12/replay.py --question wixqa-expert-155
```

On TechQA, average recall@5 rises from 66.7% to 66.9%, yet 39 questions
improve and 38 get worse. The listed IDs include partial losses such as
Wix ticket 155, where hybrid finds one of the two references dense found.
These changes measure retrieval only. They cannot establish answer quality.

Each question gets credit for the fraction of distinct reference documents in
its first five results. A question with two references and one hit scores 0.5.
Other documents might answer the question without earning credit.

The script weights questions equally. It resamples paired differences 10,000
times with seed 20261222 and reports a central 95% interval. It computes
differences before rounding the displayed percentages.

## One timeout changed the estimated gap

The December 22 pilot used one session per method for each of 100 WixQA
ExpertWritten questions. The files arm had Grep, Glob and Read. The index
arm could query a combined search command and read documents. Both used Claude
Code with the Haiku 5.5 model identifier and medium effort. The methods differ
in available tools as well as index access.

| Wix pilot | Questions | Files | Index | Files minus index, points | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Count timeout as a miss | 100 | 81.8% | 82.2% | −0.3 | −7.2 to +6.7 |
| Omit that pair | 99 | 81.6% | 83.0% | −1.3 | −8.1 to +5.2 |

The index session timed out after 420 seconds on one question. Both intervals
include zero. A single run per question cannot measure variation across runs.
The training data may include these public documents. The pilot came before
the [follow-up protocol](protocol.md). Its decision rule cannot prove
equivalence here.

## Synthetic questions hid most of the gap between searches

A second Wix pilot compared two searches over the same articles. It used all
200 ExpertWritten questions and a fixed random sample of 400 WixQA Synthetic
questions. Each synthetic question has one reference article. Support tickets
can need several.

| Question source | BM25 | BGE | BGE minus BM25, points | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| ExpertWritten | 52.1% | 70.7% | +18.6 | +11.8 to +25.3 |
| Synthetic | 96.8% | 97.2% | +0.5 | −1.8 to +2.8 |

The point estimates favored BGE on both sets, but the ranges do not overlap.
The synthetic result alone understates how far apart these searches were on
tickets. The source articles, question construction and number of references
also differ. The pilot cannot isolate the effect of the writer. It does not
test the newer questions in the follow-up.

## A separate run covers 1,010 single-search rankings

| Set | Questions | BM25 | BGE | Reciprocal rank fusion |
| --- | ---: | ---: | ---: | ---: |
| WixQA ExpertWritten | 200 | 52.1% | 70.7% | 68.2% |
| WixQA Simulated | 200 | 42.4% | 59.5% | 61.6% |
| TechQA answerable | 610 | 59.2% | 66.7% | 66.9% |

These searches ran without an agent. The Wix tickets overlap the pilots.
The [WixQA dataset card](https://huggingface.co/datasets/Wix/WixQA)
describes how the authors used GPT-4o to distill chats for Simulated.
[NVIDIA's TechQA packaging](https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval)
supplies the answerable subset. This is separate from IBM's blind test.

The [search script](scripts/search_index.py) weights the title twice for
BM25, removes common words and tokenizes punctuation. The package's built-in
BM25 uses a different tokenizer. BGE takes the highest similarity across
220-word passages with 40 words of overlap. Fusion sums reciprocal ranks
with offset 60 over the top 50 of each method. A new index may give different
results because the original run did not pin the exact embedding weights.

## What the snapshot lets you check

[rankings.json.xz](rankings.json.xz) includes document IDs and references for the
1,010 questions and both agent lists for the pilot. The question-source
pilot kept only per-question recall values in query order. Its replay checks
arithmetic and pairs entries by position. It cannot reconstruct missing rankings.

[prepare.py](prepare.py) shows how to extract these fields from the original
private files. It checks single-search scores against the downloaded labels.
The offline replay uses only the published snapshot and checks its SHA-256 first.

The source adapters pin [WixQA](../../kb_arena/adapters/wixqa.py) and
[TechQA](../../kb_arena/adapters/techqa.py) by revision and file digest.
See [dataset instructions and attribution](../../docs/datasets.md). The
replay excludes support text, generated answers and tool transcripts.

## The repeated comparison is still open

The December 22 checkpoint has 134 Wix file sessions, 102 Wix index sessions,
6 TechQA file sessions and 9 TechQA index sessions. These 251 rows cover
only part of the first repeat. The planned comparison needs 2,400 sessions
before the title control and answer grading. The two pilots above use
separate archives. They exclude results from the interrupted follow-up.

The earlier rows lack the source and runtime records needed to resume.
Start the repeated study in a fresh results directory.

The [protocol](protocol.md) records the sampling and timeout changes.
The follow-up needs complete repeats, a filename control, independently
graded answers and a second grader check. These pilots cannot justify
dropping an index on another collection.
