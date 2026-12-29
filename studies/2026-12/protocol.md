# Protocol for the December 2026 studies

We wrote this on 2026-12-22, before the runs below started. A pilot on the same day used 100 other
Wix questions. These studies do not use the pilot's results.

## Study 1: does Claude Code need a search index to find the right documents?

### Documents and questions

| Set | Documents | Words | Questions used | Who asked, and who marked the needed documents |
| --- | ---: | ---: | ---: | --- |
| WixQA | 6,221 | 2.3 million | 200 | Wix customers asked. Wix support experts wrote the answers and chose the articles. |
| TechQA-RAG-Eval | 28,481 | 12.8 million | 200 | People asked on IBM developer forums. The accepted answer linked the document. |

- Wix, first half: the 100 questions from support tickets that the pilot did not use.
- Wix, second half: 100 of the 200 questions from support chats, drawn once with seed 20261222.
- TechQA: 200 of the 610 answerable questions, drawn once with the same seed.

### Systems

1. **Claude Code, files only.** It has its own Grep, Glob and Read tools.
2. **Claude Code plus an index.** It has a shell, Read, and a search command over the documents.
3. **Keyword search.** BM25, one search per question.
4. **Meaning-based search.** bge-base-en-v1.5 embeddings, one search per question.
5. **Both combined.** Reciprocal rank fusion of 3 and 4. System 2 uses this index.
6. **A search that Claude Code built.** Three builds per document set, each scored on the same questions.
7. **Claude from memory.** It answers and cannot open the documents. This shows what it already knew.

Systems 1, 2 and 7 use Claude Haiku 5.5 at medium effort. System 6 uses Claude Sonnet 5.6. Systems 1
and 2 run three times on every question. Each question runs in a new session without user settings.

### Measures

- **Main measure:** the share of the needed documents in the first five that a system returns.
- The score of a question is its mean over the three repeats.
- **Second measure:** the share of answers that a grader marks correct.
- The grader is a GPT model in Codex. It sees the question, the reference answer and one answer.
- The grader does not see which system wrote the answer.
- A second grader from Anthropic marks a random part. The report gives their agreement.
- **Also reported:** time, input tokens and list price per question.

A run that fails, or takes longer than 420 seconds, counts as a miss. The report counts those runs.

### Decision rule

- The main comparison is system 1 against system 2, for each document set.
- The report uses a paired bootstrap over questions and gives a 95% range.
- If the range includes zero, the report says that the data does not separate the two systems.
- It does not say that they are equal.
- In that case, the report states the most that files only could lose, from the end of the range.
- The claim "an index adds little" needs that worst case to be under 10 points.
- The report states the size of gap that each comparison could detect.
- After the runs start, we do not drop a question.

### Changes on 2026-12-22, after an invalid start

- We stopped the first IBM file-search sessions after 28 questions and discarded them.
- Claude Code's search tool stops after 20 seconds. Our antivirus scans every file that a search opens.
- With seven sessions at once, searches over the 28,481 IBM files took longer than that. They failed.
- The search limit is now 120 seconds, and the session limit is 900 seconds.
- At most two IBM sessions run at a time. Each row counts the searches that still timed out.
- We run the first Wix repeat again, because its rows did not count timeouts.
- Both sets keep three repeats per system.
- We added a control. Wix file names say what the article covers, and IBM file names are codes.
- So a lower IBM score could come from the names or from the size of the set.
- In the control, the IBM files carry their titles as names. Files only runs once on it.
- We added this after six valid IBM file-search rows, and before we compared any IBM scores.
- The report does not compare time between systems, because the load on the machine changed.

## Study 2: do questions that an AI writes pick the same winner as real questions?

- Claude Sonnet 5.6 writes one test question for each of 100 random documents, three times per set.
- The prompt is one line. It asks for test questions for a search system over these documents.
- Keyword search and meaning-based search then answer the AI-written and the real questions.
- Real questions: all 400 in WixQA and all 610 in TechQA.
- WixQA also has questions that an AI wrote in 2025. The study scores 400 of those too.
- **Main measure:** the gap between the two searches in recall at 5.
- The AI-written exam works if its gap has the same sign as the real gap, and the ranges overlap.
- **Second measure:** the level. An exam that is much easier than real questions gives a false pass.

## Limits: two English support collections, both public

- They cover two support collections in English. They do not cover code, legal text or scanned files.
- Both sets are public, so Claude can know parts of them. System 7 measures that for answers.
- The marks show the documents that an expert or a forum answer used.
- Another document can also hold the answer. It counts as a miss.
- One vendor's agent runs in Study 1. Other agents can differ.

## December 29 audit of the interrupted run

The earlier change log recorded 28 IBM questions when the stop began. The
invalid archive has 52 IBM file sessions. We excluded all 52 sessions
and the original Wix file run of 200 questions. The 251 sessions in the
checkpoint come from the restarted runs. Keep the earlier pilots separate.

The Wix team used a model to distill the chat questions and experts to check
them. Report ExpertWritten and Simulated separately.

A subscription
limit, failed launch or interrupted process leaves an item pending. A
session that times out after an assistant response counts as a miss, even
during a pending index search. Startup alone leaves it pending. The 900-second
limit replaces the first 420 seconds for the repeated comparison.
Run one session at a time and omit comparisons of elapsed time.

Treat the 251 rows as historical. They lack the source and runtime records
needed for the new comparison. Start a fresh results directory. The runner
checks document text, questions, labels and script contents, including the
embedding revision. It rejects mixed CLI versions and resolved models.

The index endpoint includes the same study digest. An exam folder separates
the documents from the labels. File path checks take place after each call
and do not isolate the process.

The December release defers system 6. Its external builds lack a record
that links them to the current inputs. The summary omits this comparison.
Check the source and run each build in isolation before adding it back.

The public replay needs only Python. The separate collection scripts use a
local subscription launcher. Set `KB_STUDY_LAUNCHER` to its absolute path.
The scripts pass the runtime name, then `--`, then the native CLI arguments.
The launcher must use a subscription login and stop if it cannot check
that login. The repository does not include this local tool.
