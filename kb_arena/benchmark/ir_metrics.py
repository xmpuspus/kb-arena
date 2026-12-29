"""Classical IR metrics — pure functions, no I/O.

All five metrics operate on a list of retrieved IDs and a set of expected IDs.
compute_all() falls back to section or document matching when chunk-level
expected IDs are absent — preserves usefulness when a corpus has no chunk
labels but does have ground-truth source_refs.

Identifier hierarchy: chunk IDs are "::"-delimited paths (e.g. doc::section::0).
When an expected_id is a strict prefix of a retrieved chunk_id (e.g. expected
doc::section matches retrieved doc::section::0), it counts as a match. This
lets section-level ground truth match against sub-chunk retrievals.
"""

from __future__ import annotations

import math

from kb_arena.models.benchmark import Question, RetrievalMetrics
from kb_arena.models.retrieval import RetrievedChunk

_STRATEGY_NAMESPACE_PREFIXES = ("L0:", "L1:", "L2:", "qna:", "graph:", "pageindex:")


def canonical_chunk_id(chunk_id: str) -> str:
    """A chunk id with its strategy namespace prefix removed.

    A stored label carries no prefix, so a labeler writes this form and a
    matcher compares against it. `L1:doc::sec` and `doc::sec` name one chunk.
    """
    for p in _STRATEGY_NAMESPACE_PREFIXES:
        if chunk_id.startswith(p):
            return chunk_id[len(p) :]
    return chunk_id


def _candidate_ids(chunk_id: str) -> list[str]:
    """Yield matchable forms of a chunk_id.

    1. The chunk_id itself.
    2. The chunk_id with a known strategy-namespace prefix stripped — RAPTOR's
       'L0:doc::sec' is the same chunk as naive_vector's 'doc::sec', and
       expected labels are written without a strategy prefix.
    3. For a QnA Pairs id, `qna:qna::doc::sec::7`, the section `doc::sec`.
    """
    candidates = [chunk_id]
    for p in _STRATEGY_NAMESPACE_PREFIXES:
        if chunk_id.startswith(p):
            candidates.append(chunk_id[len(p) :])
            break
    # The last part counts pairs. Strip it before testing section ancestry.
    if chunk_id.startswith("qna:qna::"):
        candidates.append(_qna_section(chunk_id))
    return candidates


def _match_expected(chunk_id: str, expected: set[str]) -> str | None:
    """Return the expected_id matched by chunk_id (exact or hierarchical prefix), else None.

    Tries exact forms before checking each '::'-delimited prefix.
    """
    if not chunk_id or not expected:
        return None
    candidates = _candidate_ids(chunk_id)
    for cand in candidates:
        if cand and cand in expected:
            return cand
    parents = []
    for cand in candidates:
        parts = cand.split("::")
        for n in range(len(parts) - 1, 0, -1):
            prefix = "::".join(parts[:n])
            if prefix and prefix in expected:
                parents.append(prefix)
                break
    return max(parents, key=lambda p: p.count("::"), default=None)


def source_ref_targets(refs: set[str] | list[str]) -> set[str]:
    """The references scoring reads from a question's `source_refs`."""
    # "doc::" names no section, so it asks for the document.
    target = {ref.strip().removesuffix("::").strip() for ref in refs} - {""}
    # A document ref beside a section ref of the same document asks for that
    # section. Keeping both left recall at 0.5 when the section was found.
    return {ref for ref in target if not any(t.startswith(ref + "::") for t in target)}


def _qna_section(chunk_id: str) -> str:
    return chunk_id.removeprefix("qna:qna::").rsplit("::", 1)[0]


def _source_section(doc_id: str, metadata: dict) -> str | None:
    # An HTTP retriever can use any chunk_id, and names the section beside it.
    section = metadata.get("source_section_id")
    if doc_id and isinstance(section, str) and section:
        return f"{doc_id}::{section}"
    return None


def _source_id(chunk_id: str, doc_id: str, metadata: dict) -> str:
    section = _source_section(doc_id, metadata)
    if section is not None:
        return section
    return _qna_section(chunk_id) if chunk_id.startswith("qna:qna::") else chunk_id


def _match_source_ref(
    chunk_id: str, doc_id: str, expected: set[str], metadata: dict | None = None
) -> str | None:
    """Match section ancestry or an explicit document id, preserving boundaries."""
    sections = {ref for ref in expected if "::" in ref}
    section = _match_expected(_source_id(chunk_id, doc_id, metadata or {}), sections)
    if section is not None:
        return section
    documents = {ref for ref in expected if ref and "::" not in ref}
    for candidate in _candidate_ids(doc_id):
        if candidate in documents:
            return candidate
    return None


def _labelled_id(chunk_id: str, doc_id: str, metadata: dict, labels: set[str]) -> str:
    """Use the vendor's id for a chunk judgment and its provenance for ancestry."""
    canonical = canonical_chunk_id(chunk_id)
    if chunk_id in labels or canonical in labels:
        return chunk_id
    section = _source_section(doc_id, metadata)
    if section is not None and not canonical.startswith(section + "::"):
        return section
    return chunk_id


def question_match_level(question: Question) -> str:
    """The ground-truth granularity used to score this question."""
    if question.expected_chunks or getattr(question, "judged_negatives", None):
        return "chunk"
    refs = source_ref_targets(question.ground_truth.source_refs)
    if not refs:
        return "unscored"
    return "section" if all("::" in ref for ref in refs) else "document"


MATCH_CLASSES = ("strict", "parent", "doc", "unmapped")


def match_class(
    chunk_id: str,
    expected: set[str],
    *,
    doc_level: bool = False,
    doc_id: str = "",
    metadata: dict | None = None,
    judged_nonrelevant: set[str] | None = None,
) -> str:
    """How a retrieved chunk matched the ground truth, if it did.

    strict: a chunk or section id directly matches an expected id.
    parent: an ancestor of the id matches. doc: the run fell back to document-level
    labels and the chunk's document is expected. unmapped: no match. A lab
    summary that reports these apart says how much of a recall number rests
    on a loose match.
    """
    if not expected:
        return "unmapped"
    metadata = metadata or {}
    if doc_level:
        matched = _match_source_ref(chunk_id, doc_id, expected, metadata)
        if matched is None:
            return "unmapped"
        if "::" not in matched:
            return "doc"
        source_id = _source_id(chunk_id, doc_id, metadata)
        return "strict" if matched in _candidate_ids(source_id) else "parent"
    negatives = judged_nonrelevant or set()
    labels = expected | negatives
    label_id = _labelled_id(chunk_id, doc_id, metadata, labels)
    if _match_expected(label_id, labels) in negatives - expected:
        return "unmapped"
    if any(cand and cand in expected for cand in _candidate_ids(label_id)):
        return "strict"
    if _match_expected(label_id, expected) is not None:
        return "parent"
    return "unmapped"


def recall_at_k(retrieved_ids: list[str], expected_ids: set[str], k: int) -> float:
    """Fraction of expected items that appear in the top-k retrieval.

    Hierarchical matching: a retrieved id matches an expected id if they're equal
    or the expected id is a "::"-prefix of the retrieved id. Duplicates count once.
    """
    if not expected_ids:
        return 0.0
    matched: set[str] = set()
    for rid in retrieved_ids[:k]:
        m = _match_expected(rid, expected_ids)
        if m:
            matched.add(m)
    return len(matched) / len(expected_ids)


def precision_at_k(retrieved_ids: list[str], expected_ids: set[str], k: int) -> float:
    """Fraction of top-k items that are expected (with hierarchical matching).

    Counts duplicates as separate positions.
    """
    if k <= 0:
        return 0.0
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for rid in top_k if _match_expected(rid, expected_ids) is not None)
    return hits / min(k, len(top_k))


def hit_at_k(retrieved_ids: list[str], expected_ids: set[str], k: int) -> int:
    """1 if any expected item is in top-k (with hierarchical matching), else 0."""
    top_k = retrieved_ids[:k]
    return 1 if any(_match_expected(rid, expected_ids) is not None for rid in top_k) else 0


def mrr(retrieved_ids: list[str], expected_ids: set[str]) -> float:
    """Reciprocal rank of the first expected item (1.0 if rank 1, 0.5 if rank 2, ...)."""
    for i, rid in enumerate(retrieved_ids, start=1):
        if _match_expected(rid, expected_ids) is not None:
            return 1.0 / i
    return 0.0


def ndcg_at_k(
    retrieved_ids: list[str],
    expected_relevance: dict[str, float],
    k: int,
    exponential_gain: bool = False,
) -> float:
    """Normalized Discounted Cumulative Gain over top-k.

    Uses graded relevance from expected_relevance with hierarchical matching:
    a retrieved id earns the relevance of the first expected id it matches
    (exact or "::"-prefix). Each expected id contributes only on first match
    so DCG cannot exceed IDCG.

    `exponential_gain=True` switches to Burges et al. 2^rel - 1 gain, which
    amplifies the cost of mis-ranking a highly-graded item versus a low-graded
    one (SIGIR-standard formulation for graded relevance).
    Returns 0.0 if no relevant items exist.
    """
    if not expected_relevance or k <= 0:
        return 0.0

    def _gain(rel: float) -> float:
        return (2.0**rel - 1.0) if exponential_gain else rel

    expected_set = set(expected_relevance)
    top_k = retrieved_ids[:k]
    seen: set[str] = set()
    dcg = 0.0
    for i, rid in enumerate(top_k, start=1):
        m = _match_expected(rid, expected_set)
        if m is None or m in seen:
            continue
        seen.add(m)
        dcg += _gain(expected_relevance.get(m, 0.0)) / math.log2(i + 1)
    ideal_relevances = sorted(expected_relevance.values(), reverse=True)[:k]
    idcg = sum(_gain(rel) / math.log2(i + 1) for i, rel in enumerate(ideal_relevances, start=1))
    if idcg == 0:
        return 0.0
    return dcg / idcg


def average_precision(retrieved_ids: list[str], expected_ids: set[str]) -> float:
    """Average Precision — precision averaged over the ranks where relevant items appear.

    The per-query building block of MAP (Mean Average Precision). Captures
    where in the ranking the relevant items sit, weighted by precision at
    each hit position; complements NDCG which weights by log-discounted gain.
    Hierarchical matching consistent with `_match_expected`.
    """
    if not expected_ids:
        return 0.0
    seen: set[str] = set()
    s = 0.0
    for i, rid in enumerate(retrieved_ids, start=1):
        m = _match_expected(rid, expected_ids)
        if m is not None and m not in seen:
            seen.add(m)
            s += len(seen) / i
    return s / len(expected_ids)


def r_precision(retrieved_ids: list[str], expected_ids: set[str]) -> float:
    """Precision at rank R, where R = number of expected (relevant) items.

    Self-tuning k: a query with 3 relevant items is scored at P@3, a query
    with 8 at P@8. Removes the arbitrary fixed-k choice when comparing across
    queries with very different relevance-set sizes.
    """
    if not expected_ids:
        return 0.0
    r = len(expected_ids)
    matched: set[str] = set()
    for rid in retrieved_ids[:r]:
        m = _match_expected(rid, expected_ids)
        if m is not None:
            matched.add(m)
    return len(matched) / r


def bpref(
    retrieved_ids: list[str],
    expected_relevant: set[str],
    judged_nonrelevant: set[str],
) -> float:
    """Binary Preference (Buckley & Voorhees 2004) — robust to incomplete pools.

    Counts only judged non-relevant items ranked above each relevant item;
    unjudged items are ignored. When the judgment pool is partial (KB Arena
    typically labels a subset of queries), MAP silently penalizes systems for
    surfacing unjudged-but-truly-relevant items; bpref does not.

    bpref = (1/R) * Σ_{r ∈ relevant retrieved} (1 - |n above r| / min(R, N))

    R = |expected_relevant|, N = |judged_nonrelevant|, n = judged nonrel
    ranked above r.
    """
    if not expected_relevant:
        return 0.0
    r_count = len(expected_relevant)
    n_count = len(judged_nonrelevant)
    denom = max(1, min(r_count, n_count))
    seen_rel: set[str] = set()
    n_above = 0
    s = 0.0
    for rid in retrieved_ids:
        m = _match_expected(rid, expected_relevant)
        if m is not None and m not in seen_rel:
            seen_rel.add(m)
            # TREC bpref clamps the inner term so it stays in [0, 1] when
            # many non-relevant items rank above a single relevant one.
            n_clamped = min(n_above, denom)
            s += 1.0 - (n_clamped / denom)
        elif _match_expected(rid, judged_nonrelevant) is not None:
            # A positive matches through `_candidate_ids`, so a negative must
            # too. Raw equality never matched `L1:doc::no` against `doc::no`,
            # and bpref then ignored a judged negative ranked above a hit.
            n_above += 1
    return s / r_count


def compute_all(
    retrieved: list[RetrievedChunk],
    expected_ids: set[str],
    k: int = 5,
    expected_doc_ids: set[str] | None = None,
    judged_nonrelevant: set[str] | None = None,
    expected_relevance: dict[str, float] | None = None,
    exponential_gain: bool = False,
) -> RetrievalMetrics:
    """Compute the IR metric bundle for one query.

    If `expected_ids` is empty and `expected_doc_ids` is provided, falls back
    to matching those references, each a section or a whole document.
    Explicit negative labels deny credit for the matched chunk and count in
    bpref. When the caller omits them, bpref treats retrieved chunks without
    a positive match as nonrelevant.
    `expected_relevance` lifts NDCG to graded relevance when provided;
    `exponential_gain` selects the 2^rel - 1 gain function.
    """
    fallback = False
    nonrel = judged_nonrelevant
    # A question whose every chunk got grade 0 has ground truth: the judge
    # read the chunks and rejected them. Falling back to the document then
    # awards relevance the judgments contradict.
    if not expected_ids and expected_doc_ids and not judged_nonrelevant:
        target = source_ref_targets(expected_doc_ids)
        # Each miss keeps its own id, so bpref's negative proxy counts every miss.
        # One shared id made the proxy set size 1, and any miss above a hit then
        # zeroed that hit's term. The prefix has no "::" and starts no target.
        prefix = "_"
        while any(t.startswith(prefix) for t in target):
            prefix += "_"
        ids_in_top_k = [
            _match_source_ref(c.chunk_id, c.doc_id, target, c.metadata) or f"{prefix}{i}"
            for i, c in enumerate(retrieved)
        ]
        fallback = True
    else:
        target = expected_ids
        labels = target | (judged_nonrelevant or set())
        ids_in_top_k = [_labelled_id(c.chunk_id, c.doc_id, c.metadata, labels) for c in retrieved]
        if judged_nonrelevant:
            # Give negatives IDs with no relevant ancestor. Preserve their count for bpref.
            prefix = "_"
            used = (
                labels
                | set(expected_relevance or {})
                | {candidate for chunk_id in ids_in_top_k for candidate in _candidate_ids(chunk_id)}
            )
            while any(ref.startswith(prefix) for ref in used):
                prefix += "_"
            aliases = {ref: f"{prefix}{i}" for i, ref in enumerate(sorted(judged_nonrelevant))}
            for i, chunk_id in enumerate(ids_in_top_k):
                matched = _match_expected(chunk_id, labels)
                if matched in aliases and matched not in target:
                    ids_in_top_k[i] = aliases[matched]
            nonrel = set(aliases.values())

    relevance = expected_relevance if expected_relevance else {rid: 1.0 for rid in target}
    hits_set = sorted(
        {m for rid in ids_in_top_k[:k] if (m := _match_expected(rid, target)) is not None}
    )

    # bpref non-relevant proxy when caller did not supply explicit judgments:
    # treat retrieved-but-not-matched as judged non-relevant (TREC bpref-10).
    if nonrel is None:
        nonrel = {rid for rid in ids_in_top_k if _match_expected(rid, target) is None}

    return RetrievalMetrics(
        k=k,
        recall_at_k=recall_at_k(ids_in_top_k, target, k),
        precision_at_k=precision_at_k(ids_in_top_k, target, k),
        hit_at_k=hit_at_k(ids_in_top_k, target, k),
        mrr=mrr(ids_in_top_k, target),
        ndcg_at_k=ndcg_at_k(ids_in_top_k, relevance, k, exponential_gain=exponential_gain),
        average_precision=average_precision(ids_in_top_k, target),
        r_precision=r_precision(ids_in_top_k, target),
        bpref=bpref(ids_in_top_k, target, nonrel),
        expected_count=len(target),
        retrieved_count=len(retrieved),
        hits=hits_set,
        fallback_doc_level=fallback,
    )
