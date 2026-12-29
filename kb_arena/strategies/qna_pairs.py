"""Strategy 3: QnA Pairs — pre-generated answers indexed by question embeddings.

Build time: LLM (Sonnet) generates 3-5 QnA pairs per section.
Query time: match question embeddings → return pre-generated answer (no LLM call).
Higher upfront cost, near-zero runtime cost once built.
"""

from __future__ import annotations

import asyncio
import time

import chromadb

from kb_arena.generate.qna import generate_pairs_for_section
from kb_arena.models.document import Document, Section
from kb_arena.models.retrieval import RetrievalTrace, RetrievedChunk
from kb_arena.settings import settings
from kb_arena.strategies.base import AnswerResult, Strategy, validate_top_k
from kb_arena.strategies.chroma_index import (
    INIT_LOCK,
    index_build_lock,
    new_generation,
    parse_query_result,
    publish_collection_build,
    query_in_thread,
    run_to_completion,
)
from kb_arena.strategies.embeddings import get_embedding_function

COLLECTION_NAME = "qna_pairs"

ANSWER_PROMPT = (
    "You are a documentation assistant. A user asked a question"
    " and retrieved a pre-generated answer.\n"
    "Lightly rephrase the answer to directly address the user's phrasing."
    " Keep it factual and concise."
)


class QnAPairStrategy(Strategy):
    """Pre-generated QnA pairs indexed by question embeddings.

    Build is expensive (LLM per section). Queries are fast (embedding lookup only).
    """

    name = "qna_pairs"

    def __init__(self, chroma_client=None, llm_client=None):
        super().__init__()
        self._client = chroma_client
        self._collection = None
        self._llm = llm_client

    def _get_client(self):
        if self._client is None:
            self._client = chromadb.PersistentClient(path=settings.chroma_path)
        return self._client

    def _get_collection(self):
        with INIT_LOCK:
            if self._collection is not None:
                return self._collection
            ef = get_embedding_function()
            self._collection = self._get_client().get_or_create_collection(
                name=COLLECTION_NAME,
                embedding_function=ef,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def _get_llm(self):
        if self._llm is None:
            from kb_arena.llm.client import LLMClient

            self._llm = LLMClient()
        return self._llm

    async def _generate_pairs(self, section: Section, doc_id: str) -> list[dict]:
        """Ask Sonnet to generate 3-5 QnA pairs for a section."""
        return await generate_pairs_for_section(section, doc_id, self._get_llm())

    async def build_index(self, documents: list[Document]) -> None:
        """Generate QnA pairs for every section, embed questions, store answers as metadata."""
        collection = await asyncio.to_thread(self._get_collection)
        ids, questions, metadatas = [], [], []
        pair_counter = 0

        sem = asyncio.Semaphore(5)

        async def _bounded_generate(section, doc_id):
            async with sem:
                pairs = await self._generate_pairs(section, doc_id)
                if not pairs:
                    raise RuntimeError(
                        f"Q&A generation returned no pairs for {doc_id}/{section.id}"
                    )
                return pairs

        for doc in documents:
            sections = [s for s in doc.sections if s.content.strip()]
            results = await asyncio.gather(*[_bounded_generate(s, doc.id) for s in sections])
            for section, pairs in zip(sections, results):
                for pair in pairs:
                    q = pair.get("question", "").strip()
                    a = pair.get("answer", "").strip()
                    if not q or not a:
                        continue

                    pair_id = f"qna::{doc.id}::{section.id}::{pair_counter}"
                    pair_counter += 1
                    ids.append(f"{doc.corpus}::{pair_id}")
                    questions.append(q)
                    metadatas.append(
                        {
                            "answer": a[:2000],  # ChromaDB metadata value limit
                            "source_id": doc.id,
                            "corpus": doc.corpus,
                            "chunk_id": f"qna:{pair_id}",
                            "section_id": section.id,
                            "section_ref": pair.get("section_ref", ""),
                        }
                    )

        corpora = list(dict.fromkeys(doc.corpus for doc in documents))
        if not corpora:
            return
        generation = new_generation()
        async with index_build_lock():
            # Embedding and upsert run on the calling thread inside Chroma,
            # so they go to a worker thread to keep the loop free.
            await run_to_completion(
                publish_collection_build,
                collection,
                COLLECTION_NAME,
                corpora,
                generation,
                ids,
                questions,
                metadatas,
            )

    async def query(self, question: str, top_k: int = 5, corpus: str = "all") -> AnswerResult:
        """Match question embedding → retrieve pre-generated answer.

        No LLM call for the answer itself — just embedding lookup.
        """
        validate_top_k(top_k)
        start = self._start_timer()
        collection = await asyncio.to_thread(self._get_collection)

        retrieval_start = time.perf_counter()
        query_kwargs = {
            "query_texts": [question],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        results = await query_in_thread(collection, COLLECTION_NAME, corpus, query_kwargs)
        ids, matched_questions, metas, distances = parse_query_result(results)
        retrieval_ms = (time.perf_counter() - retrieval_start) * 1000

        retrieved_chunks = [
            RetrievedChunk(
                chunk_id=(
                    metas[i].get("chunk_id")
                    if i < len(metas) and metas[i].get("chunk_id")
                    else f"qna:{ids[i]}"
                    if i < len(ids)
                    else f"qna:unknown-{i}"
                ),
                doc_id=(metas[i].get("source_id") if i < len(metas) else "") or "",
                content=(
                    f"Q: {matched_questions[i]}\nA: {metas[i].get('answer', '')}"
                    if i < len(metas) and i < len(matched_questions)
                    else ""
                ),
                score=1.0 - distances[i],
                rank=i + 1,
                source_strategy=self.name,
                metadata=dict(metas[i]) if i < len(metas) else {},
            )
            for i in range(len(matched_questions))
        ]
        trace = RetrievalTrace(
            query=question, retrieved=retrieved_chunks, latency_ms=retrieval_ms, top_k=top_k
        )

        if not metas:
            return AnswerResult(
                answer="No relevant QnA pairs found for this question.",
                sources=[],
                retrieval=trace,
                strategy=self.name,
                latency_ms=self._record_metrics(start),
                retrieval_latency_ms=retrieval_ms,
            )

        # Best match is first result
        best_meta = metas[0]
        best_answer = best_meta.get("answer", "")
        sources = list({m.get("source_id", "") for m in metas if m.get("source_id")})

        # If the matched question aligns well, return pre-generated answer directly
        # Otherwise do a light rephrase to address the user's phrasing
        matched_q = matched_questions[0] if matched_questions else ""
        answer = best_answer
        total_tokens = 0
        total_cost = 0.0
        gen_ms = 0.0
        if best_answer and matched_q and matched_q.lower() != question.lower():
            llm = self._get_llm()
            context = (
                f"User question: {question}\nMatched question: {matched_q}"
                f"\nPre-generated answer: {best_answer}"
            )
            gen_start = time.perf_counter()
            resp = await llm.generate(
                query=question,
                context=context,
                system_prompt=ANSWER_PROMPT,
                purpose="answer",
                max_tokens=500,
            )
            gen_ms = (time.perf_counter() - gen_start) * 1000
            answer = resp.text
            total_tokens = resp.total_tokens
            total_cost = resp.cost_usd

        latency_ms = self._record_metrics(
            start, tokens=total_tokens, cost=total_cost, sources=sources
        )
        return AnswerResult(
            answer=answer,
            sources=sources,
            retrieval=trace,
            strategy=self.name,
            latency_ms=latency_ms,
            retrieval_latency_ms=retrieval_ms,
            generation_latency_ms=gen_ms,
            tokens_used=total_tokens,
            cost_usd=total_cost,
        )
