"""Acceptance: Retriever Lab keeps the model calls a strategy needs to retrieve.

Retriever Lab's retrieval-only mode blanked every model call. HyDE then raised on
its empty rewrite, Multi-Query got no sub-queries, and the Agentic judge read empty
text, so a Retriever Lab number for those three measured no rewrite and no loop.

The contract these tests hold, under `_PatchLLMClient()` and `_retrieve_only()`:

- A model call that chooses what to retrieve still runs: the HyDE rewrite, the
  Multi-Query decomposition and the Agentic judge.
- The final answer call does not run.
- The returned RetrievalTrace records what those retrieval-time calls spent, in
  `retrieval_tokens` and `retrieval_cost_usd`.
- A strategy that makes no retrieval-time call records zero for both.

The fakes stand in for the Chroma query and the provider call only. No real model,
embedding provider or database runs.
"""

from __future__ import annotations

import pytest

from kb_arena.benchmark.retriever_lab import _PatchLLMClient, _retrieve_only
from kb_arena.llm.client import LLMClient, LLMResponse
from kb_arena.strategies import agentic as agentic_module
from kb_arena.strategies import naive_vector as naive_module
from kb_arena.strategies.agentic import (
    ANSWER_SYSTEM_PROMPT as AGENTIC_ANSWER_PROMPT,
)
from kb_arena.strategies.agentic import (
    JUDGE_SYSTEM_PROMPT,
    AgenticStrategy,
)
from kb_arena.strategies.hyde import HYDE_SYSTEM_PROMPT, HydeStrategy
from kb_arena.strategies.multi_query import MULTI_QUERY_SYSTEM_PROMPT, MultiQueryStrategy
from kb_arena.strategies.naive_vector import SYSTEM_PROMPT as NAIVE_ANSWER_PROMPT
from kb_arena.strategies.naive_vector import NaiveVectorStrategy

FAKE_ROW = {
    "ids": [["billing::plan-limits::0"]],
    "documents": [["The free plan allows three projects and one seat."]],
    "metadatas": [[{"chunk_id": "billing::plan-limits::0", "source_id": "billing"}]],
    "distances": [[0.1]],
}

ANSWER_PROMPTS = {NAIVE_ANSWER_PROMPT, AGENTIC_ANSWER_PROMPT}


async def _fake_query_in_thread(*args, **kwargs):
    return FAKE_ROW


@pytest.fixture
def system_prompts(monkeypatch):
    """Record the system prompt of every provider call, and answer each kind."""
    seen: list[str] = []

    async def fake_call(self, model_key, system, user, max_tokens=4096, **kwargs):
        seen.append(system)
        if system == JUDGE_SYSTEM_PROMPT:
            text = '{"enough": true, "refined_query": ""}'
        elif system.startswith(MULTI_QUERY_SYSTEM_PROMPT.split("{n}")[0]):
            text = "free plan project limit\nseats per workspace on the free plan"
        else:
            text = "The free plan allows three projects."
        return LLMResponse(text=text, input_tokens=10, output_tokens=5, cost_usd=0.001)

    monkeypatch.setattr(LLMClient, "_call", fake_call)
    monkeypatch.setattr(naive_module, "query_in_thread", _fake_query_in_thread)
    monkeypatch.setattr(agentic_module, "query_in_thread", _fake_query_in_thread)
    monkeypatch.setattr(NaiveVectorStrategy, "_get_collection", lambda self: object())
    monkeypatch.setattr(AgenticStrategy, "_get_collection", lambda self: object())
    return seen


def _llm() -> LLMClient:
    return LLMClient(api_key="test-key-not-real")


async def _lab_trace(strategy):
    with _PatchLLMClient():
        return await _retrieve_only(strategy, "How many projects does the free plan allow?", 5)


@pytest.mark.asyncio
async def test_hyde_rewrites_the_query_but_skips_the_answer(system_prompts):
    trace = await _lab_trace(HydeStrategy(llm_client=_llm()))

    assert HYDE_SYSTEM_PROMPT in system_prompts
    assert not ANSWER_PROMPTS & set(system_prompts)
    assert [c.chunk_id for c in trace.retrieved] == ["billing::plan-limits::0"]
    assert trace.retrieval_tokens == 15
    assert trace.retrieval_cost_usd == pytest.approx(0.001)


@pytest.mark.asyncio
async def test_multi_query_decomposes_the_question_but_skips_the_answer(system_prompts):
    trace = await _lab_trace(MultiQueryStrategy(llm_client=_llm()))

    assert any(p.startswith(MULTI_QUERY_SYSTEM_PROMPT.split("{n}")[0]) for p in system_prompts)
    assert not ANSWER_PROMPTS & set(system_prompts)
    assert trace.retrieved
    assert trace.retrieval_cost_usd == pytest.approx(0.001)


@pytest.mark.asyncio
async def test_agentic_runs_its_judge_but_skips_the_answer(system_prompts):
    trace = await _lab_trace(AgenticStrategy(llm_client=_llm()))

    assert JUDGE_SYSTEM_PROMPT in system_prompts
    assert not ANSWER_PROMPTS & set(system_prompts)
    assert trace.retrieved
    assert trace.retrieval_tokens >= 15
    assert trace.retrieval_cost_usd >= 0.001


@pytest.mark.asyncio
async def test_a_plain_dense_retriever_makes_no_model_call_in_the_lab(system_prompts):
    trace = await _lab_trace(NaiveVectorStrategy())

    assert system_prompts == []
    assert trace.retrieval_tokens == 0
    assert trace.retrieval_cost_usd == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_outside_the_lab_the_answer_call_still_runs(system_prompts):
    result = await HydeStrategy(llm_client=_llm()).query("How many projects?", top_k=5)

    assert HYDE_SYSTEM_PROMPT in system_prompts
    assert NAIVE_ANSWER_PROMPT in system_prompts
    assert result.answer
