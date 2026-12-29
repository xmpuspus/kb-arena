"""Benchmark question, evaluation result, and scoring models."""

from __future__ import annotations

import statistics
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class GroundTruth(BaseModel):
    """Human-verified ground truth for a benchmark question."""

    answer: str
    source_refs: list[str] = Field(default_factory=list)
    required_entities: list[str] = Field(default_factory=list)


class Constraints(BaseModel):
    """Structural evaluation constraints for a question."""

    must_mention: list[str] = Field(default_factory=list)
    must_not_claim: list[str] = Field(default_factory=list)
    max_tokens: int = 500


class Question(BaseModel):
    """A benchmark question with ground truth and evaluation constraints."""

    id: str
    tier: int = Field(ge=1, le=10)
    type: str  # factoid, comparison, relational, temporal, causal
    hops: int = Field(ge=1, le=5)
    question: str
    ground_truth: GroundTruth
    constraints: Constraints = Field(default_factory=Constraints)
    expected_chunks: list[str] = Field(default_factory=list)
    # Graded relevance per expected chunk: 2 answers the question, 1 supports
    # it. Empty means every expected chunk counts as grade 1.
    expected_grades: dict[str, int] = Field(default_factory=dict)
    # Chunks a judge read and called irrelevant. bpref counts these as real
    # negatives instead of guessing from what a run retrieved.
    judged_negatives: list[str] = Field(default_factory=list)
    split: Literal["development", "validation", "holdout", "unspecified"] = "unspecified"
    # Review provenance. The NIST corpus stamps every question with these. The
    # label and the drafting pass travel onto each AnswerRecord. The rationale
    # and the anchors stay here, joinable by question id. Pydantic drops
    # unknown keys on load, so a field not declared here never survives the
    # loader, even when the YAML carries it.
    review_status: Literal["machine-assisted-draft", "human-reviewed", "unspecified"] = (
        "unspecified"
    )
    reviewed_by: str = ""
    rationale: str = ""
    source_anchors: list[str] = Field(default_factory=list)

    @field_validator("expected_chunks", "judged_negatives")
    @classmethod
    def _nonblank_labels(cls, values: list[str]) -> list[str]:
        return [value for value in values if value.strip()]


class RetrievalMetrics(BaseModel):
    """Classical IR metrics for a single query against a single strategy."""

    k: int = 5
    recall_at_k: float = Field(ge=0.0, le=1.0, default=0.0)
    precision_at_k: float = Field(ge=0.0, le=1.0, default=0.0)
    hit_at_k: int = Field(ge=0, le=1, default=0)
    mrr: float = Field(ge=0.0, le=1.0, default=0.0)
    ndcg_at_k: float = Field(ge=0.0, le=1.0, default=0.0)
    # v0.8.0 added universal IR baselines and partial-pool robustness.
    average_precision: float = Field(ge=0.0, le=1.0, default=0.0)
    r_precision: float = Field(ge=0.0, le=1.0, default=0.0)
    bpref: float = Field(ge=0.0, le=1.0, default=0.0)
    expected_count: int = 0
    retrieved_count: int = 0
    hits: list[str] = Field(default_factory=list)
    fallback_doc_level: bool = False


class Score(BaseModel):
    """Evaluation score for a single answer."""

    accuracy: float = Field(ge=0.0, le=1.0)
    completeness: float = Field(ge=0.0, le=1.0, default=0.0)
    faithfulness: float = Field(ge=0.0, le=1.0, default=1.0)
    source_attribution: float = Field(ge=0.0, le=1.0, default=0.0)
    entity_coverage: float = Field(ge=0.0, le=1.0, default=0.0)
    structural_pass: bool = True
    mentions_found: list[str] = Field(default_factory=list)
    false_claims: list[str] = Field(default_factory=list)
    entities_found: list[str] = Field(default_factory=list)
    # RAGAS-compatible metrics (v0.4.0)
    ragas_faithfulness: float = Field(ge=0.0, le=1.0, default=0.0)
    ragas_context_precision: float = Field(ge=0.0, le=1.0, default=0.0)
    ragas_context_recall: float = Field(ge=0.0, le=1.0, default=0.0)
    ragas_answer_relevancy: float = Field(ge=0.0, le=1.0, default=0.0)
    evaluation_cost_usd: float = Field(ge=0.0, default=0.0)
    # Judge provenance: who graded, with which prompt, and what it said.
    # Empty when no LLM judge ran (structural fail or reference-free mode).
    judge_provider: str = ""
    judge_model: str = ""
    judge_prompt_hash: str = ""
    judge_raw: str = ""
    judge_rationale: str = ""


class AnswerRecord(BaseModel):
    """Record of a single strategy answering a single question."""

    question_id: str
    question_tier: int = 0
    question_type: str = "unknown"
    # Copied from the Question so a results file can never present a machine
    # draft as a reviewed question, and can name the pass that drafted it.
    # The rationale and source anchors stay on the question, keyed by id.
    question_review_status: str = "unspecified"
    question_reviewed_by: str = ""
    strategy: str
    answer: str
    score: Score
    latency_ms: float = 0.0
    retrieval_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    tokens_used: int = 0
    cost_usd: float = 0.0
    generation_cost_usd: float = 0.0
    evaluation_cost_usd: float = 0.0
    sources: list[str] = Field(default_factory=list)
    is_error: bool = False
    is_empty: bool = False
    error_message: str = ""
    attempt_count: int = 1
    response_length: int = 0
    retrieval_metrics: RetrievalMetrics | None = None


class LatencyStats(BaseModel):
    """Latency distribution statistics."""

    avg_ms: float = 0.0
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    min_ms: float = 0.0
    max_ms: float = 0.0

    @classmethod
    def from_values(cls, values: list[float]) -> LatencyStats:
        if not values:
            return cls()
        sorted_v = sorted(values)
        n = len(sorted_v)
        return cls(
            avg_ms=statistics.mean(sorted_v),
            p50_ms=sorted_v[n // 2],
            p95_ms=sorted_v[int(n * 0.95)] if n >= 20 else sorted_v[-1],
            p99_ms=sorted_v[int(n * 0.99)] if n >= 100 else sorted_v[-1],
            min_ms=sorted_v[0],
            max_ms=sorted_v[-1],
        )


class ReliabilityStats(BaseModel):
    """Response reliability metrics."""

    total_queries: int = 0
    successful_queries: int = 0
    error_count: int = 0
    empty_count: int = 0
    timeout_count: int = 0
    error_rate: float = 0.0
    empty_rate: float = 0.0
    success_rate: float = 0.0
    avg_faithfulness: float = 0.0
    avg_source_attribution: float = 0.0
    avg_entity_coverage: float = 0.0
    avg_response_length: float = 0.0


class BenchmarkResult(BaseModel):
    """Full benchmark results for a corpus and strategy."""

    corpus: str
    strategy: str
    run_id: str = ""
    timestamp: str = ""
    # The command that produced this result. `kb-arena evidence` used to build
    # one out of the corpus name, so the bundle named a command that measured
    # something else. A run knows its own command and nothing else does.
    command: list[str] = Field(default_factory=list)
    config_snapshot: dict = Field(default_factory=dict)
    # Version 1 files carry no manifest. Version 2 files carry the experiment
    # manifest below, and the leaderboard groups runs by its compatibility key.
    schema_version: int = 1
    judge_provider: str = ""
    manifest: dict = Field(default_factory=dict)
    total_questions: int = 0
    records: list[AnswerRecord] = Field(default_factory=list)
    stopped_by_cost_cap: bool = False

    # Accuracy dimensions
    accuracy_by_tier: dict[int, float] = Field(default_factory=dict)
    completeness_by_tier: dict[int, float] = Field(default_factory=dict)
    faithfulness_by_tier: dict[int, float] = Field(default_factory=dict)
    accuracy_by_type: dict[str, float] = Field(default_factory=dict)

    # Latency dimensions
    avg_latency_ms: float = 0.0
    latency: LatencyStats = Field(default_factory=LatencyStats)
    latency_by_tier: dict[int, LatencyStats] = Field(default_factory=dict)

    # Reliability dimensions
    reliability: ReliabilityStats = Field(default_factory=ReliabilityStats)

    # Cost
    total_cost_usd: float = 0.0
    cost_per_correct: float = 0.0

    # Retrieval quality metrics are populated when records have retrieval_metrics.
    ir_top_k: int = 5
    mean_recall_at_k: float = 0.0
    mean_precision_at_k: float = 0.0
    mean_hit_at_k: float = 0.0
    mean_mrr: float = 0.0
    mean_ndcg_at_k: float = 0.0
