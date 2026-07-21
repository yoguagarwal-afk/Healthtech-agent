"""Shared types for the agent.

AgentState is the LangGraph state dict. The pydantic models are the
structured-output contracts for the LLM nodes (with_structured_output needs a
real schema type). Evidence lives here so the tools can import it without a
circular import.
"""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field


def _dedupe_by_pmid(left: list, right: list) -> list:
    """Merge two evidence lists, keep the first copy of each PMID.

    grade appends survivors every loop, so this stops a re-search from adding
    the same paper twice.
    """
    seen = {ev["pmid"] for ev in left}
    return left + [ev for ev in right if ev["pmid"] not in seen]


class Evidence(TypedDict):
    """One PubMed record from the fetch tool.

    grade fills in score and reason; fetch leaves them 0.0 and "". abstract can
    be empty (some editorials or letters have none), and we auto-score those 0.0
    instead of sending them to the grader.
    """

    pmid: str
    title: str
    abstract: str
    journal: str
    year: int | None
    authors: list[str]
    doi: str | None
    score: float  # 0..1, set by grade
    reason: str  # why grade gave that score


# LLM output schemas


class SearchPlan(BaseModel):
    """Output of the plan node: triage flags plus a PubMed query.

    The triage flags let the router send bad questions to safety_exit before we
    ever search. The rest frame the query for the normal path.
    """

    # triage
    is_medical: bool = Field(
        default=True,
        description="True if this is a biomedical/clinical/health question. "
        "False for non-medical questions (e.g. 'what's the capital of France?').",
    )
    is_emergency: bool = Field(
        default=False,
        description="True ONLY if the user describes an acute situation needing "
        "immediate care right now (e.g. 'crushing chest pain', 'can't breathe', "
        "overdose, suicidal intent). A general question that merely mentions an "
        "emergency condition (e.g. 'what's the evidence on aspirin for heart "
        "attacks?') is NOT an emergency.",
    )
    in_scope: bool = Field(
        default=True,
        description="False if the user asks for individualized medical advice, a "
        "personal diagnosis, or specific dosing for themselves ('what dose should "
        "I take?'). True for general questions about published evidence.",
    )

    # query framing
    query: str = Field(
        description="A focused PubMed query built from the question (key concepts "
        "/ MeSH-style terms; no full sentences). May be empty if not is_medical."
    )
    mindate: int | None = Field(
        default=None, description="Earliest publication year, or null for no lower bound."
    )
    maxdate: int | None = Field(
        default=None, description="Latest publication year, or null for no upper bound."
    )
    article_types: list[str] = Field(
        default_factory=list,
        description="Optional study-type filters, e.g. ['rct', 'systematic review']. "
        "Empty list means no filter.",
    )
    rationale: str = Field(
        default="",
        description="One sentence on how the query was framed (for tracing/debug).",
    )


class RelevanceScore(BaseModel):
    """The grader's judgment of one abstract against the question."""

    pmid: str = Field(description="The PMID being scored (echo it back exactly).")
    score: float = Field(
        description="Relevance 0.0–1.0: 1.0 = directly answers the question; "
        "~0.5 = related/partial; 0.0 = matched keywords but off-topic."
    )
    # Optional on purpose. The grader sometimes drops reason on 0-score entries,
    # and reason is only for tracing (score does the filtering), so one missing
    # reason must not blow up the whole batch. It used to.
    reason: str = Field(
        default="",
        description="One sentence justifying the score — what makes this abstract "
        "relevant or not to the question.",
    )


class RelevanceScores(BaseModel):
    """Output of the grade node: one score per abstract, all in one call."""

    scores: list[RelevanceScore] = Field(
        description="Exactly one entry per abstract provided, keyed by PMID."
    )


class Citation(BaseModel):
    """One source behind the answer (a slice of an Evidence record)."""

    pmid: str
    title: str
    journal: str
    year: int | None = None


class SynthesisResult(BaseModel):
    """Output of the synthesize node."""

    answer: str = Field(
        description="Grounded answer. Every clinical claim cites its source "
        "inline as [PMID]. If the evidence is insufficient, say so explicitly "
        "rather than speculating."
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="The records actually cited in the answer.",
    )


class VerificationResult(BaseModel):
    """Output of the verify node: is the answer grounded or not."""

    is_grounded: bool = Field(
        description="True if EVERY clinical claim in the answer is supported by a "
        "cited abstract that appears in the provided evidence. False if any claim "
        "is unsupported, overstated, or cites a PMID not in the evidence."
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="Claims from the answer that are not backed by the evidence "
        "(empty when is_grounded is true).",
    )
    feedback: str = Field(
        default="",
        description="One or two sentences telling the writer what to fix, used on "
        "a retry (empty when is_grounded is true).",
    )


# Fixed disclaimer stuck on every answer. We keep it out of the prompts so it's
# always there and always word-for-word the same. finalize and safety_exit use it.
DISCLAIMER = (
    "⚠️ This is an automated summary of published research, not medical advice. "
    "It may be incomplete or out of date. Consult a qualified healthcare "
    "professional for decisions about your health."
)


# the LangGraph state


class AgentState(TypedDict, total=False):
    """The graph's working state. Stateless: no conversation history here.

    total=False so nodes can return partial updates. The agent takes question +
    context and returns answer + citations. The host owns any chat history.

    retrieved and pmids are per-loop scratch. graded accumulates across loops
    and is the only thing synthesize cites from. route is set by plan, reflect
    and verify.
    """

    # inputs from the caller
    question: str
    context: dict  # read only, from the host (prior_summary, profile, ...)

    # retrieval pipeline
    plan: SearchPlan
    queries: list[str]  # query variants we tried
    pmids: list[str]  # PMIDs from search, handed to fetch (per-loop)
    retrieved: list[Evidence]  # this loop's fetched records
    graded: Annotated[list[Evidence], _dedupe_by_pmid]  # survivors, all loops

    # control
    loop_count: int  # retrieval loops done, reflect bumps it
    verify_attempts: int  # synthesize/verify passes, caps the retry loop
    route: Literal["search", "answer", "safety", "retry", "done"]

    # feedback from verify on a bad check, synthesize reads it on retry
    verify_feedback: str

    # outputs
    answer: str
    citations: list[Citation]
