"""grade node: score this loop's evidence for relevance (cheap LLM).

One batched Haiku call scores every record that has an abstract. Records with no
abstract are auto-scored 0.0 and skipped since they can't ground anything.
Anything at or above RELEVANCE_THRESHOLD gets added to graded.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from agent.logging_config import get_logger
from agent.models import make_cheap
from agent.prompts import GRADE_SYSTEM
from agent.state import AgentState, Evidence, RelevanceScores

log = get_logger("agent.node.grade")

# keep an abstract only if it scores at least this. relevance is the whole
# context for the answer, so lean toward quality.
RELEVANCE_THRESHOLD = 0.55

# ~20 abstracts each with a sentence of reasoning needs way more than
# make_cheap()'s 1024 default. A batch ran ~1.4-1.6k tokens and the model
# started dropping reasons on the last entries. 4096 fits a full batch.
_grader = make_cheap(max_tokens=4096).with_structured_output(
    RelevanceScores, method="json_schema"
)


def _format_for_grading(records: list[Evidence]) -> str:
    """Render the records that have an abstract as a PMID-tagged block."""
    blocks = [
        f"[PMID {ev['pmid']}] {ev['title']}\n{ev['abstract']}"
        for ev in records
        if ev["abstract"]
    ]
    return "\n\n".join(blocks)


def grade(state: AgentState) -> dict:
    """Read question + retrieved, add the survivors to graded.

    Returns the graded delta (the reducer accumulates it) plus this loop's
    scored retrieved list so the logs and reflect can see the scores.
    """
    question = state["question"]
    retrieved = state.get("retrieved", [])

    gradable = [ev for ev in retrieved if ev["abstract"]]
    log.info(
        "▶ grade: scoring %d abstract(s) (%d auto-scored 0.0, no abstract) "
        "[threshold=%.2f]",
        len(gradable),
        len(retrieved) - len(gradable),
        RELEVANCE_THRESHOLD,
    )

    scored_by_pmid: dict[str, tuple[float, str]] = {}
    if gradable:
        result: RelevanceScores = _grader.invoke(
            [
                SystemMessage(
                    content=GRADE_SYSTEM.format(abstracts=_format_for_grading(gradable))
                ),
                HumanMessage(content=question),
            ]
        )
        for s in result.scores:
            # clamp to [0,1] just in case the model goes outside it
            scored_by_pmid[s.pmid] = (max(0.0, min(1.0, s.score)), s.reason)
        # if the grader skipped some abstracts they hit the 0.0 default below and
        # get dropped. log it so it's not silent.
        missing = [ev["pmid"] for ev in gradable if ev["pmid"] not in scored_by_pmid]
        if missing:
            log.warning(
                "  grade: model scored %d/%d abstracts, missing (dropped): %s",
                len(scored_by_pmid),
                len(gradable),
                missing,
            )

    scored: list[Evidence] = []
    for ev in retrieved:
        if not ev["abstract"]:
            # no abstract, auto-score low so it gets skipped
            score, reason = 0.0, "No abstract available to assess relevance."
        else:
            score, reason = scored_by_pmid.get(
                ev["pmid"], (0.0, "Grader returned no score for this record.")
            )
        scored.append({**ev, "score": score, "reason": reason})
        # full per-abstract line: score plus the grader's reason
        log.debug(
            "  [%s] score=%.2f %s | %s",
            ev["pmid"],
            score,
            "KEEP" if score >= RELEVANCE_THRESHOLD else "drop",
            reason,
        )

    survivors = [ev for ev in scored if ev["score"] >= RELEVANCE_THRESHOLD]
    kept = sorted(survivors, key=lambda e: e["score"], reverse=True)
    log.info(
        "completed grade: %d/%d passed threshold. kept PMIDs=%s",
        len(survivors),
        len(retrieved),
        [(e["pmid"], round(e["score"], 2)) for e in kept],
    )
    return {"retrieved": scored, "graded": survivors}
