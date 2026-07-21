"""synthesize node: write a grounded, cited answer. Main LLM."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from agent.logging_config import get_logger
from agent.models import make_main
from agent.prompts import SYNTHESIZE_SYSTEM
from agent.state import AgentState, Citation, Evidence, SynthesisResult

log = get_logger("agent.node.synthesize")

# medium effort, this is the quality-sensitive step. json_schema works with
# adaptive thinking, the default tool-calling path doesn't.
_synthesizer = make_main(effort="medium").with_structured_output(
    SynthesisResult, method="json_schema"
)

# cap on abstracts fed to the prompt
_MAX_ABSTRACTS = 20


def _format_evidence(records: list[Evidence]) -> str:
    """Render abstracts as a PMID-tagged block for the prompt."""
    blocks: list[str] = []
    for ev in records:
        if not ev["abstract"]:
            continue
        year = ev["year"] if ev["year"] is not None else "n.d."
        blocks.append(
            f"[PMID {ev['pmid']}] {ev['title']} ({ev['journal']}, {year})\n"
            f"{ev['abstract']}"
        )
    return "\n\n".join(blocks) if blocks else "(no abstracts available)"


def synthesize(state: AgentState) -> dict:
    """Read question + graded, write answer + citations.

    Cites only from graded (what passed the threshold), ranked by score. Drops
    any citation whose PMID isn't in that set, as a backstop before verify. If
    nothing cleared grading, says so honestly instead of making something up.
    """
    question = state["question"]
    graded = sorted(
        state.get("graded", []), key=lambda ev: ev["score"], reverse=True
    )[:_MAX_ABSTRACTS]

    if not graded:
        log.info("✓ synthesize: no graded evidence → honest no-evidence answer")
        return {
            "answer": (
                "I searched PubMed but found no sufficiently relevant papers to "
                "answer this question, so I can't give an evidence-grounded "
                "answer. Rather than speculate, I'm reporting that the retrieved "
                "literature did not address it. This is an evidence summary, not "
                "medical advice."
            ),
            "citations": [],
        }

    # on a retry from verify, pass the checker's feedback into the request
    feedback = state.get("verify_feedback", "")
    human = question
    if feedback:
        log.info("▶ synthesize: RETRY with verify feedback: %s", feedback)
        human = (
            f"{question}\n\n[Revision note from fact-checker — your previous "
            f"answer had ungrounded claims: {feedback} Fix these; keep every "
            f"claim tied to a provided [PMID].]"
        )
    else:
        log.info("▶ synthesize: grounding answer in %d graded abstract(s)", len(graded))

    result: SynthesisResult = _synthesizer.invoke(
        [
            SystemMessage(
                content=SYNTHESIZE_SYSTEM.format(evidence=_format_evidence(graded))
            ),
            HumanMessage(content=human),
        ]
    )

    valid_pmids = {ev["pmid"] for ev in graded}
    citations = [c for c in result.citations if c.pmid in valid_pmids]
    dropped = len(result.citations) - len(citations)
    if dropped:
        log.warning(
            "  synthesize: dropped %d citation(s) with PMIDs not in graded evidence",
            dropped,
        )
    log.info(
        "✓ synthesize: answer=%d chars, %d citation(s) → PMIDs=%s",
        len(result.answer),
        len(citations),
        [c.pmid for c in citations],
    )
    return {"answer": result.answer, "citations": citations}
