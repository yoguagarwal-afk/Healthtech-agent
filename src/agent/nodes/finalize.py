"""finalize node: format the final answer. No LLM.

Last node on the main path, after verify. Sticks the disclaimer on the answer
(kept out of the synthesize prompt so it's always there and always the same,
like safety_exit does). The answer keeps its inline [PMID] markers for
grounding, but the full source list (title + URL) goes to the log, not the
answer, so the answer stays readable. state["citations"] still has the
structured list if something downstream wants it.
"""

from __future__ import annotations

from agent.logging_config import get_logger
from agent.state import DISCLAIMER, AgentState, Citation

log = get_logger("agent.node.finalize")

_PUBMED_URL = "https://pubmed.ncbi.nlm.nih.gov/{pmid}/"


def _log_citations(citations: list[Citation]) -> None:
    """Write the full source list (title + URL) to the log, one per line."""
    for i, c in enumerate(citations, 1):
        year = c.year if c.year is not None else "n.d."
        log.info(
            "  source %d: [%s] %s | %s (%s) %s",
            i,
            c.pmid,
            c.title,
            c.journal,
            year,
            _PUBMED_URL.format(pmid=c.pmid),
        )


def finalize(state: AgentState) -> dict:
    """Read answer + citations, write the final answer with the disclaimer.

    Sources go to the log, not onto the answer.
    """
    answer = state.get("answer", "")
    citations = state.get("citations", [])

    final = f"{answer.strip()}\n\n{DISCLAIMER}"

    log.info("✓ finalize: answer + disclaimer; %d source(s) logged below", len(citations))
    _log_citations(citations)
    return {"answer": final}
