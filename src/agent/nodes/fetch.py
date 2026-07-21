"""fetch node: pull abstracts for the candidate PMIDs. No LLM."""

from __future__ import annotations

from agent.logging_config import get_logger
from agent.state import AgentState
from agent.tools import fetch_abstracts

log = get_logger("agent.node.fetch")


def fetch(state: AgentState) -> dict:
    """Read pmids, write retrieved (Evidence records).

    Dedup and caching happen down in the client, this just calls it.
    """
    pmids = state.get("pmids", [])
    log.info("▶ fetch: efetch %d PMIDs", len(pmids))
    retrieved = fetch_abstracts(pmids) if pmids else []
    with_abstract = sum(1 for ev in retrieved if ev["abstract"])
    log.info(
        "✓ fetch: %d records (%d with abstract, %d empty)",
        len(retrieved),
        with_abstract,
        len(retrieved) - with_abstract,
    )
    for ev in retrieved:
        log.debug(
            "  [%s] %s chars=%d (%s, %s)",
            ev["pmid"],
            "abstract" if ev["abstract"] else "NO-ABSTRACT",
            len(ev["abstract"]),
            ev["journal"] or "?",
            ev["year"] if ev["year"] is not None else "n.d.",
        )
    return {"retrieved": retrieved}
