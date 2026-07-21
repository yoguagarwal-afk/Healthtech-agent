"""search node: run the planned query against PubMed. No LLM."""

from __future__ import annotations

from agent.logging_config import get_logger
from agent.state import AgentState
from agent.tools import search_pubmed

log = get_logger("agent.node.search")

# cap on how many PMIDs we pull per search
RETMAX = 20


def search(state: AgentState) -> dict:
    """Read plan, write pmids (the candidate PMID list)."""
    plan = state["plan"]
    log.info("▶ search: esearch query=%r (retmax=%d)", plan.query, RETMAX)
    pmids = search_pubmed(
        plan.query,
        mindate=plan.mindate,
        maxdate=plan.maxdate,
        article_types=plan.article_types or None,
        retmax=RETMAX,
    )
    log.info("✓ search: %d PMIDs returned", len(pmids))
    log.debug("  PMIDs: %s", pmids)
    return {"pmids": pmids}
