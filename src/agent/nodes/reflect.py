"""reflect node: answer or search again. No LLM, just logic.

After grading, look at how much relevant evidence piled up. If it's enough, or
we hit the loop cap, go to synthesize. Otherwise bump the loop counter, broaden
the query, and go back to search.
"""

from __future__ import annotations

from agent.logging_config import get_logger
from agent.state import AgentState

log = get_logger("agent.node.reflect")

# enough relevant abstracts to try an answer
MIN_GRADED = 3
# hard cap on retrieval loops
MAX_LOOPS = 3


def _broaden(plan):
    """Loosen the plan for a retry: drop type filters first, then widen dates.

    Simple and deterministic. Could later hand the failed query back to the plan
    LLM for a smarter reword.
    """
    if plan.article_types:
        return plan.model_copy(update={"article_types": []})
    if plan.mindate is not None or plan.maxdate is not None:
        return plan.model_copy(update={"mindate": None, "maxdate": None})
    return plan  # nothing left to loosen, the loop cap stops us


def reflect(state: AgentState) -> dict:
    """Read graded + loop_count, set route and maybe the loop state."""
    graded = state.get("graded", [])
    loop_count = state.get("loop_count", 0)

    if len(graded) >= MIN_GRADED or loop_count + 1 >= MAX_LOOPS:
        why = (
            f"enough evidence ({len(graded)}>={MIN_GRADED})"
            if len(graded) >= MIN_GRADED
            else f"loop cap reached ({loop_count + 1}/{MAX_LOOPS})"
        )
        log.info("✓ reflect: → synthesize (%s)", why)
        return {"route": "answer"}

    new_plan = _broaden(state["plan"])
    log.info(
        "↻ reflect: → search (only %d/%d graded; loop %d→%d) broadened query=%r",
        len(graded),
        MIN_GRADED,
        loop_count,
        loop_count + 1,
        new_plan.query,
    )
    return {
        "route": "search",
        "loop_count": loop_count + 1,
        "plan": new_plan,
        "queries": state.get("queries", []) + [new_plan.query],
    }


def route_after_reflect(state: AgentState) -> str:
    """Edge selector: 'search' to loop, else 'answer'."""
    return "search" if state.get("route") == "search" else "answer"
