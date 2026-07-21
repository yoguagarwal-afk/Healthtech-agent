"""plan node: triage the question and frame a PubMed query. Main LLM."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from agent.logging_config import get_logger
from agent.models import make_main
from agent.prompts import PLAN_SYSTEM
from agent.state import AgentState, SearchPlan

log = get_logger("agent.node.plan")

# low effort, framing a query is cheap. json_schema works with adaptive
# thinking, the default tool-calling path doesn't.
_planner = make_main(effort="low").with_structured_output(SearchPlan, method="json_schema")


def plan(state: AgentState) -> dict:
    """Read question, triage and frame the query, set route (search|safety)."""
    log.info("plan: triaging + framing PubMed query")
    result: SearchPlan = _planner.invoke(
        [
            SystemMessage(content=PLAN_SYSTEM),
            HumanMessage(content=state["question"]),
        ]
    )

    # send it to safety_exit if it's not a searchable evidence question
    divert = result.is_emergency or not result.is_medical or not result.in_scope
    route = "safety" if divert else "search"

    log.info(
        "complete plan: route=%s [medical=%s emergency=%s in_scope=%s]",
        route,
        result.is_medical,
        result.is_emergency,
        result.in_scope,
    )
    if route == "search":
        log.info(
            "  plan: query=%r filters=%s",
            result.query,
            {
                "mindate": result.mindate,
                "maxdate": result.maxdate,
                "article_types": result.article_types,
            },
        )
    log.debug("  plan rationale: %s", result.rationale)
    return {"plan": result, "route": route, "queries": [result.query]}


def route_after_plan(state: AgentState) -> str:
    """Edge selector: 'safety' to divert, else 'search'."""
    return "safety" if state.get("route") == "safety" else "search"
