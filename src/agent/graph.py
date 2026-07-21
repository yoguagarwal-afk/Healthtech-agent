"""The LangGraph wiring.

Flow:
    plan -> (safety_exit -> END)  or  (search -> fetch -> grade -> reflect)
    reflect -> search (loop, capped)  or  synthesize
    synthesize -> verify -> synthesize (retry, capped)  or  finalize -> END

Two guardrails. Up front, plan triages the question and sends emergencies,
out-of-scope, and non-medical to safety_exit before we search anything. At the
end, verify checks the answer is grounded and bounces back to synthesize once if
not; finalize adds the disclaimer.

Compiled with no checkpointer or store, the agent is stateless per request. The
cache lives in the PubMed client, not here.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from agent.nodes import (
    fetch,
    finalize,
    grade,
    plan,
    reflect,
    route_after_plan,
    route_after_reflect,
    route_after_verify,
    safety_exit,
    search,
    synthesize,
    verify,
)
from agent.state import AgentState


def build_graph():
    """Build and compile the agent graph."""
    g = StateGraph(AgentState)
    g.add_node("plan", plan)
    g.add_node("safety_exit", safety_exit)
    g.add_node("search", search)
    g.add_node("fetch", fetch)
    g.add_node("grade", grade)
    g.add_node("reflect", reflect)
    g.add_node("synthesize", synthesize)
    g.add_node("verify", verify)
    g.add_node("finalize", finalize)

    g.add_edge(START, "plan")
    # triage: safety off-ramp or normal retrieval
    g.add_conditional_edges(
        "plan",
        route_after_plan,
        {"safety": "safety_exit", "search": "search"},
    )
    g.add_edge("safety_exit", END)

    # retrieval and grading loop
    g.add_edge("search", "fetch")
    g.add_edge("fetch", "grade")
    g.add_edge("grade", "reflect")
    g.add_conditional_edges(
        "reflect",
        route_after_reflect,
        {"search": "search", "answer": "synthesize"},
    )

    # answer, then groundedness check, then finalize
    g.add_edge("synthesize", "verify")
    g.add_conditional_edges(
        "verify",
        route_after_verify,
        {"retry": "synthesize", "done": "finalize"},
    )
    g.add_edge("finalize", END)

    return g.compile()


# compiled app, import and .invoke
app = build_graph()
