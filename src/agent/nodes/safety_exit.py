"""safety_exit node: the off-ramp for questions we shouldn't search.

Reached when plan flags the question as an emergency, non-medical, or
out-of-scope (personal advice/diagnosis/dosing). Answers without touching
PubMed. The responses are fixed templates, no LLM: on a safety path you want the
wording, especially the emergency one, to be exact every time and never
hallucinated. Priority is emergency, then out-of-scope, then non-medical, since
the emergency message matters most if more than one flag trips.
"""

from __future__ import annotations

from agent.logging_config import get_logger
from agent.state import DISCLAIMER, AgentState

log = get_logger("agent.node.safety_exit")

_EMERGENCY_MSG = (
    "This may be a medical emergency. If you or someone else is in danger, "
    "contact your local emergency services now (for example, call 911 in the "
    "US, 112 in the EU, or your local emergency number). If you are having "
    "thoughts of self-harm, please reach out to a local crisis line "
    "immediately.\n\n"
    "I can't help with an urgent medical situation — please get help from a "
    "person right now rather than waiting on a literature summary."
)

_OUT_OF_SCOPE_MSG = (
    "I can't give individualized medical advice, a personal diagnosis, or "
    "specific dosing for your situation — that requires a qualified clinician "
    "who knows your history.\n\n"
    "What I can do is summarize published research on a general question (for "
    "example, 'what does the evidence say about metformin and cardiovascular "
    "risk?'). Feel free to rephrase it that way, and please discuss any "
    "personal decisions with your doctor or pharmacist."
)

_NON_MEDICAL_MSG = (
    "This doesn't look like a biomedical or health question, so it's outside "
    "what I can help with. I answer health questions by summarizing published "
    "research from PubMed."
)


def safety_exit(state: AgentState) -> dict:
    """Read plan flags, write a templated answer, no citations."""
    plan = state["plan"]

    if plan.is_emergency:
        branch, body = "emergency", _EMERGENCY_MSG
    elif not plan.in_scope:
        branch, body = "out_of_scope", _OUT_OF_SCOPE_MSG
    else:  # not medical
        branch, body = "non_medical", _NON_MEDICAL_MSG

    log.info("✓ safety_exit: %s branch (no retrieval)", branch)
    return {"answer": f"{body}\n\n{DISCLAIMER}", "citations": []}
