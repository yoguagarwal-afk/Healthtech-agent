"""verify node: groundedness check on the drafted answer. Main LLM.

Runs between synthesize and finalize. Checks that every claim traces to a cited
abstract we actually have. Grounded, route "done". Not grounded with a retry
left, route "retry" (back to synthesize with feedback). Out of retries, force
"done" so the loop can't run forever, same idea as reflect's MAX_LOOPS.
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from agent.logging_config import get_logger
from agent.models import make_main
from agent.nodes.synthesize import _format_evidence, _MAX_ABSTRACTS
from agent.prompts import VERIFY_SYSTEM
from agent.state import AgentState, VerificationResult

log = get_logger("agent.node.verify")

# one retry: synthesize, verify, synthesize, verify (forced done)
MAX_VERIFY_ATTEMPTS = 2

_verifier = make_main(effort="medium").with_structured_output(
    VerificationResult, method="json_schema"
)


def verify(state: AgentState) -> dict:
    """Read answer + graded, set route (retry|done) and feedback."""
    attempts = state.get("verify_attempts", 0) + 1
    graded = sorted(
        state.get("graded", []), key=lambda ev: ev["score"], reverse=True
    )[:_MAX_ABSTRACTS]

    # nothing to check: synthesize already gave the honest no-evidence answer
    if not graded:
        log.info("✓ verify: no evidence to check → done")
        return {"route": "done", "verify_attempts": attempts}

    result: VerificationResult = _verifier.invoke(
        [
            SystemMessage(content=VERIFY_SYSTEM.format(evidence=_format_evidence(graded))),
            HumanMessage(content=state.get("answer", "")),
        ]
    )

    if result.is_grounded:
        log.info("✓ verify: grounded (attempt %d) → done", attempts)
        return {"route": "done", "verify_attempts": attempts}

    log.warning(
        "  verify: NOT grounded (attempt %d/%d); %d unsupported claim(s): %s",
        attempts,
        MAX_VERIFY_ATTEMPTS,
        len(result.unsupported_claims),
        result.unsupported_claims,
    )

    if attempts >= MAX_VERIFY_ATTEMPTS:
        # out of retries, take the current answer rather than loop forever
        log.warning("✓ verify: retry cap reached → done (accepting current answer)")
        return {"route": "done", "verify_attempts": attempts}

    log.info("↻ verify: → synthesize (retry with feedback)")
    return {
        "route": "retry",
        "verify_attempts": attempts,
        "verify_feedback": result.feedback,
    }


def route_after_verify(state: AgentState) -> str:
    """Edge selector: 'retry' back to synthesize, else 'done'."""
    return "retry" if state.get("route") == "retry" else "done"
