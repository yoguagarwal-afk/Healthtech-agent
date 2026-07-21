"""Prompt templates for the agent's LLM nodes."""

from agent.prompts.grade import GRADE_SYSTEM
from agent.prompts.plan import PLAN_SYSTEM
from agent.prompts.synthesize import SYNTHESIZE_SYSTEM
from agent.prompts.verify import VERIFY_SYSTEM

__all__ = ["PLAN_SYSTEM", "GRADE_SYSTEM", "SYNTHESIZE_SYSTEM", "VERIFY_SYSTEM"]
