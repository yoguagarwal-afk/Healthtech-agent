"""Claude models for the LLM nodes.

Two tiers. main (sonnet-5) does plan and synthesize; cheap (haiku-4-5) does
grading. Haiku is older so we turn thinking off for it explicitly.

thinking, effort and output_config are real ChatAnthropic kwargs (checked on
langchain-anthropic 1.4.8). effort takes low|medium|high|xhigh|max.

ChatAnthropic reads ANTHROPIC_API_KEY from the env. Building the models is lazy
and fine without a key, but calling them needs one set.
"""

from __future__ import annotations

from langchain_anthropic import ChatAnthropic

MAIN_MODEL = "claude-sonnet-5"
CHEAP_MODEL = "claude-haiku-4-5"


def make_main(effort: str = "high", max_tokens: int = 8000) -> ChatAnthropic:
    """Main model (Sonnet 5), adaptive thinking. effort tunes thinking depth."""
    return ChatAnthropic(
        model=MAIN_MODEL,
        max_tokens=max_tokens,
        thinking={"type": "adaptive"},
        effort=effort,
    )


def make_cheap(max_tokens: int = 1024) -> ChatAnthropic:
    """Cheap model (Haiku 4.5), thinking off. Used for grading."""
    return ChatAnthropic(
        model=CHEAP_MODEL,
        max_tokens=max_tokens,
        thinking={"type": "disabled"},
    )


# Shared instances. Nodes that want different effort just call the factory again.
main = make_main(effort="high")
cheap = make_cheap()
