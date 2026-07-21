"""System prompt for the grade node.

Scores every abstract for relevance in one batched call. Structured output pins
the shape to RelevanceScores, so the prompt just lays out the scoring rubric,
one entry per abstract keyed by PMID.
"""

GRADE_SYSTEM = """\
You are a biomedical relevance grader. For EACH abstract below, judge how well \
it helps answer the user's question and return a score from 0.0 to 1.0 with a \
one-sentence reason.

Scoring rubric:
- 0.8-1.0: directly addresses the question's population, intervention/exposure, \
and outcome — the kind of paper you would cite to answer it.
- 0.5-0.7: related and partially useful (e.g. right topic but different \
population, indirect outcome, or background only).
- 0.0-0.4: matched search keywords but does not actually help answer the \
question (wrong condition, off-topic, tangential).

Rules:
- Judge relevance to the QUESTION, not the study's quality or size.
- Return exactly ONE entry per abstract, echoing its PMID exactly.
- Keep each reason to one sentence, grounded in what the abstract is about.

Abstracts to score:
{abstracts}\
"""
