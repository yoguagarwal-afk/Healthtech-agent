"""CLI: run one question through the agent and print the answer.

Usage:
    healthtech-agent "does metformin reduce cardiovascular mortality?"
    healthtech-agent -v "..."                 # DEBUG, full per-abstract detail
    healthtech-agent --log-console "..."       # also stream logs to stderr
    healthtech-agent --log-file run.log "..."  # logs somewhere else
    python -m agent "..."

Logs go to a file (default logs/agent.log), not the console, so stdout is just
the answer. Add --log-console to watch live. -v or LOG_LEVEL=DEBUG for detail.

Needs ANTHROPIC_API_KEY for the LLM nodes. NCBI_API_KEY / NCBI_EMAIL are
optional and just raise the PubMed rate limit.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from agent.graph import app
from agent.logging_config import configure_logging, get_logger, new_run_id

log = get_logger("agent.run")


def run(question: str) -> dict:
    """Run the graph on one question, return the final state.

    Logs a start/done banner with timing so a run is easy to spot in the file.
    The caller configures logging first; without that the NullHandler keeps it
    quiet.
    """
    rid = new_run_id()
    log.info("═══ run start ═══ question=%r", question)
    started = time.monotonic()
    try:
        result = app.invoke({"question": question, "context": {}})
    except Exception:
        log.exception("═══ run FAILED ═══ (%.1fs)", time.monotonic() - started)
        raise
    log.info(
        "═══ run done ═══ (%.1fs) answer=%d chars, %d citation(s), loops=%d",
        time.monotonic() - started,
        len(result.get("answer", "")),
        len(result.get("citations", [])),
        result.get("loop_count", 0),
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(prog="healthtech-agent")
    parser.add_argument("question", nargs="*", help="the clinical question to answer")
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="DEBUG logging (full artifacts)"
    )
    parser.add_argument(
        "--log-file", help="log-file path (default: logs/agent.log)"
    )
    parser.add_argument(
        "--log-console",
        action="store_true",
        help="also stream logs to stderr (default: file only)",
    )
    args = parser.parse_args()

    question = " ".join(args.question).strip()
    if not question:
        parser.error('a question is required, e.g. healthtech-agent "..."')

    level = "DEBUG" if args.verbose else os.environ.get("LOG_LEVEL", "INFO")
    log_path = configure_logging(
        level=level, log_file=args.log_file, console=args.log_console
    )
    if not args.log_console:
        # point the user at the log file (this print is UI, not a log line)
        print(f"[logging to {log_path}]", file=sys.stderr)

    result = run(question)

    # answer, then a compact source list (just PMID + title). the full list with
    # URLs is in the log, and result["citations"] has the structured version.
    print("\n=== ANSWER ===\n")
    print(result.get("answer", "(no answer produced)"))

    citations = result.get("citations", [])
    if citations:
        print("\n=== SOURCES ===\n")
        for c in citations:
            print(f"[{c.pmid}] {c.title}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
