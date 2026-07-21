# healthtech-agent

Ask a biomedical question, get an answer backed by real PubMed papers. It
searches PubMed, figures out which abstracts are actually relevant, and writes
an answer where every claim points to a paper (by PMID). LangGraph under the
hood, Claude does the thinking bits.

The whole point is grounding. It only answers from abstracts it actually pulled,
cites them, and if it finds nothing useful it just says so instead of making
stuff up.

## How it works

```mermaid
flowchart TD
    start([question]) --> plan
    plan -->|emergency / not medical / out of scope| safety_exit
    plan -->|ok, search| search
    search --> fetch --> grade --> reflect
    reflect -->|not enough, broaden query, capped| search
    reflect -->|enough| synthesize
    synthesize --> verify
    verify -->|claims not grounded, retry once| synthesize
    verify -->|grounded| finalize
    safety_exit --> done([answer])
    finalize --> done
```

- **plan**: triages the question (medical? emergency? in scope?) and builds the
  PubMed query. Bad questions get sent to safety_exit before we search anything.
- **search / fetch**: hit PubMed (NCBI E-utilities) and grab abstracts.
- **grade**: scores each abstract 0..1 for relevance, throws out the weak ones.
- **reflect**: if not much survived, it broadens the query and tries again, up
  to a cap. Otherwise it moves on.
- **synthesize**: writes the answer from the graded abstracts only, tagging each
  claim with `[PMID]`.
- **verify**: checks the claims actually trace back to a cited abstract. If not,
  it kicks it back to synthesize once.
- **finalize**: adds the disclaimer. The full source list goes to the log.

There are two model tiers so it doesn't cost a fortune: a cheap model does the
bulk grading, a stronger one handles planning, synthesis, and verify.

## In short

You give it one biomedical question. It plans a search, pulls abstracts from
PubMed, keeps the relevant ones, writes an answer from only those, and double
checks the answer before handing it back. If it can't find good evidence it
tells you that instead of guessing. Thats the whole job.

## Architecture

```mermaid
flowchart TD
    user(["CLI"]) --> app["app.py run<br/>one question in, sets up logging"]
    app --> pipeline

    subgraph pipeline ["LangGraph state machine"]
        direction LR
        plan --> search --> fetch --> grade --> reflect --> synthesize --> verify --> finalize
        plan -.-> safety_exit
    end

    plan & grade & synthesize & verify --> claude["Claude models (2 tiers)"]
    search & fetch --> pubmed[("PubMed / NCBI eutils")]
    fetch --> cache[("cache: .cache/pubmed.json")]
    app --> logs[("logs: logs/agent.log")]
```

The graph is basically the whole app. Everything else (the models, the PubMed
client, the cache, the logging) is just something a node calls into.

## The agentic loop

Its not a straight pipeline, there are two spots where it loops back on itself
and decides for itself wether to keep going.

**The search loop.** After grading, `reflect` looks at how many abstracts
actually passed. If its too few it doesn't just give up, it loosens the query
(drops the study-type filter, then widens the dates) and runs search again.
This repeats until it has enough or it hits the loop cap. The cap matters,
without it a bad question could loop forever, so its hard capped at 3 tries.

**The verify loop.** Once synthesize writes an answer, `verify` reads it back
against the same abstracts and asks "does every claim actually trace to one of
these papers". If a claim is made up or overstated it sends the answer back to
synthesize with a note saying what to fix, and synthesize tries once more. This
one is capped at a single retry, so worst case its synthesize, verify,
synthesize, verify, done.

So the agent is deciding two things on its own: is my evidence good enough, and
is my answer honest. Both loops have a hard limit so it always finishes.

## State and nodes

This is a LangGraph app, so it helps to know the two pieces.

**State.** There is one dict, `AgentState` (see `state.py`), that gets passed
through the graph. It holds the question, the plan, the PMIDs, the fetched
abstracts, the graded survivors, the loop counters, and at the end the answer
and citations. Each node reads what it needs and returns a small partial dict,
and LangGraph merges that back in. Most keys just get overwritten, except
`graded` wich uses a reducer so survivors from every search loop get added up
instead of replaced.

**Nodes.** Every node is just a plain function, `state in, partial dict out`.
Theres one file per node under `nodes/`. Some are LLM nodes (plan, grade,
synthesize, verify) and some are plain code (search, fetch, reflect,
safety_exit, finalize). The LLM nodes use structured output so we get back a
real object, not a blob of text we have to parse. Between nodes there are three
little router functions that look at `route` in the state and pick the next
edge: after plan (safety or search), after reflect (loop or answer), after
verify (retry or done).

The only nodes that touch the network are search and fetch. Everything stays in
the state dict, so you can print it at the end and see exactly what happened.

## Design decisions

The short version of why its built this way.

- **Stateless on purpose.** No conversation memory in the agent. One question,
  one answer. A bigger app can hold the history and call this per turn, wich
  keeps the agent simple to test and reason about.
- **Two model tiers.** Grading ~20 abstracts every loop is the expensive part,
  so a cheap model does that and the smarter model is saved for planning,
  writing and checking. Keeps the cost sane.
- **Deterministic tools, not tool-calling.** search and fetch are just called
  in order by the graph, the model doesnt get to decide when to hit PubMed. More
  predictable and cheaper.
- **grade and verify are seperate steps.** grade decides what evidence is worth
  using, verify checks the finished answer is honest. Splitting them means the
  thing that writes the answer isnt also the thing grading its own work.
- **Cache lives in the PubMed client, not the graph.** The nodes dont know a
  cache exists, they just call search and fetch. Makes the cache easy to swap or
  turn off, and keeps the agent stateless from the graphs point of view.
- **Safety answers are templated, no LLM.** For an emergency or out-of-scope
  question you want the exact same safe wording every time, so those are fixed
  strings, not generated. One less place for the model to say somthing weird.

## What you need

- Python 3.12 or newer
- An Anthropic API key
- Internet (PubMed is a live API)

## Install

```bash
pip install -e .
```

That pulls the deps and drops a `healthtech-agent` command on your path.

## Setup

Everything is env vars. Only the first one is required.

| Variable | Need it? | What it does |
|---|---|---|
| `ANTHROPIC_API_KEY` | Yes | Auth for the Claude models. No key, no answers. |
| `NCBI_API_KEY` | No | Bumps the PubMed rate limit from 3 to 10 req/sec. |
| `NCBI_EMAIL` | No | Contact email NCBI likes you to send. |
| `LOG_LEVEL` | No | `INFO` (default) or `DEBUG`. `-v` also gives you DEBUG. |

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

## Running it

```bash
# just ask
healthtech-agent "Does metformin reduce cardiovascular mortality in type 2 diabetes?"

# -v gives you the per-abstract scores and the reason for each
healthtech-agent -v "Are there alternatives to metformin?"

# watch the flow live instead of only in the file
healthtech-agent --log-console "..."

# put logs somewhere else
healthtech-agent --log-file /tmp/run.log "..."
```

You can also run it as a module: `python -m agent "..."`.

The answer and its sources go to stdout, logs go to the file, so piping still
gets you the useful bit:

```bash
healthtech-agent "..." > answer.txt
```

## Answer and logs

What you get on stdout is the answer with inline `[PMID]` markers and the
disclaimer, then a short `SOURCES` block, just PMID and title, one per line, for
whatever it cited. Keeps it readable. The fuller list (title, journal, year,
PubMed link) doesn't get printed, that goes to the log.

Logs land in `logs/agent.log` by default and append. Every run gets a short
`run=<id>` so you can tell runs apart in one file. INFO gives you the flow,
DEBUG adds every abstract's score and why the grader gave it.

## Caching

PubMed stuff gets cached in `.cache/pubmed.json`, so asking the same or similar
thing again doesn't hammer NCBI. Abstracts are kept forever since they don't
change. Search results expire after 5 days so new papers still show up. Delete
the file if you want to start fresh.

## Using it from code

It's stateless. One question in, one answer out, no memory of past questions.
That's on purpose so a bigger app can own the conversation and just call this
each time.

```python
from agent.app import run

result = run("Does vitamin D supplementation reduce fracture risk?")
print(result["answer"])
for c in result["citations"]:
    print(c.pmid, c.title)
```

`result` also has the intermediate state (`plan`, `graded`, `loop_count`, and so
on) if you want to see what it did.

One catch if you embed it: it won't set up logging by itself, so call
`agent.logging_config.configure_logging(...)` from your app or it stays quiet.

## Layout

```
src/agent/
  app.py            CLI entrypoint
  graph.py          the LangGraph wiring
  state.py          state plus the pydantic schemas for LLM output
  models.py         the two Claude tiers
  cache.py          PubMed cache
  logging_config.py logging setup
  nodes/            one file per node
  tools/pubmed.py   the NCBI client
  prompts/          system prompts for the LLM nodes
```
