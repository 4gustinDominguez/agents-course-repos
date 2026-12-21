# inbox-triage-agent

A LangGraph practice project from unit 2.3 of the Hugging Face Agents Course. It triages
emails for a small (fictional) online shop: it classifies each one, looks up the customer
and order with tools, drafts a reply, and asks a human before "sending" it.

## The graph

```
START -> load -> classify --spam--> discard -> END
                         \--legitimate--> assistant <-> tools
                                          assistant --no more tool calls--> draft
                                          draft -> approve --yes--> send -> END
                                                           \--no--> reject -> END
```

| Piece | What it does | Concept from the course |
|---|---|---|
| `TriageState` | Email, spam flag, messages, draft, decision, outcome | State (`TypedDict`), `add_messages` |
| `classify` | Model answers JSON: spam or not | Nodes and conditional edges |
| `assistant` + `tools` | ReAct loop over `lookup_customer`, `lookup_order`, `refund_amount` | `ToolNode`, `tools_condition` |
| `approve` | `interrupt()` pauses the graph until a human answers | Human-in-the-loop |
| checkpointer | `InMemorySaver` keeps the paused run, resumed with `Command(resume=...)` | Persistence |

`data.json` holds fictional customers, orders and sample emails. Nothing is really sent:
`send` only records the outcome.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
cp .env.example .env   # already present locally; fill in what you need
```

The model defaults to `qwen2.5:7b` on the local Ollama server. Set `OLLAMA_API_KEY` to use
Ollama Cloud with the same `OLLAMA_MODEL` name.

## Run

```bash
.venv/bin/python cli.py                 # pick a sample email or write your own
.venv/bin/python cli.py --show-graph    # print the graph as Mermaid text
.venv/bin/pytest -q                     # offline tests, no model needed
```

`--show-graph` prints Mermaid source, not an image. To view the diagram, copy the output
into <https://mermaid.live>.

## Langfuse (optional)

Put `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in `.env` (and `LANGFUSE_HOST` if you
use the US region). When both keys are set, `cli.py` passes a Langfuse `CallbackHandler`
in the run config, and every run appears as a trace. Without keys, the project runs unchanged.

## Limits

- The classifier parses JSON from a small model. If parsing fails, the email goes to a
  human instead of being discarded.
- The tools read a local JSON file, and the refund rule is a simple status check.
- The "send" step is simulated.

What I learned while building it is in [LEARNINGS.md](LEARNINGS.md).
