# English Tutor Agent 🎓

A **minimal ReAct agent built from scratch** — and the same tutor again on top of
`smolagents` — created while studying **Unit 1 of the
[Hugging Face Agents Course](https://huggingface.co/learn/agents-course)**.

It is a small English tutor that runs fully **locally** on [Ollama](https://ollama.com):
it reasons about what to do, calls real tools (a dictionary, a persistent vocabulary
notebook) and wraps up with a grounded answer. Two interchangeable engines:

```bash
english-tutor "What does 'ephemeral' mean?"            # loop: hand-written cycle + REPL
english-tutor --engine smol "What does 'ephemeral' mean?"  # smolagents CodeAgent (single-shot)
```

````text
[agent] step 1 · generated:
Question: What does 'ephemeral' mean?

Thought: I will look up the definition of 'ephemeral' in the dictionary.

Action:
```json
{"action": "lookup_word", "action_input": {"word": "ephemeral"}}
```
[agent] → Action: lookup_word({'word': 'ephemeral'})
← Observation: ephemeral
Pronunciation: /əˈfɛ.mə.ɹəl/
(noun) Something which lasts for a short period of time.
(adjective) Lasting for a short period of time.
[agent] step 2 · generated:
Final Answer: Ephemeral refers to something or someone that is lasting for a short
period of time. For example: "the firefly's glow was ephemeral"...
[agent] ✓ done
````

*The cycle trace goes to stderr, so stdout stays clean for piping. Sample verbatim
from a real run (final answer shortened for brevity).*

## Why this repo exists

Before reaching for `smolagents`, LangChain or any framework, it's worth building
the machine once by hand: this repo implements the full **Thought → Action → Observation
cycle**, the **tool system** and the **chat-message plumbing** that every agent library
abstracts away — and then does the *same tutor* on `smolagents`, so you can see
exactly what is concept and what is framework.

## Two engines

| | `--engine loop` (default) | `--engine smol` |
|---|---|---|
| Implementation | Hand-written ReAct cycle (`agent.py`) | `smolagents.CodeAgent` (`smol_engine.py`) |
| Action format | JSON blob, parsed by our tolerant parser | Executed Python code |
| Stop & parse | Ours: `stop=["Observation:"]` + `parser.py` | Built into the framework |
| System prompt | `prompt.py` (persona + policy + format) | Framework templates + our persona/policy on top |
| Conversation | Interactive REPL (full history resent) | Single-shot (framework is task-oriented) |
| Shared | Tool logic (`registry`), policy guards (`policy.py`), Ollama backend, prompt blocks | |

The smolagents engine reuses the same `InferenceClient` pointed at local Ollama —
**no HF credits involved** (the framework's own client builder is bypassed because
huggingface_hub ≥ 2 rejects `model` + `base_url` together).

## How it works

```text
┌─────────────────────────────────────────────────────────────┐
│  while not done and steps < max_steps:                     │
│                                                             │
│   LLM ──generates──▶ Thought + Action (JSON blob)           │
│    ▲                        │                               │
│    │                        ▼                               │
│    │                 stop before "Observation:"             │
│    │                        │                               │
│    │                 agent executes the tool                │
│    │                        │                               │
│    └──── Observation ◀──────┘   (REAL result, never faked)  │
│                                                             │
│   LLM ──▶ "Final Answer: ..."  ──▶ done                     │
└─────────────────────────────────────────────────────────────┘
```

The trick that makes it honest: generation is stopped right before any
`Observation:` token, so **the model can never hallucinate a tool result** — the agent
runs the tool and feeds back the real output.

## Course → Code

Code comments are tagged `[U1.x]` (short, in English) so you can grep where each
course section lives in the implementation:

```bash
grep -rn --include='*.py' "\[U1\." src/    # 24 markers, all eight sections covered
```

| Tag | Course section | Where |
|-----|----------------|-------|
| `[U1.1]` | What are LLMs? | `llm.py` (local vs API inference), `agent.py` (context-length guard) |
| `[U1.2]` | Messages and Special Tokens | `prompt.py` (system message = behavior), `agent.py` & `cli.py` (no memory: full history resent every call) |
| `[U1.3]` | What are Tools? | `tool.py` (Tool anatomy + `@tool` introspection), `prompt.py` (specs injected in the system prompt) |
| `[U1.4]` | Thought-Action-Observation Cycle | `agent.py` (the `while` loop, stop trick), `dictionary.py` (errors travel back as observations) |
| `[U1.5]` | Thoughts / ReAct | `agent.py` (ReAct vs CoT), `parser.py` (reasoning text vs actionable JSON) |
| `[U1.6]` | Actions / Stop & Parse | `agent.py` (halt after the action), `parser.py` (the external parser), `prompt.py` (`OBSERVATION_STOP`) |
| `[U1.7]` | Observations | `agent.py` (append result = memory update, errors as System Feedback), `dictionary.py` |
| `[U1.8]` | Dummy Agent Library | `agent.py` (system prompt + loop + tools, no framework), `prompt.py` (append-to-system-prompt core), `smol_engine.py` (the contrast) |

## Staying on topic: prompt + guards

A 3B model does **not** reliably follow tool policy from text alone — it saved grammar
lessons to the notebook and looked up verb tenses in a word dictionary. The fix works
on three levels:

1. **Prompt**: `TOOL_POLICY` (when to use / NOT use each tool), `ANSWER_QUALITY`
   (answer structure) and `EXAMPLES` (few-shot anchors — small models follow
   examples far better than rules).
2. **Code guards** (`policy.py`, shared by both engines): side effects
   (`save_word`) require an explicit request, `lookup_word` accepts single words
   only — refusals come back as observations, so the cycle self-corrects.
3. **Completeness nudge** (loop engine): an explicit "save it" request is not
   accepted until `save_word` actually ran.

All of it is verified by a reusable check (5 scenarios, both engines):

```bash
python scripts/check_behavior.py --engine loop   # PASS — 5/5 scenarios
python scripts/check_behavior.py --engine smol   # PASS — 4/4 (multi-turn: loop only)
```

## Tools

| Tool | What it does |
|------|--------------|
| `lookup_word` | Real dictionary lookups via [dictionaryapi.dev](https://dictionaryapi.dev/) (free, no API key) |
| `save_word` | Persists words/definitions to `vocabulary.json` in the working directory |
| `list_words` | Reads the notebook back |

## Getting started

**Prerequisites:** Python ≥ 3.10 and [Ollama](https://ollama.com/download) running locally.

```bash
ollama pull llama3.2        # 3B — default model, runs fine on CPU

# This project lives in the agents-course-repos monorepo:
git clone https://github.com/4gustinDominguez/agents-course-repos.git
cd agents-course-repos/english-tutor-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -e .                # loop engine
pip install -e '.[smolagents]'  # + smolagents engine (optional extra)

english-tutor                                   # interactive REPL
english-tutor "Define 'serendipity' and save it to my notebook."
english-tutor --engine smol "What does 'ephemeral' mean?"
python -m tutor_agent --model qwen2.5:7b "..."   # alternative backend model
```

Useful flags: `--engine loop|smol`, `--max-steps N` (default 8), `-q/--quiet`
(hide the cycle trace).

## Project layout

```text
src/tutor_agent/
├── llm.py         # LLM backends (swappable behind a Protocol)
├── tool.py        # Tool + @tool decorator + registry (introspection)
├── policy.py      # Machine-checkable tool policy, shared by both engines
├── prompt.py      # Persona + policy + quality + format (system prompt builder)
├── parser.py      # Tolerant parsing: JSON blob / function-call syntax / answers
├── agent.py       # The hand-written ReAct loop (+ guards & nudges)
├── smol_engine.py # smolagents CodeAgent engine (same tools & policy)
├── cli.py         # REPL / single-shot CLI with --engine flag
└── tools/         # Builtins: dictionary, vocabulary
scripts/
└── check_behavior.py   # 5-scenario behavior check for both engines
```

## Extending it

- **New tool** → drop a module in `tools/` with `@tool` functions; the spec is
  injected into the prompt automatically (and expose an smolagents face in
  `smol_engine._build_tools` for the second engine).
- **New backend** → implement the `LLMClient` protocol (`chat(messages, stop, max_tokens)`)
  and pass it to `Agent(llm=...)`. Ollama today; Hugging Face Inference Providers,
  OpenRouter, etc. later.
- **Roadmap:** CI on top of `scripts/check_behavior.py`, per-cycle trace files,
  more tools — and new `[U2.x]` tags as Unit 2 of the course is studied (the tag
  scheme grows with it).

### A note on small models

The default `llama3.2` (3B) occasionally drifts: it answers in plain prose instead
of the required format, forgets the second intent of "look up AND save", or reaches
for a tool that policy forbids. The agent detects format drift and nudges it back;
policy violations are blocked by guards (`policy.py`) or nudged before the Final
Answer. Sampling runs at `temperature=0.2` for deterministic tool decisions. For
stricter formatting at the cost of CPU speed, try `--model qwen2.5:7b`.

## License

[MIT](LICENSE)
