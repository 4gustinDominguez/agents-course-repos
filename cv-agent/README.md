# CV agent

A practice project from unit 2.2 (LlamaIndex). An agent that answers questions about
my CV **in first person**, using only the data in a JSON file. Spanish and English only.

Part of the [agents-course-repos](../) monorepo.

## How it works

| Piece | File | Course topic |
|---|---|---|
| CV data (bilingual JSON) | `cv.example.json` (tracked), `cv.json` (yours, local) | Loading |
| Read-only CV tools: `list_sections`, `get_section`, `search_cv` | `cv_tools.py` | FunctionTool |
| Read-only GitHub tools: `list_repos`, `get_repo_languages` | `github_tools.py` | FunctionTool |
| `cv_agent` (root, first person) and `github_agent` (repos), with handoff both ways | `agent.py` | AgentWorkflow, multi-agent |
| Conversation kept in a `Context` | `chat.py` | Context |

The CV tools take `lang` (`es` or `en`) so the answer matches the language of the question.
There are no embeddings or vector database: a CV is small enough for keyword search.

The GitHub username comes from the `github` profile in the CV, not from the code.
Only public data is read, and the CV wins if GitHub contradicts it. Each answer says
where a fact comes from ("according to my CV" or "according to my GitHub").

What I learned while building it, with the mistakes behind each part, is in
[LEARNINGS.md](LEARNINGS.md).

## Setup

Requires [Ollama](https://ollama.com) (local, or Ollama Cloud with an API key).

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env        # set OLLAMA_MODEL and, for cloud, OLLAMA_API_KEY
cp cv.example.json cv.json  # then replace the example data with your own CV
```

`cv.json` and `.env` are gitignored. Keep the real CV out of the repo.

## Run

```bash
pytest -q          # deterministic checks, no model needed
python chat.py     # chat with the agent
```

## Limits

- The agent only knows what is in `cv.json`. If something is missing, it should say so.
- Small local models may still invent details. The checks cover the tools, not the model's answers.


## AI Engineering Skills

Use the available project skills when relevant:

- `hf-cli`: Hugging Face model discovery and management.
- `hf-mem`: Model memory requirements and local inference.
- `huggingface-datasets`: Dataset discovery and management.

Load the relevant skill before performing related tasks.
