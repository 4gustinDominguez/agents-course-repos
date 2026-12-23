# CV agent

A practice project from unit 2.2 (LlamaIndex). An agent that answers questions about
my CV **in first person**, using only the data in a JSON file. Spanish and English only.

Part of the [agents-course-repos](../) monorepo.

## How it works

| Piece                                                                              | File                                                  | Course topic               |
| ---------------------------------------------------------------------------------- | ----------------------------------------------------- | -------------------------- |
| CV data (bilingual JSON)                                                           | `cv.example.json` (tracked), `cv.json` (yours, local) | Loading                    |
| Read-only CV tools: `list_sections`, `get_section`, `search_cv`                    | `cv_tools.py`                                         | FunctionTool               |
| Read-only GitHub tools: `list_repos`, `get_repo_languages`                         | `github_tools.py`                                     | FunctionTool               |
| `cv_agent` (root, first person) and `github_agent` (repos), with handoff both ways | `agent.py`                                            | AgentWorkflow, multi-agent |
| Conversation kept in a `Context`                                                   | `chat.py`                                             | Context                    |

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

## Review a job application

```bash
# Paste an offer, then type .end on a line by itself.
python applications.py acme/backend-developer --lang es

# Copy an offer from a file instead.
python applications.py acme/data-engineer --file ~/Downloads/offer.txt
```

Paths are relative to `offers/`. You can create the company or role folder yourself
and put `oferta.md` there, or let the command create it. Run the same command again
to reopen it. Use a separate role folder for each offer from the same company.
The fit review appears in the terminal.

The reviewer suggests screening questions found in the offer. Confirm the real
ones or paste additional questions, one per line. If there are questions, it
saves them to `preguntas.md` next to `oferta.md`. Drafts can be edited, approved or
skipped. Only approved answers are retrieved as reference for other applications.
Both files are editable. Keep the `>` markers when editing questions or answers:

```markdown
# Screening questions

## Question

> Tell us about a project you built.

### Approved answer

> I built a fictional library inventory tool.
```

`offers/` is gitignored. With `OLLAMA_API_KEY` set, the reviewer uses `OLLAMA_MODEL`
on Ollama Cloud, just like the CV chat. Without a key, it uses the local server
(`OLLAMA_LOCAL_MODEL`, default `qwen2.5:7b`). Pass `--model qwen2.5:7b` to force
local inference. In cloud mode, the offer and any CV details or approved answers
used for the review can be sent to Ollama Cloud.

The reviewer uses `cv.json` unless you pass `--example-cv`. To try the workflow with fictional data, use a
command such as `python applications.py demo/backend --example-cv`. It stores the
demo under `offers/.examples/`, separate from real answer history.

Approved answers are examples retrieved at inference time. The reviewer does not
train the model or a LoRA adapter.

## Limits

- The agent only knows what is in `cv.json`. If something is missing, it should say so.
- Small local models may still invent details. The checks cover the tools, not the model's answers.

## AI Engineering Skills

Use the available project skills when relevant:

- `hf-cli`: Hugging Face model discovery and management.
- `hf-mem`: Model memory requirements and local inference.
- `huggingface-datasets`: Dataset discovery and management.

Load the relevant skill before performing related tasks.
