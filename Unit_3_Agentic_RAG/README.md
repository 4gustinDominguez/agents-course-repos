---
title: Agentic RAG
emoji: 🌖
colorFrom: pink
colorTo: pink
sdk: gradio
sdk_version: 5.29.1
app_file: app.py
pinned: false
license: apache-2.0
---

# Agentic RAG — Unit 3 example

This example builds Alfred, an agent for a fictional gala. It can retrieve guest
information with BM25 and use web search, a sample weather tool, and Hugging Face
Hub model statistics.

## Run locally with Ollama

When `OLLAMA_API_KEY` is set, the app uses Ollama Cloud with `gemma4:31b-cloud` and
falls back to local `qwen2.5:7b` if a cloud request fails. With no key, it uses the
local model directly. It does not call Hugging Face Inference. Install Ollama, make
sure its server is running, and have the local fallback model available:

```bash
ollama pull qwen2.5:7b
ollama pull mxbai-embed-large
cp .env.example .env
uv python install 3.12
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python app.py
```

Add your Ollama Cloud key to `OLLAMA_API_KEY` in `.env`. The `.env` file is ignored
by Git. To use a different cloud model, change `OLLAMA_MODEL`; to choose another
local fallback, change `OLLAMA_LOCAL_MODEL`.

**Use Python 3.12, not 3.14.** The pinned `smolagents`/Gradio dependencies can make
`pydantic-core` try to compile from source on Python 3.14, where this dependency set
does not build successfully. `uv pip install --python ...` also avoids relying on `pip`
being preinstalled in the virtual environment.

If you already created `.venv` with the wrong Python version, verify it first with
`.venv/bin/python --version`. Recreate only that virtual environment with
`uv venv --clear --python 3.12 .venv`, then rerun the `uv pip install` command above.
This does not remove project source files.

Open the local URL printed by Gradio. The app explicitly disables public sharing.
On the first run, `datasets` downloads the small, public
`agents-course/unit3-invitees` dataset from the Hugging Face Hub.

## Retrieval, web search, and memory

- Guest lookup uses a **hybrid retriever**: BM25 finds exact terms, while the local
  `mxbai-embed-large` model finds semantically related descriptions. Reciprocal Rank
  Fusion combines both indexes; no vector database or extra Python ML packages are
  needed. If Ollama embeddings are unavailable, guest lookup falls back to BM25.
- Both indexes use the same official course guest dataset. Each result names that
  source. For a guest not in the roster, Alfred can use Wikipedia for biographical
  background and DuckDuckGo for recent information. It must cite external URLs and
  keep them separate from roster facts; search results still need to be checked.

### Try conversation memory

Each Gradio chat session gets its own Alfred. Following the Unit 3 example,
Gradio runs subsequent turns with `reset=False` so the agent can use earlier
messages and tool results from that chat. Memory is kept in RAM and is not
shared with a new chat session or saved across app restarts.

1. Ask `Tell me about Lady Ada Lovelace.`
2. In the same chat, ask `What could I discuss with her?` without repeating her name.
3. Open a private browser window and ask only the second question. That session
   has no earlier message about Ada.

To run entirely locally, leave `OLLAMA_API_KEY` empty. `OLLAMA_LOCAL_BASE_URL` and
`OLLAMA_CLOUD_BASE_URL` can point to alternate OpenAI-compatible endpoints. For example:

```bash
OLLAMA_API_KEY= OLLAMA_LOCAL_MODEL=llama3.2 .venv/bin/python app.py
```

## Example questions

- `Tell me about Lady Ada Lovelace.`
- `Is Barack Obama in the guest roster? If not, give me a short biography and cite the source.`
- `Find a recent news item about Dr. Nikola Tesla; only answer if the web result is relevant.`
- `What is the weather like in Paris?`
- `What is Facebook's most downloaded model on the Hugging Face Hub?`
- `Help me prepare to talk with Dr. Nikola Tesla about wireless energy.`

## Limitations

- The weather tool returns randomly selected **sample data**, not a real forecast.
- Web search and Hub statistics need internet access; Hub download counts change.
- The agent executes generated Python code to call tools. Review the code and tool
  permissions before adapting this example for real data or deployment.
