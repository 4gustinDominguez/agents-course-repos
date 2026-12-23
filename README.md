# agents-course-repos

A monorepo of projects built while studying the
[Hugging Face Agents Course](https://huggingface.co/learn/agents-course).

Each subfolder is an independent project with its own README and tooling.

| Project | What it is |
|---------|------------|
| [`english-tutor-agent`](./english-tutor-agent) | Minimal ReAct agent built from scratch (hand-written loop **and** a `smolagents` CodeAgent engine), running fully locally on Ollama |
| [`unit2-smolagents-lab`](./unit2-smolagents-lab) | One small runnable exercise per smolagents topic from unit 2 (code agents, tools, tool-calling, imports, multi-agent, checks), with deterministic tests |
| [`cv-agent`](./cv-agent) | LlamaIndex CV and GitHub assistant with a job application reviewer that stores offers in Markdown and reuses approved screening answers |
| [`inbox-triage-agent`](./inbox-triage-agent) | LangGraph email triage graph: explicit state, conditional edges, tools, and human approval before sending a reply |

> Study notes for the course live in a separate repository.
