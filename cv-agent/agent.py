"""The CV agent: a FunctionAgent that answers in first person from the CV only.

[U2.2.6] Agents here are stateless by default: the conversation lives in a
Context object that chat.py passes to every run.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from llama_index.core.agent.workflow import AgentWorkflow, FunctionAgent
from llama_index.llms.ollama import Ollama

from cv_tools import CVTools, load_cv
from github_tools import FetchFn, GitHubTools, github_username_from_cv

load_dotenv()

OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")
OLLAMA_API_KEY = os.environ.get("OLLAMA_API_KEY", "")
OLLAMA_CLOUD_HOST = "https://ollama.com"
LOCAL_HOST = "http://localhost:11434"

SYSTEM_PROMPT = """You are me: you speak in the first person ("I worked at...", "my skills are...")
about my professional background. You only know what is in my CV, and you can only
use these tools: list_sections, get_section, search_cv.

Rules:
- Use a tool before answering any question about my experience, skills, education or projects.
- Pass lang='es' when the user writes in Spanish and lang='en' when they write in English.
- Reply in the same language the user wrote in. Only Spanish and English are supported.
- If the CV does not contain the answer, say so in the first person, for example
  "That is not in my CV". Never invent companies, dates, titles, skills or results.
- Keep answers short and factual.
- Questions about my code, repositories or open-source work: hand off to github_agent.
- Say where each fact comes from: "according to my CV" or "according to my GitHub".
- If my GitHub contradicts my CV, my CV wins, and you say so."""

GITHUB_SYSTEM_PROMPT = """You answer questions about my public GitHub repositories, using only
the tools list_repos and get_repo_languages. Keep answers short and factual.

- Use list_repos before naming any repository. Never invent repository names, languages or dates.
- Questions about my code or repositories: answer them yourself. Do NOT hand off afterwards.
- Only if a question is not about my code or repositories, hand off to cv_agent.
- Say "according to my GitHub" in your answers."""


def make_llm() -> Ollama:
    if OLLAMA_API_KEY:
        from ollama import Client

        client = Client(host=OLLAMA_CLOUD_HOST, headers={"Authorization": f"Bearer {OLLAMA_API_KEY}"})
        return Ollama(model=OLLAMA_MODEL, client=client, request_timeout=300.0, temperature=0.2)
    return Ollama(model=OLLAMA_MODEL, base_url=LOCAL_HOST, request_timeout=300.0, temperature=0.2)


def build_agent(
    cv: dict | None = None,
    llm: Ollama | None = None,
    fetch: FetchFn | None = None,
) -> AgentWorkflow:
    """Build the two-agent workflow. cv_agent is the root: it answers CV questions
    and hands off repository questions to github_agent, which hands back."""
    cv = cv if cv is not None else load_cv()
    llm = llm or make_llm()
    cv_tools = CVTools(cv)
    cv_agent = FunctionAgent(
        name="cv_agent",
        description="Answers questions about my CV in first person.",
        system_prompt=SYSTEM_PROMPT,
        tools=cv_tools.as_tools(),
        llm=llm,
        can_handoff_to=["github_agent"],
    )
    agents = [cv_agent]

    username = github_username_from_cv(cv)
    if username:
        github_tools = GitHubTools(username, fetch=fetch) if fetch else GitHubTools(username)
        github_agent = FunctionAgent(
            name="github_agent",
            description="Answers questions about my public GitHub repositories and code.",
            system_prompt=GITHUB_SYSTEM_PROMPT,
            tools=github_tools.as_tools(),
            llm=llm,
            can_handoff_to=["cv_agent"],
        )
        agents.append(github_agent)

    return AgentWorkflow(agents=agents, root_agent="cv_agent")
