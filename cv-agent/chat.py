"""Chat with the CV agent in the terminal. The conversation is kept in a Context.

    python chat.py
"""

from __future__ import annotations

import asyncio
import warnings

from llama_index.core.workflow import Context

from agent import build_agent
from cv_tools import load_cv

# LlamaIndex warns when it serializes the Context and skips the internal "memory" key.
# We never save the Context to disk, so this warning is expected noise here.
warnings.filterwarnings("ignore", message="Skipping serialization of known unserializable key")

SUGGESTIONS = [
    "What is your most recent experience?",
    "Which technologies do you know best?",
    "What projects have you built?",
    "What is your current role?",
    "Do you have experience with Kubernetes?",
]


def banner(cv: dict) -> str:
    basics = cv.get("basics", {})
    name = basics.get("name") or cv.get("name", "")
    email = basics.get("email", "")
    lines = [f"CV Agent — {name}"]
    if email:
        lines.append(f"Email: {email}")
    lines.append("Ask me about my CV (in English or Spanish). Type 'exit' to quit.")
    lines.append("Examples:")
    lines += [f"  - {question}" for question in SUGGESTIONS]
    return "\n".join(lines)


async def chat() -> None:
    cv = load_cv()
    agent = build_agent(cv=cv)
    ctx = Context(agent)
    print(banner(cv) + "\n")
    while True:
        try:
            question = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break
        response = await agent.run(user_msg=question, ctx=ctx)
        print(f"Agent> {response}\n")


if __name__ == "__main__":
    asyncio.run(chat())
