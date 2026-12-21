"""Terminal runner for the inbox triage graph.

Pick a sample email from data.json or write your own. When the graph asks for approval,
answer y or n: the graph resumes from its checkpoint with Command(resume=...).

Run with --show-graph to print the graph as Mermaid text instead.
"""

import os
import sys
import uuid

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langgraph.types import Command

from graph import build_graph, load_data

load_dotenv()

OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
OLLAMA_API_KEY = os.environ.get("OLLAMA_API_KEY", "")
OLLAMA_CLOUD_HOST = "https://ollama.com"
LOCAL_HOST = "http://localhost:11434"


def make_llm() -> ChatOllama:
    if OLLAMA_API_KEY:
        headers = {"Authorization": f"Bearer {OLLAMA_API_KEY}"}
        return ChatOllama(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_CLOUD_HOST,
            temperature=0,
            client_kwargs={"headers": headers},
        )
    return ChatOllama(model=OLLAMA_MODEL, base_url=LOCAL_HOST, temperature=0)


def langfuse_callbacks() -> list:
    if not (os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")):
        return []
    from langfuse.langchain import CallbackHandler

    return [CallbackHandler()]


def pick_email(inbox: list[dict]) -> dict:
    print("Sample emails:")
    for number, email in enumerate(inbox, 1):
        print(f"  {number}. {email['subject']}  <{email['sender']}>")
    print("  c. write your own")
    choice = input("Choose: ").strip().lower()
    if choice == "c":
        return {
            "sender": input("From: ").strip(),
            "subject": input("Subject: ").strip(),
            "body": input("Body: ").strip(),
        }
    return inbox[int(choice) - 1]


def run(graph, email: dict, config: dict) -> dict:
    result = graph.invoke({"email": email}, config)
    while "__interrupt__" in result:
        draft = result["__interrupt__"][0].value["draft"]
        print(f"\n--- Draft reply ---\n{draft}\n-------------------")
        answer = input("Send this reply? [y/N] ").strip().lower() == "y"
        result = graph.invoke(Command(resume=answer), config)
    return result


def main() -> None:
    graph = build_graph(make_llm())
    if "--show-graph" in sys.argv:
        print(graph.get_graph().draw_mermaid())
        print("\nPaste the text above into https://mermaid.live to view the diagram.")
        return

    data = load_data()
    try:
        email = pick_email(data["inbox"])
    except (ValueError, IndexError):
        sys.exit("Pick a number from the list, or 'c'.")

    config = {
        "configurable": {"thread_id": str(uuid.uuid4())},
        "callbacks": langfuse_callbacks(),
    }
    result = run(graph, email, config)
    print(f"\nCategory: {'spam' if result['is_spam'] else 'legitimate'} ({result['spam_reason']})")
    print(f"Outcome: {result['outcome']}")


if __name__ == "__main__":
    main()
