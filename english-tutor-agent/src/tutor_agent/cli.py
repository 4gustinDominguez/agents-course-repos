"""Command-line interface: single-shot question or interactive tutoring session."""

from __future__ import annotations

import argparse
import sys

from tutor_agent.agent import Agent, AgentConfig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="english-tutor",
        description="A minimal ReAct agent (English tutor) running on a local Ollama model.",
    )
    parser.add_argument(
        "question", nargs="*", help="Ask a single question (default: interactive REPL)"
    )
    parser.add_argument(
        "--engine",
        choices=["loop", "smol"],
        default="loop",
        help="loop: hand-written ReAct cycle (default, has REPL) | smol: smolagents CodeAgent (single-shot)",
    )
    parser.add_argument("--model", default="llama3.2", help="Ollama model tag (default: llama3.2)")
    parser.add_argument("--max-steps", type=int, default=8, help="Max ReAct cycles per question")
    parser.add_argument(
        "-q", "--quiet", action="store_true", help="Hide the Thought/Action/Observation trace"
    )
    args = parser.parse_args(argv)

    if args.engine == "smol":
        if not args.question:
            parser.error("--engine smol is single-shot: pass a question")
        # Lazy import: the smolagents extra is optional.
        from tutor_agent import smol_engine

        print(
            smol_engine.run(" ".join(args.question), model_id=args.model, max_steps=args.max_steps)
        )
        return 0

    agent = Agent(AgentConfig(model=args.model, max_steps=args.max_steps, verbose=not args.quiet))

    if args.question:
        print(agent.run(" ".join(args.question)))
        return 0

    # Interactive mode: the history grows, every turn resends everything. [U1.2]
    print("English Tutor — type 'exit' to quit.\n")
    while True:
        try:
            user_input = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break
        print(f"Tutor> {agent.run(user_input)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
