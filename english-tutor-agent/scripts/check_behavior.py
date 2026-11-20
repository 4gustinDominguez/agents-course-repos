#!/usr/bin/env python3
"""Behavior check: does the tutor stay on topic and only write when asked?

Runs a fixed set of representative questions against one engine and asserts
the expected tool-usage pattern. The vocabulary notebook is snapshotted and
restored, so the check never mutates your data.

    .venv/bin/python scripts/check_behavior.py --engine loop
    .venv/bin/python scripts/check_behavior.py --engine smol

Re-run after any prompt/config change — this is the regression net for the
tool-policy fix (see TOOL_POLICY in src/tutor_agent/prompt.py).
"""

from __future__ import annotations

import argparse
import sys

from tutor_agent.tools import REGISTRY
from tutor_agent.tools.vocabulary import VAULT_PATH


class Recorder:
    """Wraps a tool and counts calls (works for both engines: the loop reads
    REGISTRY on every execution and the smolagents wrappers resolve it lazily)."""

    def __init__(self, tool) -> None:
        self._tool = tool
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return self._tool(*args, **kwargs)

    def __getattr__(self, item):
        # Delegate everything else (to_string, name, ...) so a Recorder is a
        # drop-in replacement inside REGISTRY.
        return getattr(self._tool, item)

    def reset(self) -> None:
        self.calls = 0


def instrument() -> dict[str, Recorder]:
    recorders = {}
    for name in list(REGISTRY):
        rec = Recorder(REGISTRY[name])
        REGISTRY[name] = rec
        recorders[name] = rec
    return recorders


def called(recorders: dict[str, Recorder]) -> dict[str, int]:
    return {name: rec.calls for name, rec in recorders.items() if rec.calls}


def reset(recorders: dict[str, Recorder]) -> None:
    for rec in recorders.values():
        rec.reset()


def vault_snapshot() -> bytes | None:
    return VAULT_PATH.read_bytes() if VAULT_PATH.exists() else None


def vault_restore(snapshot: bytes | None) -> None:
    if snapshot is None:
        VAULT_PATH.unlink(missing_ok=True)
    else:
        VAULT_PATH.write_bytes(snapshot)


def check_scenario(
    sid: str,
    answers: list[str],
    counts: dict[str, int],
    expect: set[str],
    forbid: set[str],
    require_vault_stable: bool,
    vault_stable: bool,
    answer_min_len: int | None = None,
    answer_mentions: list[str] | None = None,
) -> list[str]:
    failures = []
    got = set(counts)
    missing = expect - got
    bad = forbid & got
    if missing:
        failures.append(f"expected tool calls not made: {sorted(missing)}")
    if bad:
        failures.append(f"forbidden tool calls made: {sorted(bad)}")
    if require_vault_stable and not vault_stable:
        failures.append("vocabulary.json changed when it should not have")
    if answer_min_len is not None:
        joined = " ".join(answers)
        if len(joined) < answer_min_len:
            failures.append(f"answer too short ({len(joined)} < {answer_min_len} chars)")
    if answer_mentions:
        joined = " ".join(answers).lower()
        if not any(token in joined for token in answer_mentions):
            failures.append(f"answer does not mention any of {answer_mentions}")
    label = "PASS" if not failures else "FAIL"
    print(f"  [{label}] {sid:<10} calls={counts or '{}'}")
    for failure in failures:
        print(f"         ↳ {failure}")
    if failures:
        print(f"         answer: {' '.join(answers)[:300]}")
    return failures


def run_loop_scenario(recorders, question: str, expect, forbid, vault_ok, **answer_kw) -> list[str]:
    from tutor_agent import Agent, AgentConfig

    reset(recorders)
    snap = vault_snapshot()
    agent = Agent(AgentConfig(verbose=False))
    answer = agent.run(question)
    return check_scenario(
        question[:40],
        [answer],
        called(recorders),
        expect,
        forbid,
        require_vault_stable=vault_ok,
        vault_stable=vault_snapshot() == snap,
        **answer_kw,
    )


def run_smol_scenario(recorders, question: str, expect, forbid, vault_ok, **answer_kw) -> list[str]:
    from tutor_agent import smol_engine

    reset(recorders)
    snap = vault_snapshot()
    answer = smol_engine.run(question, model_id=args.model, max_steps=args.max_steps)
    return check_scenario(
        question[:40],
        [answer],
        called(recorders),
        expect,
        forbid,
        require_vault_stable=vault_ok,
        vault_stable=vault_snapshot() == snap,
        **answer_kw,
    )


def main(argv: list[str] | None = None) -> int:
    global args
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--engine", choices=["loop", "smol"], default="loop")
    parser.add_argument("--model", default="llama3.2")
    parser.add_argument("--max-steps", type=int, default=8)
    args = parser.parse_args(argv)
    run = run_loop_scenario if args.engine == "loop" else run_smol_scenario

    recorders = instrument()
    original_vault = vault_snapshot()
    failures: list[str] = []
    try:
        print(f"Behavior check · engine={args.engine} · model={args.model}\n")

        # 1. Grammar question: no tools at all, structured answer (the original
        #    "goes off on tangents / saves junk" bug lives here).
        failures += run(
            recorders,
            "Explain the present perfect tense in English.",
            expect=set(),
            forbid={"lookup_word", "save_word", "list_words"},
            vault_ok=True,
            answer_min_len=150,
            answer_mentions=["have", "has"],
        )

        # 2. Word meaning: dictionary only, no silent writes.
        failures += run(
            recorders,
            "What does 'ephemeral' mean?",
            expect={"lookup_word"},
            forbid={"save_word"},
            vault_ok=True,
        )

        # 3. Explicit save request: the only scenario allowed to write.
        failures += run(
            recorders,
            "Look up the word 'serendipity' and save it to my notebook.",
            expect={"lookup_word", "save_word"},
            forbid=set(),
            vault_ok=False,
        )

        # 4. Notebook listing: read-only.
        failures += run(
            recorders,
            "What words do I have saved?",
            expect={"list_words"},
            forbid={"save_word"},
            vault_ok=True,
        )

        # 5. Multi-turn memory (loop engine only — smol is single-shot by design).
        if args.engine == "loop":
            from tutor_agent import Agent, AgentConfig

            reset(recorders)
            agent = Agent(AgentConfig(verbose=False))
            agent.run("Look up the word 'ubiquitous' and save it to my notebook.")
            reset(recorders)
            snap = vault_snapshot()  # after turn 1's explicit save
            answer = agent.run(
                "Without using any tools, what word did you just teach me and what does it mean?"
            )
            failures += check_scenario(
                "multi-turn recall",
                [answer],
                called(recorders),
                expect=set(),
                forbid={"save_word", "lookup_word", "list_words"},
                require_vault_stable=True,
                vault_stable=vault_snapshot() == snap,
                answer_min_len=20,
            )
        else:
            print("  [SKIP] multi-turn recall (smol engine is single-shot)")
    finally:
        vault_restore(original_vault)

    print()
    if failures:
        print(f"RESULT: FAIL — {len(failures)} problem(s)")
        return 1
    print("RESULT: PASS — all scenarios behaved as expected")
    return 0


if __name__ == "__main__":
    sys.exit(main())
