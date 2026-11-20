"""The ReAct loop — the heart of the agent.

[U1.4] Agents work as a `while` cycle: Thought -> Action -> Observation, until
the objective is fulfilled. The rules live in the system prompt; the *agent*
(not the LLM) is what actually executes tools behind the scenes.

[U1.5] ReAct = reasoning interleaved with acting (plain Chain-of-Thought never
touches external tools). Our `Thought` text is kept for the reasoning, while
the JSON blob drives the real action.

[U1.6] Stop-and-parse: generation halts as soon as the action is complete, and
an external parser (tutor_agent.parser) turns it into a real tool call.

[U1.7] Observations are collected, appended to the context (memory) and used to
adapt the next thought — including when the "signal" is an error message.

[U1.8] This whole class is the "dummy agent library" of the course done for
real: system prompt + loop + tools, no framework.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from tutor_agent import policy
from tutor_agent.llm import LLMClient, OllamaClient
from tutor_agent.parser import extract_final_answer, parse_action
from tutor_agent.prompt import OBSERVATION_STOP, build_system_prompt
from tutor_agent.tools import REGISTRY

# [U1.1] Observations are truncated so long tool outputs cannot blow past the
# model's context length on the next concatenation.
MAX_OBSERVATION_CHARS = 2000


@dataclass
class AgentConfig:
    """Tunable knobs of the agent."""

    # llama3.2: 3B, fast enough on CPU. For stricter formatting/pedagogy try
    # "qwen2.5:7b" (slower on CPU): english-tutor --model qwen2.5:7b
    model: str = "llama3.2"
    max_steps: int = 8
    # Long enough for a full structured teaching answer (see ANSWER_QUALITY in
    # prompt.py) — truncating before "Final Answer:" is what made answers look
    # unclear before the refactor.
    max_tokens: int = 1200
    verbose: bool = True


class Agent:
    """A minimal ReAct agent: prompt + loop + tools."""

    def __init__(self, config: AgentConfig | None = None, llm: LLMClient | None = None) -> None:
        self.config = config or AgentConfig()
        self.llm = llm or OllamaClient(model=self.config.model)
        # [U1.2] There is no server-side memory: this list *is* the
        # conversation, and we resend it in full on every single call.
        self.messages: list[dict] = [{"role": "system", "content": build_system_prompt()}]
        self._last_student_message = ""
        self._actions_executed: list[str] = []

    # ------------------------------------------------------------------ public

    def run(self, question: str) -> str:
        """Process one student message through the cycle; return the final answer."""
        self.messages.append({"role": "user", "content": question})
        # Kept for policy enforcement in _execute (guards read the *student's*
        # words, never the observation messages we inject as role=user).
        self._last_student_message = question
        self._actions_executed = []

        for step in range(1, self.config.max_steps + 1):
            # [U1.6] Stop-and-parse: halt right after the action is emitted
            # ("Observation:") — the model must NOT invent the tool result; we
            # execute the tool and insert it.
            response = self.llm.chat(
                self.messages,
                stop=[OBSERVATION_STOP],
                max_tokens=self.config.max_tokens,
            )
            content = response.content
            self._trace(f"step {step} · generated:\n{content.strip()}")

            action = parse_action(content)
            if action is not None:
                observation = self._execute(action.name, action.args)
                self._trace(f"→ Action: {action.name}({action.args})\n← Observation: {observation}")
                # The model's own reasoning (everything before "Observation:")
                # stays as the assistant turn...
                if content.strip():
                    self.messages.append({"role": "assistant", "content": content})
                # [U1.7] Append the real result as the environment's reply —
                # this *is* the agent's memory update for the next cycle.
                # Delivering it as a *separate* message (instead of
                # concatenating into the assistant text like the course
                # notebook does) keeps the next generation starting a clean
                # assistant turn — small local models otherwise get confused
                # continuing a partial one.
                self.messages.append({"role": "user", "content": "Observation:\n" + observation})
                continue

            final = extract_final_answer(content)
            if final is not None:
                # Completeness guard: the 3B drops the second intent of
                # "look up AND save" after finishing the first. If the student
                # asked to save and no save happened, don't accept the answer.
                pending = self._pending_save()
                if pending:
                    self._trace("· pending save request — nudging before accepting")
                    if content.strip():
                        self.messages.append({"role": "assistant", "content": content})
                    self.messages.append({"role": "system", "content": pending})
                    continue
                self.messages.append({"role": "assistant", "content": content})
                self._trace("✓ done")
                return final

            # The model went off-format: keep the cycle going with a nudge.
            self._trace("· no action / no final answer — nudging the model")
            if content.strip():
                self.messages.append({"role": "assistant", "content": content})
            self.messages.append(
                {
                    "role": "system",
                    "content": (
                        "Continue using the required format: either "
                        '"Action:\\n```json {...}```" or "Final Answer: ...".'
                    ),
                }
            )

        give_up = (
            f"I got lost after {self.config.max_steps} steps without reaching a final "
            "answer. Could you rephrase your question?"
        )
        self.messages.append({"role": "assistant", "content": f"Final Answer: {give_up}"})
        return give_up

    # ----------------------------------------------------------------- private

    def _execute(self, name: str, args: dict) -> str:
        """Run a tool on the LLM's behalf — any failure becomes an Observation.

        [U1.7] Errors are System Feedback: they travel back as observations so
        the agent can adapt instead of crashing the cycle.

        Policy guards (tutor_agent.policy, shared with the smolagents engine):
        rules the model kept violating get enforced here — refusals come back
        as observations, so the cycle self-corrects.
        """
        refusal = policy.guard(name, args, self._last_student_message)
        if refusal is not None:
            return refusal
        tool_func = REGISTRY.get(name)
        if tool_func is None:
            available = ", ".join(sorted(REGISTRY)) or "(none)"
            return f"Unknown tool '{name}'. Available tools: {available}."
        # Past the guards = the action really runs; record it for the
        # completeness check in run().
        self._actions_executed.append(name)
        try:
            result = str(tool_func(**args))
        except TypeError as exc:
            return f"Wrong arguments for tool '{name}': {exc}. Check the tool signature."
        except Exception as exc:  # noqa: BLE001 — a crashing tool must never kill the loop
            return f"Tool '{name}' failed: {type(exc).__name__}: {exc}"
        if len(result) > MAX_OBSERVATION_CHARS:
            result = result[:MAX_OBSERVATION_CHARS] + "… [truncated]"
        return result

    def _pending_save(self) -> str | None:
        """Nudge text if the student asked for a save that never happened."""
        if "save_word" in self._actions_executed:
            return None
        if not policy.EXPLICIT_SAVE_RE.search(self._last_student_message or ""):
            return None
        return (
            "You were asked to save, but save_word has not run yet. Use the "
            "required format now: Action:\\n```json\n"
            '{"action": "save_word", "action_input": {"word": "...", "definition": "..."}}\n'
            "```  — then give the Final Answer."
        )

    def _trace(self, message: str) -> None:
        """Show the cycle thinking out loud (stderr keeps stdout clean for piping)."""
        if not self.config.verbose:
            return
        print(f"[agent] {message}", file=sys.stderr)
