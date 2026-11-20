"""smolagents engine — the same tutor, built on the framework instead of by hand.

[U1.8] Direct contrast with agent.py: smolagents does the heavy lifting we did
manually (cycle, stop-and-parse, observation plumbing, prompts). We only bring
the tutor persona, the tool policy and the tools themselves.

Tool *logic* stays single-sourced: the smolagents wrappers below delegate to
the same REGISTRY the hand-written loop uses — one implementation, two
decorator faces (this module's docstrings follow smolagents' `Args:` format
instead of our introspection-based `@tool`).
"""

from __future__ import annotations

import importlib.resources
import warnings

import yaml

from tutor_agent import policy
from tutor_agent.prompt import (
    ANSWER_QUALITY,
    EXAMPLES,
    PERSONA,
    TOOL_POLICY,
)
from tutor_agent.tools import REGISTRY

# Harmless for the local executor (it only matters for remote serialization).
warnings.filterwarnings("ignore", message=".*decorators other than @tool.*")

OLLAMA_BASE_URL = "http://localhost:11434/v1"

# The student's latest message, visible to the tool wrappers for policy
# guards (set by run(); single-shot, so a module-level value is enough).
_CURRENT_REQUEST = ""

# --- smolagents tool faces -------------------------------------------------
# They route through REGISTRY at call time, so the underlying logic (and any
# instrumentation around it) is shared with the loop engine.


def _call(name: str, *args, **kwargs):
    refusal = policy.guard(name, kwargs, _CURRENT_REQUEST)
    if refusal is not None:
        return refusal
    return str(REGISTRY[name](*args, **kwargs))


def _build_tools():
    # Imported lazily so `import tutor_agent` never requires the extra.
    from smolagents import tool as smol_tool

    @smol_tool
    def lookup_word(word: str) -> str:
        """Look up an English word: pronunciation, parts of speech, definitions and an example.
        Args:
            word: The English word to look up.
        """
        return _call("lookup_word", word)

    @smol_tool
    def save_word(word: str, definition: str) -> str:
        """Save a word and its definition to the student's vocabulary notebook.
        Args:
            word: The English word to save.
            definition: The definition to remember for the word.
        """
        return _call("save_word", word, definition)

    @smol_tool
    def list_words() -> str:
        """List every word currently saved in the student's vocabulary notebook."""
        return _call("list_words")

    return [lookup_word, save_word, list_words]


def _build_prompt_templates() -> dict:
    """smolagents' default CodeAgent prompts + our tutor persona on top.

    The framework owns the cycle format (Thought/Code/Observation); the tutor
    identity, tool policy and answer-quality spec come from prompt.py — the
    same blocks the hand-written engine uses.
    """
    defaults = yaml.safe_load(
        importlib.resources.files("smolagents.prompts").joinpath("code_agent.yaml").read_text()
    )
    tutor_block = "\n\n".join(  # noqa: FLY002 — a list reads better than a long f-string
        [PERSONA, TOOL_POLICY, ANSWER_QUALITY, EXAMPLES]
    )
    defaults["system_prompt"] = f"{tutor_block}\n\n{defaults['system_prompt']}"
    return defaults


def run(question: str, model_id: str = "llama3.2", max_steps: int = 6) -> str:
    """Run one question through a smolagents CodeAgent; return its final answer.

    Single-shot by design (the framework's agents are task-oriented); the
    loop engine keeps the interactive REPL.
    """
    global _CURRENT_REQUEST
    _CURRENT_REQUEST = question

    from huggingface_hub import InferenceClient
    from smolagents import CodeAgent, InferenceClientModel

    # smolagents' create_client() would pass model_id *and* base_url together,
    # which huggingface_hub ≥2 rejects — so we build the client ourselves and
    # hand it over (ApiModel accepts `client=`).
    client = InferenceClient(base_url=OLLAMA_BASE_URL, api_key="ollama", timeout=300)
    model = InferenceClientModel(
        model_id=model_id,
        client=client,
        # Hub ≥2 stores base_url inside `model`, so we must also put the real
        # Ollama tag in the completion payload (it lands in self.kwargs).
        model=model_id,
        max_tokens=1200,
        # Same low temperature as the loop engine (deterministic tool choices).
        temperature=0.2,
    )
    agent = CodeAgent(
        tools=_build_tools(),
        model=model,
        prompt_templates=_build_prompt_templates(),
        max_steps=max_steps,
    )
    # CodeAgent executes the generated Python locally: authorized imports are
    # restricted by the framework and only our three tools are registered.
    final = agent.run(question)
    return str(final)
