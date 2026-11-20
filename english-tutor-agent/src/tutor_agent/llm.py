"""LLM backends for the agent.

[U1.1] An LLM is a next-token predictor that only receives text and returns
text. Throughout the course we use APIs; here we take the "run locally" option
from *What are LLMs?* by talking to a local Ollama server.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from huggingface_hub import InferenceClient


@dataclass
class ChatResponse:
    """A single model generation."""

    content: str
    finish_reason: str | None = None


class LLMClient(Protocol):
    """Anything the agent can chat with.

    Keeping the agent behind this interface makes the backend swappable
    (Ollama today; Hugging Face Inference Providers or OpenRouter later)
    without touching the ReAct loop.
    """

    def chat(
        self,
        messages: list[dict],
        stop: list[str] | None = None,
        max_tokens: int = 1024,
    ) -> ChatResponse: ...


class OllamaClient:
    """Chat completions against a local Ollama server.

    Ollama exposes an OpenAI-compatible endpoint, so we reuse the same
    ``InferenceClient`` from the course notebook with a local ``base_url``.
    """

    def __init__(
        self,
        model: str = "llama3.2",
        base_url: str = "http://localhost:11434/v1",
        timeout: int = 300,
        # Low temperature: tool decisions (call / don't call, save / don't
        # save) must be deterministic — Ollama's default 0.8 made the agent
        # flaky between identical runs.
        temperature: float = 0.2,
    ) -> None:
        self.model = model
        self.temperature = temperature
        # The client requires an api_key; Ollama ignores it.
        self._client = InferenceClient(base_url=base_url, api_key="ollama", timeout=timeout)

    def chat(
        self,
        messages: list[dict],
        stop: list[str] | None = None,
        max_tokens: int = 1024,
    ) -> ChatResponse:
        out = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            stream=False,
            max_tokens=max_tokens,
            stop=stop,
            temperature=self.temperature,
        )
        choice = out.choices[0]
        return ChatResponse(
            content=choice.message.content or "",
            finish_reason=getattr(choice, "finish_reason", None),
        )
