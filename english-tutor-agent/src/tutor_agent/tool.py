"""Tool primitives.

[U1.3] A Tool is a function given to the LLM with a clear objective. It must
carry: a textual description of what it does, a callable, typed arguments and
(optionally) typed outputs.

The ``tool`` decorator builds that spec straight from Python itself — function
name, docstring and type hints — via introspection, exactly like the course's
``@tool`` example. The LLM never sees the implementation, only the spec.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# Every decorated function is registered here so the agent can execute it.
REGISTRY: dict[str, Tool] = {}


@dataclass
class Tool:
    """A reusable piece of code exposed to the agent."""

    name: str
    description: str
    func: Callable[..., Any]
    arguments: list[tuple[str, str]]  # (argument name, type name)
    outputs: str

    def to_string(self) -> str:
        """Render the tool as the text that gets injected in the system prompt."""
        args_str = ", ".join(f"{name}: {kind}" for name, kind in self.arguments)
        return (
            f"Tool Name: {self.name},"
            f" Description: {self.description},"
            f" Arguments: {args_str},"
            f" Outputs: {self.outputs}"
        )

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Invoke the wrapped function."""
        return self.func(*args, **kwargs)


def _annotation_name(annotation: Any) -> str:
    if annotation is inspect._empty:
        return "no type annotation"
    return getattr(annotation, "__name__", str(annotation))


def tool(func: Callable[..., Any]) -> Tool:
    """Decorator: turn a function into a registered Tool."""
    signature = inspect.signature(func)

    arguments = [(p.name, _annotation_name(p.annotation)) for p in signature.parameters.values()]
    outputs = _annotation_name(signature.return_annotation)
    description = func.__doc__ or "No description provided."

    created = Tool(
        name=func.__name__,
        description=description.strip(),
        func=func,
        arguments=arguments,
        outputs=outputs,
    )
    REGISTRY[created.name] = created
    return created


def render_tool_specs() -> str:
    """All registered tools, formatted for the system prompt."""
    return "\n".join(t.to_string() for t in REGISTRY.values())
