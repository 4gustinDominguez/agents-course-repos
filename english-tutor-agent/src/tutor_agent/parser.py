"""Parse raw LLM generations into structured actions and final answers.

[U1.5] The `Thought` text is only the model's internal reasoning — the
actionable part is the JSON blob; the rest is natural language for the user.

[U1.6] Stop-and-parse, step 3: this is the *external parser* that reads the
structured output, picks the tool and extracts its parameters.

Parsing is deliberately tolerant: small local models frequently emit slightly
broken JSON (double braces, single quotes, chatty wrappers), and a robust
parser is what keeps an agent alive in production.
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass

# Prefer a fenced ```json block, then fall back to the outermost {...} span.
_FENCED_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL)
_SPAN_RE = re.compile(r"\{.*\}", re.DOTALL)
_FINAL_RE = re.compile(r"Final Answer:\s*(.*)", re.DOTALL | re.IGNORECASE)
# Fallback: models sometimes emit function-call syntax (save_word(word="x"))
# or a bare tool name instead of the JSON blob — accept them when the name is
# a *registered tool* (keeps prose false-positives out).
_CALL_RE = re.compile(r"^\s*([a-z_][a-z0-9_]*)\((.*)\)\s*$", re.DOTALL)
_BARE_RE = re.compile(r"^\s*([a-z_][a-z0-9_]*)\s*$")


@dataclass
class Action:
    """A parsed tool invocation: which tool, with which arguments."""

    name: str
    args: dict


def _loads_tolerant(text: str) -> dict | None:
    """Try hard to read a JSON-ish object; give up with None."""
    candidates = [
        text,
        text.replace("{{", "{").replace("}}", "}"),  # doubled braces from chat templates
        re.sub(r",\s*([}\]])", r"\1", text),  # trailing commas
    ]
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    # Single-quoted Python dict, e.g. {'action': 'lookup_word'}
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, dict):
            return {str(k): v for k, v in parsed.items()}
    except (ValueError, SyntaxError):
        pass
    return None


def parse_action(text: str) -> Action | None:
    """Extract the tool call from a generation, if there is one."""
    from tutor_agent.tools import REGISTRY  # local import: avoids a cycle

    candidates = _FENCED_RE.findall(text)
    candidates += _SPAN_RE.findall(text)

    for candidate in candidates:
        data = _loads_tolerant(candidate)
        if not data or "action" not in data:
            continue
        name = str(data["action"]).strip()
        raw_args = data.get("action_input", data.get("action-input", {}))
        if isinstance(raw_args, str):
            # Models sometimes nest the blob as a JSON string
            raw_args = _loads_tolerant(raw_args) or {"input": raw_args}
        if not isinstance(raw_args, dict):
            raw_args = {"input": raw_args}
        return Action(name=name, args=raw_args)

    # Function-call syntax / bare tool name, tried only for known tools.
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        match = _BARE_RE.match(stripped)
        if match and match.group(1) in REGISTRY:
            return Action(name=match.group(1), args={})
        match = _CALL_RE.match(stripped)
        if match and match.group(1) in REGISTRY:
            return Action(name=match.group(1), args=_parse_call_args(match.group(2)))
        # Keep scanning older lines; the action is usually last.
    return None


def _parse_call_args(args_text: str) -> dict:
    """Parse `word="x", definition="y"` into a dict (best effort)."""
    if not args_text.strip():
        return {}
    parts: list[str] = []
    depth, current = 0, ""
    for char in args_text:
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        if char == "," and depth == 0:
            parts.append(current)
            current = ""
        else:
            current += char
    parts.append(current)

    args: dict = {}
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            key, _, value = part.partition("=")
            args[key.strip()] = _literal(value.strip())
        else:
            args.setdefault("_positional", []).append(_literal(part))
    return args


def _literal(value: str):
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value.strip("\"'")


def extract_final_answer(text: str) -> str | None:
    """Return the text after ``Final Answer:``, if present."""
    match = _FINAL_RE.search(text)
    if not match:
        return None
    answer = match.group(1).strip()
    return answer or None
