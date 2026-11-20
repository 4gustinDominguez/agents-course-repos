"""Tool usage policy, enforced in code — shared by both engines.

The 3B model only partially follows TOOL_POLICY in the prompt, so the rules
that are machine-checkable get enforced here instead of begged for:

- writes (save_word) require an explicit request from the student
- lookup_word takes a single word (grammar topics are answered from knowledge)

A refusal is returned as a *string* so both engines deliver it as an
Observation / tool result: the cycle keeps running and self-corrects.
"""

from __future__ import annotations

import re

# Past forms like "saved" do not match \bsave\b, which is exactly what we want:
# "What words do I have saved?" must NOT count as a save request.
EXPLICIT_SAVE_RE = re.compile(r"\b(save|store|add|guardar|añadir|agregar)\b", re.IGNORECASE)

_REFUSED_SAVE = (
    "Refused: the student has not explicitly asked to save anything. "
    "Do not call save_word unless they ask; answer their question instead."
)
_REFUSED_LOOKUP = (
    "Refused: lookup_word takes a SINGLE word, got '{word}'. "
    "Phrases and grammar topics are answered directly from your knowledge."
)


def guard(name: str, args: dict, student_message: str) -> str | None:
    """Return a refusal message when a call violates policy, else None."""
    if name == "save_word" and not EXPLICIT_SAVE_RE.search(student_message or ""):
        return _REFUSED_SAVE
    if name == "lookup_word":
        word = str(args.get("word", "")).strip()
        if len(word.split()) > 1:
            return _REFUSED_LOOKUP.format(word=word)
    return None
