"""Persistent vocabulary notebook — a tiny local JSON "database"."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from tutor_agent.tool import tool

# Lives in the working directory so students can inspect (and commit!) their notes.
VAULT_PATH = Path("vocabulary.json")


def _load() -> list[dict]:
    if not VAULT_PATH.exists():
        return []
    try:
        data = json.loads(VAULT_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else []


def _save(entries: list[dict]) -> None:
    VAULT_PATH.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")


@tool
def save_word(word: str, definition: str) -> str:
    """Save a word and its definition to the student's vocabulary notebook."""
    entries = _load()
    entries.append(
        {
            "word": word.strip(),
            "definition": definition.strip(),
            "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    )
    _save(entries)
    return f"Saved '{word.strip()}' to the notebook. Total words: {len(entries)}."


@tool
def list_words() -> str:
    """List every word currently saved in the student's vocabulary notebook."""
    entries = _load()
    if not entries:
        return "The vocabulary notebook is empty."
    lines = [f"{i}) {e['word']}: {e['definition']}" for i, e in enumerate(entries, start=1)]
    return f"{len(entries)} words saved:\n" + "\n".join(lines)
