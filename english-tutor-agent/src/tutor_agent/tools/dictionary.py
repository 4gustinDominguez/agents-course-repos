"""Free English dictionary lookups (no API key required)."""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request

from tutor_agent.tool import tool

_BASE_URL = "https://api.dictionaryapi.dev/api/v2/entries/en/"
_TIMEOUT_SECONDS = 8


@tool
def lookup_word(word: str) -> str:
    """Look up an English word: pronunciation, parts of speech, definitions and an example."""
    url = _BASE_URL + urllib.parse.quote(word.strip().lower())
    # The API rejects urllib's default User-Agent with a 403; identify ourselves.
    request = urllib.request.Request(url, headers={"User-Agent": "english-tutor-agent/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=_TIMEOUT_SECONDS) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return f"No dictionary entry found for '{word}'."
        # [U1.4] / [U1.7] Tool failures travel back to the LLM as an Observation
        # (System Feedback), so the agent can react: retry, rephrase, warn.
        return f"Tool error: dictionary service returned HTTP {exc.code}."
    except Exception as exc:  # noqa: BLE001 — network down, timeout, ...
        # [U1.4] / [U1.7] Same idea: an unreachable tool is just another
        # observation — never a crash.
        return f"Tool error: could not reach the dictionary service ({type(exc).__name__})."

    if not isinstance(payload, list) or not payload:
        return f"No dictionary entry found for '{word}'."

    entry = payload[0]
    lines: list[str] = [f"{word.strip().lower()}"]

    phonetics = entry.get("phonetics") or []
    text = next((p.get("text") for p in phonetics if p.get("text")), None)
    if text:
        lines.append(f"Pronunciation: {text}")

    for meaning in (entry.get("meanings") or [])[:2]:
        part_of_speech = meaning.get("partOfSpeech", "?")
        definitions = meaning.get("definitions") or []
        if not definitions:
            continue
        first = definitions[0]
        lines.append(f"({part_of_speech}) {first.get('definition', '')}")
        if first.get("example"):
            lines.append(f"  e.g. {first['example']}")

    return "\n".join(lines)
