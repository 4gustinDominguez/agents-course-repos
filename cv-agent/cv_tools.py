"""CV tools for the agent: read-only access to cv.json, in Spanish or English.

Every tool takes `lang` ("es" or "en") so the agent answers in the language the
user wrote in. Only these two languages are accepted.

Fields are either plain values or {"es": ..., "en": ...} dicts. The tools
never invent data: if something is not in the JSON, they say so.
"""

from __future__ import annotations

import json
from pathlib import Path

from llama_index.core.tools import FunctionTool

LANGUAGES = ("es", "en")
HERE = Path(__file__).resolve().parent
REAL_CV = HERE / "cv.json"  # personal data, gitignored
EXAMPLE_CV = HERE / "cv.example.json"

# The agent says "experience", "profile"; a JSON Resume file (the real CV) calls them
# "work" and "basics". Map the names the agent uses to the keys the file actually has.
SECTION_ALIASES = {"experience": "work", "profile": "basics"}
HIDDEN_SECTIONS = {"name", "meta"}


def load_cv(path: Path | None = None) -> dict:
    if path is None:
        path = REAL_CV if REAL_CV.exists() else EXAMPLE_CV
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _check_lang(lang: str) -> str:
    lang = lang.strip().lower()
    if lang not in LANGUAGES:
        raise ValueError(f"Unsupported language '{lang}'. Use 'es' or 'en'.")
    return lang


def _pick(value, lang: str):
    """Return the text for one language from a {"es","en"} dict; pass other values through."""
    if isinstance(value, dict) and set(value) <= set(LANGUAGES) and value:
        return value.get(lang, next(iter(value.values())))
    if isinstance(value, dict):
        return {key: _pick(item, lang) for key, item in value.items()}
    if isinstance(value, list):
        return [_pick(item, lang) for item in value]
    return value


class CVTools:
    def __init__(self, cv: dict) -> None:
        self.cv = cv

    def list_sections(self, lang: str) -> str:
        """List the sections of the CV (profile, experience, education, skills, projects, languages)."""
        _check_lang(lang)
        return ", ".join(key for key in self.cv if key not in HIDDEN_SECTIONS)

    def get_section(self, section: str, lang: str) -> str:
        """Return one section of the CV in the given language.

        Args:
            section: One of the section names from list_sections, e.g. 'experience'.
            lang: 'es' or 'en'.
        """
        lang = _check_lang(lang)
        key = section if section in self.cv else SECTION_ALIASES.get(section, section)
        if key not in self.cv or key in HIDDEN_SECTIONS:
            return f"Section '{section}' is not in the CV."
        return json.dumps(_pick(self.cv[key], lang), ensure_ascii=False, indent=2)

    def search_cv(self, query: str, lang: str) -> str:
        """Search the whole CV for a keyword and return matching lines with their section.

        Args:
            query: One or more words to look for, e.g. 'python' or 'docker'.
            lang: 'es' or 'en'.
        """
        lang = _check_lang(lang)
        terms = [term for term in query.lower().split() if term]
        if not terms:
            return "Empty query."
        hits: list[str] = []
        for section, value in self.cv.items():
            if section in HIDDEN_SECTIONS:
                continue
            for text in _flatten(_pick(value, lang)):
                if any(term in text.lower() for term in terms):
                    hits.append(f"[{section}] {text}")
        if not hits:
            return f"Nothing in the CV matches '{query}'."
        return "\n".join(hits[:8])

    def as_tools(self) -> list[FunctionTool]:
        return [
            FunctionTool.from_defaults(self.list_sections, name="list_sections"),
            FunctionTool.from_defaults(self.get_section, name="get_section"),
            FunctionTool.from_defaults(self.search_cv, name="search_cv"),
        ]


def _flatten(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [text for item in value for text in _flatten(item)]
    if isinstance(value, dict):
        return [text for item in value.values() for text in _flatten(item)]
    return [str(value)]
