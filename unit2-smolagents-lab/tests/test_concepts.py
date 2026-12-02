"""Deterministic checks for the smolagents lab: no model, no network.

They verify the structure each exercise teaches (tool specs, authorized imports,
sub-agent wiring, final answer checks), not what the local model happens to say.
"""

import importlib.util
from pathlib import Path

import pytest

LAB_DIR = Path(__file__).resolve().parent.parent


def load(filename: str):
    spec = importlib.util.spec_from_file_location(filename.removesuffix(".py"), LAB_DIR / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_decorator_builds_spec_from_docstring():
    define_term = load("02_tool_decorator.py").define_term
    assert define_term.name == "define_term"
    assert "term" in define_term.inputs
    assert define_term.output_type == "string"
    assert "glossary" in define_term.description.lower()


def test_decorator_tool_returns_known_and_unknown_terms():
    define_term = load("02_tool_decorator.py").define_term
    assert define_term(term="agent").startswith("A system")
    assert "No definition found" in define_term(term="unknown-term")


def test_tool_subclass_converts_celsius():
    CelsiusToFahrenheit = load("03_tool_subclass.py").CelsiusToFahrenheit
    tool = CelsiusToFahrenheit()
    assert tool.name == "celsius_to_fahrenheit"
    assert tool.forward(celsius=25) == 77.0
    assert tool.forward(celsius=0) == 32.0


def test_tool_calling_agent_has_name_and_description():
    agent = load("04_tool_calling_agent.py").build()
    assert agent.name == "calculator"
    assert agent.description


def test_authorized_imports_allow_math_and_block_os():
    agent = load("05_authorized_imports.py").build()
    assert "math" in agent.authorized_imports
    assert "os" not in agent.authorized_imports


def test_manager_references_web_agent():
    manager = load("06_managed_agents.py").build()
    assert "web_agent" in manager.managed_agents


def test_final_answer_check_requires_source():
    must_mention_source = load("07_final_answer_checks.py").must_mention_source
    assert must_mention_source("Water boils at 100 C. Source: textbook.", None) is True
    with pytest.raises(Exception, match="source"):
        must_mention_source("Water boils at 100 C.", None)
