"""Deterministic checks: CV tools, GitHub tools and agent wiring. No model, no network.

Tests use cv.example.json (tracked, public) and a fake GitHub fetch, so they never
depend on the private cv.json or on the GitHub API.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import GITHUB_SYSTEM_PROMPT, SYSTEM_PROMPT, build_agent  # noqa: E402
from cv_tools import EXAMPLE_CV, CVTools, load_cv  # noqa: E402
from github_tools import GitHubTools, github_username_from_cv  # noqa: E402


@pytest.fixture
def tools() -> CVTools:
    return CVTools(load_cv(EXAMPLE_CV))


def fake_fetch(responses: dict):
    def fetch(url: str):
        for suffix, data in responses.items():
            if url.endswith(suffix):
                return data
        raise AssertionError(f"unexpected URL in test: {url}")

    return fetch


def llm_stub():
    from llama_index.llms.ollama import Ollama

    return Ollama(model="llama3.2", base_url="http://localhost:11434", request_timeout=5.0)


def cv_with_github(url: str) -> dict:
    return {
        "basics": {
            "name": "Test Person",
            "profiles": [{"network": "Github", "url": url}, {"network": "Linkedin", "url": "https://linkedin.com/in/x"}],
        },
        "work": [{"name": "Acme", "position": "Engineer"}],
    }


# ---- CV tools -------------------------------------------------------------


def test_example_cv_loads_with_both_languages():
    cv = load_cv(EXAMPLE_CV)
    assert cv["name"]
    assert cv["profile"]["es"] and cv["profile"]["en"]


def test_list_sections_hides_name_and_meta(tools):
    sections = tools.list_sections(lang="en").split(", ")
    assert "experience" in sections
    assert "name" not in sections
    assert "meta" not in sections


def test_get_section_returns_requested_language(tools):
    es = tools.get_section(section="experience", lang="es")
    en = tools.get_section(section="experience", lang="en")
    assert "Ingeniero de backend senior" in es
    assert "Senior backend engineer" in en
    assert "Senior backend engineer" not in es


def test_get_section_unknown_section_says_so(tools):
    assert "not in the CV" in tools.get_section(section="hobbies", lang="en")


def test_get_section_hidden_meta_is_not_exposed(tools):
    assert "not in the CV" in tools.get_section(section="meta", lang="en")


def test_json_resume_layout_is_supported():
    real_style = {
        "basics": {"name": "Test Person", "summary": "Backend engineer."},
        "work": [{"name": "Acme", "position": "Engineer", "highlights": ["Built APIs"]}],
        "skills": [{"name": "Python", "keywords": ["FastAPI"]}],
        "meta": {"theme": "x"},
    }
    tools = CVTools(real_style)
    assert "Acme" in tools.get_section(section="experience", lang="en")
    assert "Backend engineer." in tools.get_section(section="profile", lang="en")
    assert "meta" not in tools.list_sections(lang="en").split(", ")
    assert "Built APIs" in tools.search_cv(query="apis", lang="en")


def test_search_finds_keyword_with_section_label(tools):
    result = tools.search_cv(query="docker", lang="en")
    assert "[experience]" in result or "[skills]" in result


def test_search_no_match_is_explicit(tools):
    assert tools.search_cv(query="kubernetes-wizardry", lang="en").startswith("Nothing in the CV")


def test_only_es_and_en_are_accepted(tools):
    with pytest.raises(ValueError, match="Unsupported language"):
        tools.get_section(section="skills", lang="fr")


# ---- GitHub tools ---------------------------------------------------------


def test_username_is_read_from_cv_profiles():
    assert github_username_from_cv(cv_with_github("https://github.com/someone")) == "someone"


def test_username_is_none_without_github_profile():
    assert github_username_from_cv(load_cv(EXAMPLE_CV)) is None


def test_list_repos_formats_each_repo():
    fetch = fake_fetch(
        {
            "/users/someone/repos?sort=updated&per_page=20": [
                {
                    "name": "demo",
                    "language": "Python",
                    "stargazers_count": 3,
                    "updated_at": "2026-01-15T10:00:00Z",
                    "description": "A demo",
                }
            ]
        }
    )
    result = GitHubTools("someone", fetch=fetch).list_repos()
    assert result == "- demo | language: Python | stars: 3 | updated: 2026-01-15 | A demo"


def test_list_repos_empty_is_explicit():
    result = GitHubTools("someone", fetch=fake_fetch({"/repos?sort=updated&per_page=20": []})).list_repos()
    assert "No public repositories" in result


def test_get_repo_languages_formats_sizes():
    fetch = fake_fetch({"/repos/someone/demo/languages": {"Python": 1200, "Shell": 80}})
    result = GitHubTools("someone", fetch=fetch).get_repo_languages(repo="demo")
    assert result == "Python (1200 bytes), Shell (80 bytes)"


def test_get_repo_languages_rejects_owner_prefix():
    result = GitHubTools("someone", fetch=fake_fetch({})).get_repo_languages(repo="other/demo")
    assert "Pass only the repository name" in result


# ---- Agent wiring ---------------------------------------------------------


def test_without_github_profile_only_cv_agent_exists():
    workflow = build_agent(cv=load_cv(EXAMPLE_CV), llm=llm_stub())
    assert list(workflow.agents) == ["cv_agent"]
    assert workflow.root_agent == "cv_agent"


def test_cv_agent_exposes_the_three_cv_tools():
    workflow = build_agent(cv=load_cv(EXAMPLE_CV), llm=llm_stub())
    names = {tool.metadata.name for tool in workflow.agents["cv_agent"].tools}
    assert names == {"list_sections", "get_section", "search_cv"}


def test_with_github_profile_two_agents_hand_off_to_each_other():
    workflow = build_agent(cv=cv_with_github("https://github.com/someone"), llm=llm_stub(), fetch=fake_fetch({}))
    assert set(workflow.agents) == {"cv_agent", "github_agent"}
    assert workflow.root_agent == "cv_agent"
    assert "github_agent" in workflow.agents["cv_agent"].can_handoff_to
    assert "cv_agent" in workflow.agents["github_agent"].can_handoff_to
    github_names = {tool.metadata.name for tool in workflow.agents["github_agent"].tools}
    assert github_names == {"list_repos", "get_repo_languages"}


def test_system_prompts_enforce_rules():
    assert "first person" in SYSTEM_PROMPT
    assert "Never invent" in SYSTEM_PROMPT
    assert "hand off to github_agent" in SYSTEM_PROMPT
    assert "my CV wins" in SYSTEM_PROMPT
    assert "Never invent repository names" in GITHUB_SYSTEM_PROMPT
    assert "Do NOT hand off afterwards" in GITHUB_SYSTEM_PROMPT
