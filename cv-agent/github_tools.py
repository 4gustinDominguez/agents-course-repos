"""GitHub tools for the github_agent: read-only access to a user's public repos.

Uses the public GitHub REST API with the standard library only. A token is optional
(GITHUB_TOKEN); without it GitHub allows about 60 requests per hour.

The GitHub username is read from the CV (basics.profiles), not hard-coded.
"""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Callable
from urllib.parse import urlparse

from llama_index.core.tools import FunctionTool

GITHUB_API = "https://api.github.com"
MAX_REPOS = 20

FetchFn = Callable[[str], object]


def fetch_json(url: str) -> object:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "cv-agent",
    }
    token = os.environ.get("GITHUB_TOKEN", "")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=15) as response:
        return json.loads(response.read().decode("utf-8"))


def github_username_from_cv(cv: dict) -> str | None:
    """Return the GitHub username from basics.profiles, or None if there is none."""
    for profile in cv.get("basics", {}).get("profiles", []):
        if str(profile.get("network", "")).lower() != "github":
            continue
        parts = [part for part in urlparse(profile.get("url", "")).path.split("/") if part]
        if parts:
            return parts[0]
    return None


class GitHubTools:
    def __init__(self, username: str, fetch: FetchFn = fetch_json) -> None:
        self.username = username
        self.fetch = fetch

    def list_repos(self) -> str:
        """List the public repositories of the GitHub user, most recently updated first.

        Returns name, main language, stars, last update and description for each repo.
        """
        url = f"{GITHUB_API}/users/{self.username}/repos?sort=updated&per_page={MAX_REPOS}"
        repos = self.fetch(url)
        if not isinstance(repos, list) or not repos:
            return f"No public repositories found for GitHub user '{self.username}'."
        lines = []
        for repo in repos:
            lines.append(
                f"- {repo.get('name')} | language: {repo.get('language') or 'n/a'}"
                f" | stars: {repo.get('stargazers_count', 0)}"
                f" | updated: {str(repo.get('updated_at', ''))[:10]}"
                f" | {repo.get('description') or 'no description'}"
            )
        return "\n".join(lines)

    def get_repo_languages(self, repo: str) -> str:
        """Return the languages used in one public repository, with byte counts.

        Args:
            repo: The repository name, as returned by list_repos, e.g. 'english-tutor-agent'.
        """
        if "/" in repo or not repo.strip():
            return "Pass only the repository name, for example 'english-tutor-agent'."
        data = self.fetch(f"{GITHUB_API}/repos/{self.username}/{repo.strip()}/languages")
        if not isinstance(data, dict) or not data:
            return f"No language data for repository '{repo}'."
        return ", ".join(f"{language} ({size} bytes)" for language, size in data.items())

    def as_tools(self) -> list[FunctionTool]:
        return [
            FunctionTool.from_defaults(self.list_repos, name="list_repos"),
            FunctionTool.from_defaults(self.get_repo_languages, name="get_repo_languages"),
        ]
