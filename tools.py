"""Three real CrewAI tools backed by the GitHub public REST API."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Callable

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from github_client import GitHubClient, parse_github_url

ActivityCallback = Callable[[dict[str, Any]], None]


class RepoURLInput(BaseModel):
    """Input schema shared by all GitHub repository tools."""

    repo_url: str = Field(
        ...,
        description="Public GitHub repository URL (e.g., https://github.com/owner/repo) or 'owner/repo'.",
    )


def _record_activity(
    callback: ActivityCallback | None,
    tool_name: str,
    repo_url: str,
    status: str,
    summary: str,
) -> None:
    if callback is not None:
        callback(
            {
                "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
                "tool": tool_name,
                "repo_url": repo_url,
                "status": status,
                "summary": summary,
            }
        )


class RepositoryInfoTool(BaseTool):
    """Fetches repository name, description, stars, forks, open issues, and owner."""

    name: str = "Repository Info Tool"
    description: str = (
        "Fetch core metadata for a public GitHub repository including name, owner, "
        "description, stars, forks, open issues, default branch, license, and topics."
    )
    args_schema: type[BaseModel] = RepoURLInput
    client: Any = None
    activity_callback: Any = None

    def _run(self, repo_url: str) -> str:
        try:
            owner, repo = parse_github_url(repo_url)
            info = (self.client or GitHubClient()).get_repository_info(owner, repo)
            _record_activity(
                self.activity_callback,
                self.name,
                repo_url,
                "success",
                f"Fetched metadata for {info['full_name']} ({info['stars']:,} stars, {info['forks']:,} forks).",
            )
            return json.dumps(info, indent=2)
        except Exception as exc:
            _record_activity(self.activity_callback, self.name, repo_url, "error", str(exc))
            return f"Error fetching repository info: {exc}"


class LanguageAnalyzerTool(BaseTool):
    """Retrieves programming languages and percentage breakdown for a repository."""

    name: str = "Language Analyzer Tool"
    description: str = (
        "Retrieve all programming languages used in a public GitHub repository along "
        "with byte counts and percentage shares."
    )
    args_schema: type[BaseModel] = RepoURLInput
    client: Any = None
    activity_callback: Any = None

    def _run(self, repo_url: str) -> str:
        try:
            owner, repo = parse_github_url(repo_url)
            langs = (self.client or GitHubClient()).get_languages(owner, repo)
            top = langs["languages"][0]["language"] if langs["languages"] else "None"
            _record_activity(
                self.activity_callback,
                self.name,
                repo_url,
                "success",
                f"Detected {len(langs['languages'])} language(s) (primary: {top}).",
            )
            return json.dumps(langs, indent=2)
        except Exception as exc:
            _record_activity(self.activity_callback, self.name, repo_url, "error", str(exc))
            return f"Error analyzing repository languages: {exc}"


class ReadmeReaderTool(BaseTool):
    """Fetches and decodes the repository README documentation."""

    name: str = "README Reader Tool"
    description: str = (
        "Fetch and decode the README documentation of a public GitHub repository "
        "so it can be summarized and explained technically."
    )
    args_schema: type[BaseModel] = RepoURLInput
    client: Any = None
    activity_callback: Any = None

    def _run(self, repo_url: str) -> str:
        try:
            owner, repo = parse_github_url(repo_url)
            readme = (self.client or GitHubClient()).get_readme(owner, repo)
            status = "success" if readme["found"] else "warning"
            summary = (
                f"Decoded {readme['name']} ({len(readme['content']):,} chars)."
                if readme["found"]
                else "No README file found."
            )
            _record_activity(self.activity_callback, self.name, repo_url, status, summary)
            return json.dumps(readme, indent=2)
        except Exception as exc:
            _record_activity(self.activity_callback, self.name, repo_url, "error", str(exc))
            return f"Error reading repository README: {exc}"


def build_github_tools(
    client: GitHubClient | None = None,
    activity_callback: ActivityCallback | None = None,
) -> list[BaseTool]:
    """Instantiate all three GitHub REST API tools for RepositoryAnalystAgent."""
    gh = client or GitHubClient()
    return [
        RepositoryInfoTool(client=gh, activity_callback=activity_callback),
        LanguageAnalyzerTool(client=gh, activity_callback=activity_callback),
        ReadmeReaderTool(client=gh, activity_callback=activity_callback),
    ]
