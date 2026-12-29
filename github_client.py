"""GitHub REST API client for RepoPilot AI (no API key required for public repos)."""

from __future__ import annotations

import base64
import re
from typing import Any
from urllib.parse import urlparse

import requests

GITHUB_API_BASE = "https://api.github.com"
DEFAULT_TIMEOUT = 15


def parse_github_url(url: str) -> tuple[str, str]:
    """Parse a GitHub repository URL or 'owner/repo' string into (owner, repo).

    Raises ValueError if the input cannot be parsed as a valid GitHub repository.
    """
    cleaned = (url or "").strip()
    if not cleaned:
        raise ValueError("Please enter a GitHub repository URL (e.g., https://github.com/owner/repo).")

    # Handle shorthand "owner/repo"
    if "://" not in cleaned and not cleaned.startswith("github.com"):
        parts = [p for p in cleaned.strip("/").split("/") if p]
        if len(parts) == 2 and all(re.match(r"^[A-Za-z0-9_.-]+$", p) for p in parts):
            repo = parts[1].removesuffix(".git")
            return parts[0], repo

    if not cleaned.startswith(("http://", "https://")):
        cleaned = "https://" + cleaned

    parsed = urlparse(cleaned)
    host = parsed.netloc.lower().removeprefix("www.")
    if host != "github.com":
        raise ValueError(f"Unsupported host '{parsed.netloc}'. Please provide a github.com repository URL.")

    segments = [s for s in parsed.path.strip("/").split("/") if s]
    if len(segments) < 2:
        raise ValueError("URL must include both owner and repository name (e.g., https://github.com/owner/repo).")

    owner = segments[0]
    repo = segments[1].removesuffix(".git")
    if not owner or not repo:
        raise ValueError("Could not extract a valid owner and repository name from the URL.")

    return owner, repo


class GitHubClient:
    """Lightweight client for GitHub's public REST API."""

    def __init__(self, timeout: int = DEFAULT_TIMEOUT) -> None:
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Accept": "application/vnd.github+json",
                "User-Agent": "RepoPilot-AI/1.0",
                "X-GitHub-Api-Version": "2022-11-28",
            }
        )

    def _get_json(self, path: str) -> dict[str, Any]:
        url = f"{GITHUB_API_BASE}{path}"
        try:
            response = self.session.get(url, timeout=self.timeout)
        except requests.RequestException as exc:
            raise RuntimeError(f"Network error contacting GitHub API: {exc}") from exc

        if response.status_code == 404:
            raise ValueError(f"GitHub resource not found: {path}. Ensure the repository exists and is public.")
        if response.status_code == 403:
            remaining = response.headers.get("X-RateLimit-Remaining", "")
            if remaining == "0":
                raise RuntimeError(
                    "GitHub unauthenticated API rate limit reached (60 requests/hour). "
                    "Please wait a few minutes and try again."
                )
            raise RuntimeError("Access forbidden by GitHub API (repository may be private or restricted).")
        if response.status_code >= 400:
            raise RuntimeError(f"GitHub API returned HTTP {response.status_code} for {path}.")

        try:
            return response.json()
        except ValueError as exc:
            raise RuntimeError("Invalid JSON response received from GitHub API.") from exc

    def get_repository_info(self, owner: str, repo: str) -> dict[str, Any]:
        """Fetch core metadata for a public repository."""
        data = self._get_json(f"/repos/{owner}/{repo}")
        owner_data = data.get("owner") or {}
        license_data = data.get("license") or {}
        return {
            "name": data.get("name", repo),
            "full_name": data.get("full_name", f"{owner}/{repo}"),
            "owner": owner_data.get("login", owner),
            "owner_url": owner_data.get("html_url", f"https://github.com/{owner}"),
            "owner_avatar": owner_data.get("avatar_url", ""),
            "html_url": data.get("html_url", f"https://github.com/{owner}/{repo}"),
            "description": data.get("description") or "No description provided.",
            "stars": int(data.get("stargazers_count", 0)),
            "forks": int(data.get("forks_count", 0)),
            "open_issues": int(data.get("open_issues_count", 0)),
            "watchers": int(data.get("watchers_count", 0)),
            "default_branch": data.get("default_branch", "main"),
            "license": license_data.get("spdx_id") or license_data.get("name") or "Not specified",
            "primary_language": data.get("language") or "Not specified",
            "topics": data.get("topics") or [],
            "created_at": data.get("created_at", ""),
            "updated_at": data.get("updated_at", ""),
        }

    def get_languages(self, owner: str, repo: str) -> dict[str, Any]:
        """Fetch programming languages and byte-share percentages."""
        raw = self._get_json(f"/repos/{owner}/{repo}/languages")
        total_bytes = sum(raw.values())
        languages = []
        for lang, num_bytes in sorted(raw.items(), key=lambda item: item[1], reverse=True):
            pct = round((num_bytes / total_bytes) * 100, 2) if total_bytes > 0 else 0.0
            languages.append({"language": lang, "bytes": int(num_bytes), "percentage": pct})
        return {"total_bytes": int(total_bytes), "languages": languages, "raw": raw}

    def get_readme(self, owner: str, repo: str, max_chars: int = 12000) -> dict[str, Any]:
        """Fetch and Base64-decode the repository README file."""
        try:
            data = self._get_json(f"/repos/{owner}/{repo}/readme")
        except ValueError:
            return {
                "found": False,
                "name": "README",
                "html_url": "",
                "content": "No README file was found in this repository.",
                "truncated": False,
            }

        encoded = data.get("content", "")
        encoding = data.get("encoding", "base64")
        if encoding == "base64" and encoded:
            decoded_bytes = base64.b64decode(encoded)
            text = decoded_bytes.decode("utf-8", errors="replace")
        else:
            text = encoded or ""

        truncated = len(text) > max_chars
        if truncated:
            text = text[:max_chars] + "\n\n... [README truncated for length]"

        return {
            "found": True,
            "name": data.get("name", "README.md"),
            "html_url": data.get("html_url", ""),
            "content": text,
            "truncated": truncated,
        }
