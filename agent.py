"""CrewAI single-agent orchestration with Gemini API, backoff, and model fallbacks."""

from __future__ import annotations

import time
from typing import Any, Callable

from crewai import Agent, Crew, LLM, Process, Task

from github_client import GitHubClient
from tools import ActivityCallback, build_github_tools

# Current 2026 Gemini fallback chain (ordered by speed, cost, and availability)
GEMINI_FALLBACK_MODELS: list[str] = [
    "gemini/gemini-3.8-flash",
    "gemini/gemini-3.5-flash-lite",
    "gemini/gemini-3.1-flash-lite",
    "gemini/gemini-4-hydrogen",
]

TRANSIENT_KEYWORDS = (
    "429",
    "503",
    "rate limit",
    "ratelimit",
    "resourceexhausted",
    "resource_exhausted",
    "quota",
    "overloaded",
    "unavailable",
    "temporarily",
    "deadline exceeded",
)


def validate_gemini_api_key(api_key: str) -> tuple[bool, str]:
    """Validate a Gemini API key format and optionally verify access via google-genai."""
    key = (api_key or "").strip()
    if not key:
        return False, "API key is empty."
    if len(key) < 20:
        return False, "API key looks too short. Copy the full key from Google AI Studio."

    try:
        from google import genai

        client = genai.Client(api_key=key)
        # Lightweight metadata call to confirm the key is accepted
        next(iter(client.models.list()), None)
        return True, "Valid Gemini API key."
    except ImportError:
        return True, "Key format looks valid (install google-genai for live verification)."
    except Exception as exc:
        msg = str(exc)
        if any(tok in msg.lower() for tok in ("429", "503", "quota")):
            return True, "Key recognized (temporary rate limit reached while validating)."
        return False, f"Key validation failed: {msg}"


def _is_transient_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(keyword in text for keyword in TRANSIENT_KEYWORDS)


def _create_analyst_agent(llm: LLM, tools: list[Any]) -> Agent:
    return Agent(
        role="RepositoryAnalystAgent",
        goal=(
            "Analyze public GitHub repositories accurately using the Repository Info Tool, "
            "Language Analyzer Tool, and README Reader Tool, then deliver clear, structured, "
            "technical explanations and answers to follow-up questions."
        ),
        backstory=(
            "You are RepoPilot AI's senior software architect and GitHub repository analyst. "
            "You always base your findings on live data returned by the GitHub REST API tools. "
            "When answering follow-up questions, you ground every claim in the retrieved metadata, "
            "language breakdown, and README documentation—never fabricating features or metrics."
        ),
        tools=tools,
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )


def _run_with_retry_and_fallback(
    api_key: str,
    task_builder: Callable[[Agent], Task],
    tools: list[Any],
    preferred_models: list[str] | None = None,
    max_retries_per_model: int = 2,
    base_delay: float = 1.5,
) -> tuple[str, str]:
    """Execute a CrewAI single-agent task with exponential backoff and model fallback."""
    models = preferred_models or GEMINI_FALLBACK_MODELS
    last_error: Exception | None = None

    for model_id in models:
        for attempt in range(max_retries_per_model + 1):
            try:
                llm = LLM(model=model_id, api_key=api_key)
                agent = _create_analyst_agent(llm=llm, tools=tools)
                task = task_builder(agent)
                crew = Crew(
                    agents=[agent],
                    tasks=[task],
                    process=Process.sequential,
                    verbose=False,
                )
                result = crew.kickoff()
                return str(result), model_id
            except Exception as exc:
                last_error = exc
                if not _is_transient_error(exc):
                    raise exc
                if attempt < max_retries_per_model:
                    time.sleep(base_delay * (2**attempt))
        continue

    raise RuntimeError(
        "All configured Gemini models returned temporary errors (429/503). "
        f"Last error: {last_error}"
    )


def analyze_repository(
    repo_url: str,
    api_key: str,
    github_client: GitHubClient | None = None,
    activity_callback: ActivityCallback | None = None,
    model_order: list[str] | None = None,
) -> tuple[str, str]:
    """Run RepositoryAnalystAgent to analyze a public GitHub repository."""
    tools = build_github_tools(client=github_client, activity_callback=activity_callback)

    def build_task(agent: Agent) -> Task:
        return Task(
            description=(
                f"Analyze the public GitHub repository at: {repo_url}\n\n"
                "You MUST call all three tools:\n"
                "1. Repository Info Tool\n"
                "2. Language Analyzer Tool\n"
                "3. README Reader Tool\n\n"
                "Then produce a clear, well-structured Markdown technical report with:\n"
                "## Repository Overview\n"
                "## Tech Stack & Language Breakdown\n"
                "## README Summary\n"
                "## Key Technical Observations\n"
                "## Suggested Follow-Up Questions\n\n"
                "Only cite facts returned by the tools."
            ),
            expected_output="A structured Markdown technical analysis grounded in live GitHub API tool outputs.",
            agent=agent,
        )

    return _run_with_retry_and_fallback(
        api_key=api_key,
        task_builder=build_task,
        tools=tools,
        preferred_models=model_order,
    )


def answer_followup(
    question: str,
    repo_url: str,
    repo_context: str,
    chat_history: list[dict[str, str]],
    api_key: str,
    github_client: GitHubClient | None = None,
    activity_callback: ActivityCallback | None = None,
    model_order: list[str] | None = None,
) -> tuple[str, str]:
    """Answer a technical follow-up question about the active repository."""
    tools = build_github_tools(client=github_client, activity_callback=activity_callback)
    recent_turns = chat_history[-6:]
    history_block = "\n".join(
        f"{m['role'].capitalize()}: {m['content']}" for m in recent_turns
    ) or "None yet."

    def build_task(agent: Agent) -> Task:
        return Task(
            description=(
                f"Active repository URL: {repo_url}\n\n"
                f"Previously gathered repository analysis:\n{repo_context}\n\n"
                f"Recent conversation:\n{history_block}\n\n"
                f"User's follow-up question:\n{question}\n\n"
                "If you need to re-verify metadata, languages, or README details, call the "
                "appropriate GitHub tool. Provide a concise, accurate technical answer."
            ),
            expected_output="A clear, accurate technical answer grounded in repository data.",
            agent=agent,
        )

    return _run_with_retry_and_fallback(
        api_key=api_key,
        task_builder=build_task,
        tools=tools,
        preferred_models=model_order,
    )
