"""RepoPilot AI - GitHub Repository Analyst Agent (Streamlit Dashboard)."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import streamlit as st

from agent import (
    GEMINI_FALLBACK_MODELS,
    analyze_repository,
    answer_followup,
    validate_gemini_api_key,
)
from github_client import GitHubClient, parse_github_url
from memory_store import MemoryStore

# ---------------------------------------------------------------------------
# Page Setup & GitHub-Inspired Dark Theme CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="RepoPilot AI — GitHub Repository Analyst",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #0d1117; color: #e6edf3; }
    [data-testid="stSidebar"] { background-color: #161b22; border-right: 1px solid #30363d; }
    .rp-banner {
        background: linear-gradient(135deg, #161b22 0%, #1f2937 100%);
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.25rem;
    }
    .rp-banner h1 { color: #f0f6fc; margin: 0; font-size: 1.85rem; }
    .rp-banner p { color: #8b949e; margin: 0.35rem 0 0 0; font-size: 0.98rem; }
    .rp-stat-card {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 0.9rem 1rem;
        text-align: center;
    }
    .rp-stat-label { color: #8b949e; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; }
    .rp-stat-value { color: #58a6ff; font-size: 1.45rem; font-weight: 700; margin-top: 0.2rem; }
    .rp-activity-item {
        background-color: #161b22;
        border-left: 3px solid #238636;
        border-radius: 4px;
        padding: 0.5rem 0.75rem;
        margin-bottom: 0.45rem;
        font-size: 0.84rem;
    }
    .rp-activity-err { border-left-color: #da3633; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers & Session State Initialization
# ---------------------------------------------------------------------------
def _get_secret(key: str, default: str = "") -> str:
    try:
        return str(st.secrets.get(key, os.getenv(key, default)))
    except Exception:
        return os.getenv(key, default)


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "chat_messages": [],
        "repo_url": "",
        "repo_info": None,
        "repo_languages": None,
        "repo_readme": None,
        "analysis_report": "",
        "last_model": "",
        "activity_log": [],
        "key_valid": None,
        "key_message": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


def _log_activity(entry: dict[str, Any]) -> None:
    st.session_state.activity_log.append(entry)


def _render_stat_card(label: str, value: str) -> None:
    st.markdown(
        f"""
        <div class="rp-stat-card">
            <div class="rp-stat-label">{label}</div>
            <div class="rp-stat-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Sidebar: Credentials, Validation, Model Selection & Optional MongoDB
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🧭 RepoPilot AI")
    st.caption("Single-agent GitHub analyst powered by CrewAI + Gemini")

    st.markdown("### 🔑 Gemini API Key")
    api_key = st.text_input(
        "Enter Gemini API Key",
        value=_get_secret("GEMINI_API_KEY"),
        type="password",
        help="Get a key from Google AI Studio. Never commit keys to GitHub.",
    )
    if st.button("Validate API Key", use_container_width=True):
        ok, msg = validate_gemini_api_key(api_key)
        st.session_state.key_valid = ok
        st.session_state.key_message = msg

    if st.session_state.key_valid is True:
        st.success(st.session_state.key_message)
    elif st.session_state.key_valid is False:
        st.error(st.session_state.key_message)

    st.markdown("### 🤖 Model Priority")
    primary_model = st.selectbox(
        "Primary Gemini Model",
        options=GEMINI_FALLBACK_MODELS,
        index=0,
        help="Falls back automatically to the remaining models on 429/503 errors.",
    )
    model_order = [primary_model] + [m for m in GEMINI_FALLBACK_MODELS if m != primary_model]

    st.markdown("---")
    st.markdown("### 🗄️ Long-Term Memory (Optional)")
    mongo_uri = st.text_input(
        "MongoDB Atlas URI",
        value=_get_secret("MONGODB_URI"),
        type="password",
        help="Optional. Leave blank to use Streamlit session memory only.",
    )
    memory = MemoryStore(uri=mongo_uri)
    if memory.connected:
        st.success(memory.status_message)
    else:
        st.caption(memory.status_message)

    st.markdown("---")
    c_new, c_clr = st.columns(2)
    if c_new.button("New Chat", use_container_width=True):
        st.session_state.chat_messages = []
        st.rerun()
    if c_clr.button("Clear Analysis", use_container_width=True):
        st.session_state.repo_info = None
        st.session_state.repo_languages = None
        st.session_state.repo_readme = None
        st.session_state.analysis_report = ""
        st.session_state.chat_messages = []
        st.session_state.activity_log = []
        st.session_state.last_model = ""
        st.rerun()

    if memory.connected:
        recent = memory.get_recent_analyses(limit=5)
        if recent:
            st.markdown("### 🕘 Saved Repositories")
            for item in recent:
                st.caption(f"• {item.get('repo_full_name', 'Unknown')}")


# ---------------------------------------------------------------------------
# Main Dashboard Header & Repository Input
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="rp-banner">
        <h1>RepoPilot AI — GitHub Repository Analyst</h1>
        <p>Inspect any public GitHub repository with live REST API stats, language charts, README summaries, and an interactive CrewAI analyst.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

in_col, btn_col = st.columns([4, 1], vertical_alignment="bottom")
with in_col:
    repo_url_input = st.text_input(
        "Public GitHub Repository URL",
        value=st.session_state.repo_url,
        placeholder="https://github.com/streamlit/streamlit",
    )
with btn_col:
    analyze_clicked = st.button("Analyze Repository", type="primary", use_container_width=True)

gh_client = GitHubClient()

if analyze_clicked:
    if not api_key.strip():
        st.error("Please enter a Gemini API key in the sidebar before analyzing.")
    else:
        try:
            owner, repo = parse_github_url(repo_url_input)
            canonical_url = f"https://github.com/{owner}/{repo}"
            st.session_state.repo_url = canonical_url
            st.session_state.activity_log = []
            st.session_state.chat_messages = []

            with st.status(f"Analyzing {owner}/{repo}...", expanded=True) as status:
                info = gh_client.get_repository_info(owner, repo)
                langs = gh_client.get_languages(owner, repo)
                readme = gh_client.get_readme(owner, repo)
                st.session_state.repo_info = info
                st.session_state.repo_languages = langs
                st.session_state.repo_readme = readme

                report, used_model = analyze_repository(
                    repo_url=canonical_url,
                    api_key=api_key.strip(),
                    github_client=gh_client,
                    activity_callback=_log_activity,
                    model_order=model_order,
                )
                st.session_state.analysis_report = report
                st.session_state.last_model = used_model

                if memory.connected:
                    memory.save_analysis(
                        repo_full_name=info["full_name"],
                        repo_url=canonical_url,
                        summary=report,
                        stats=info,
                        languages=langs,
                    )

                status.update(label=f"Analysis complete via {used_model}", state="complete")
        except Exception as exc:
            st.error(f"Could not analyze repository: {exc}")


# ---------------------------------------------------------------------------
# Results: Stats Cards, Language Charts, README Summary & Agent Activity
# ---------------------------------------------------------------------------
if st.session_state.repo_info:
    info = st.session_state.repo_info
    st.markdown(f"### [{info['full_name']}]({info['html_url']})")
    st.caption(info["description"])

    s1, s2, s3, s4, s5 = st.columns(5)
    with s1:
        _render_stat_card("Stars", f"{info['stars']:,}")
    with s2:
        _render_stat_card("Forks", f"{info['forks']:,}")
    with s3:
        _render_stat_card("Open Issues", f"{info['open_issues']:,}")
    with s4:
        _render_stat_card("Owner", info["owner"])
    with s5:
        _render_stat_card("License", info["license"])

    if st.session_state.last_model:
        st.caption(f"Model used: `{st.session_state.last_model}`")

    left_col, right_col = st.columns([2, 1])

    with left_col:
        tab_report, tab_langs, tab_readme = st.tabs(
            ["Technical Report", "Languages", "Raw README"]
        )
        with tab_report:
            st.markdown(st.session_state.analysis_report)

        with tab_langs:
            lang_items = (st.session_state.repo_languages or {}).get("languages", [])
            if lang_items:
                df = pd.DataFrame(lang_items)
                st.bar_chart(df.set_index("language")["percentage"], use_container_width=True)
                st.dataframe(df, use_container_width=True, hide_index=True)
            else:
                st.info("No language statistics available for this repository.")

        with tab_readme:
            rm = st.session_state.repo_readme or {}
            if rm.get("found"):
                st.markdown(rm.get("content", ""))
            else:
                st.info("No README file was found in this repository.")

    with right_col:
        st.markdown("#### ⚡ Agent Activity")
        if st.session_state.activity_log:
            for item in st.session_state.activity_log:
                css_cls = "rp-activity-item"
                if item["status"] == "error":
                    css_cls += " rp-activity-err"
                st.markdown(
                    f"""
                    <div class="{css_cls}">
                        <strong>{item['tool']}</strong> · <span>{item['timestamp']}</span><br/>
                        <span>{item['summary']}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.caption("Tool executions will appear here when the agent runs.")

    st.markdown("---")
    st.markdown("### 💬 Ask Follow-Up Questions")

    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_q = st.chat_input(f"Ask about {info['full_name']}...")
    if user_q:
        if not api_key.strip():
            st.error("Please enter your Gemini API key in the sidebar.")
        else:
            st.session_state.chat_messages.append({"role": "user", "content": user_q})
            with st.chat_message("user"):
                st.markdown(user_q)

            with st.chat_message("assistant"):
                with st.spinner("RepositoryAnalystAgent is thinking..."):
                    try:
                        reply, used_model = answer_followup(
                            question=user_q,
                            repo_url=st.session_state.repo_url,
                            repo_context=st.session_state.analysis_report,
                            chat_history=st.session_state.chat_messages[:-1],
                            api_key=api_key.strip(),
                            github_client=gh_client,
                            activity_callback=_log_activity,
                            model_order=model_order,
                        )
                        st.markdown(reply)
                        st.caption(f"Answered via `{used_model}`")
                        st.session_state.chat_messages.append({"role": "assistant", "content": reply})
                    except Exception as exc:
                        st.error(f"Error generating answer: {exc}")
