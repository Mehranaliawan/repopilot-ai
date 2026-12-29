# RepoPilot AI — GitHub Repository Analyst Agent

**RepoPilot AI** is a single-agent GitHub repository analyst built with **Python 3.12**, **Streamlit**, **CrewAI**, **Gemini API**, and the **GitHub public REST API** (no GitHub token required for public repositories).

## Project Structure

```text
app.py              # GitHub-inspired Streamlit dashboard & chat UI
agent.py            # CrewAI RepositoryAnalystAgent + Gemini backoff/fallback
tools.py            # Three real GitHub REST API CrewAI tools
github_client.py    # Public GitHub REST API client & URL parser
memory_store.py     # Optional MongoDB Atlas long-term memory store
requirements.txt    # Python 3.12 compatible dependencies
README.md           # Documentation & deployment guide
```

## Features

- **Single CrewAI Agent (`RepositoryAnalystAgent`)** powered by Gemini with automatic exponential backoff and fallback on `429`/`503` errors.
- **Three Real GitHub REST API Tools**:
  1. **Repository Info Tool** — name, description, stars, forks, open issues, owner, and license.
  2. **Language Analyzer Tool** — programming languages, byte counts, and percentage share charts.
  3. **README Reader Tool** — fetches, Base64-decodes, and summarizes repository documentation.
- **Short-Term Memory** using Streamlit `st.session_state`.
- **Optional MongoDB Atlas Long-Term Memory** for persisting analyzed repositories and user preferences (the app runs fully without MongoDB).
- **Agent Activity Panel** displaying live tool executions and timestamps.

## Run Locally (Python 3.12)

```bash
python -m venv venv
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Enter your **Gemini API Key** (from Google AI Studio) in the sidebar. Optionally enter a **MongoDB Atlas URI** to enable long-term persistence.

## Beginner-Friendly Browser Deployment (GitHub → Streamlit Community Cloud)

1. **Create a GitHub repository**
   - Go to [github.com](https://github.com) → click **New** → name it `repopilot-ai` → click **Create repository**.
2. **Upload all 7 files**
   - Click **uploading an existing file** on your new repository page.
   - Drag and drop `app.py`, `agent.py`, `tools.py`, `github_client.py`, `memory_store.py`, `requirements.txt`, and `README.md` directly from the extracted `RepoPilot_AI.zip`.
   - Click **Commit changes**.
3. **Deploy on Streamlit Community Cloud**
   - Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
   - Click **Create app** → select your `repopilot-ai` repository, branch `main`, and main file path `app.py`.
   - Open **Advanced settings** → **Secrets** and add (optional, or enter in the sidebar at runtime):
     ```toml
     GEMINI_API_KEY = "your_gemini_api_key_here"
     # Optional:
     # MONGODB_URI = "mongodb+srv://<user>:<password>@<cluster>.mongodb.net/"
     ```
   - Click **Deploy**.

## Security Notes

- Never hardcode API keys or MongoDB connection strings in source files.
- Always store credentials in Streamlit Community Cloud **Secrets** or enter them in the password-masked sidebar inputs.
