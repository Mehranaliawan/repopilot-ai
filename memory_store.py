"""Optional MongoDB Atlas Long-Term Memory store for RepoPilot AI.

The application works seamlessly without MongoDB configured. When a valid
MONGODB_URI is provided (via environment variable, Streamlit secrets, or
the sidebar input), analyzed repositories and user preferences are persisted.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any


class MemoryStore:
    """Optional MongoDB Atlas persistence layer with graceful fallback."""

    def __init__(self, uri: str | None = None, db_name: str = "repopilot_ai") -> None:
        self.uri = (uri if uri is not None else os.getenv("MONGODB_URI", "")).strip()
        self.db_name = db_name
        self.connected = False
        self.status_message = "Disabled (running with Short-Term Session Memory only)"
        self._client: Any = None
        self._db: Any = None

        if self.uri:
            self._connect()

    def _connect(self) -> None:
        try:
            from pymongo import MongoClient

            client = MongoClient(self.uri, serverSelectionTimeoutMS=5000)
            client.admin.command("ping")
            self._client = client
            self._db = client[self.db_name]
            self.connected = True
            self.status_message = "Connected to MongoDB Atlas"
        except ImportError:
            self.connected = False
            self.status_message = "pymongo is not installed; using Session Memory only."
        except Exception as exc:
            self.connected = False
            self.status_message = f"MongoDB unavailable ({type(exc).__name__}); using Session Memory only."

    def save_analysis(
        self,
        repo_full_name: str,
        repo_url: str,
        summary: str,
        stats: dict[str, Any],
        languages: dict[str, Any],
    ) -> bool:
        """Upsert an analyzed repository summary into MongoDB Atlas."""
        if not self.connected or self._db is None:
            return False
        try:
            now = datetime.now(timezone.utc).isoformat()
            self._db.analyzed_repos.update_one(
                {"repo_full_name": repo_full_name},
                {
                    "$set": {
                        "repo_full_name": repo_full_name,
                        "repo_url": repo_url,
                        "summary": summary,
                        "stats": stats,
                        "languages": languages,
                        "updated_at": now,
                    }
                },
                upsert=True,
            )
            return True
        except Exception:
            return False

    def get_recent_analyses(self, limit: int = 8) -> list[dict[str, Any]]:
        """Return recently analyzed repositories from MongoDB Atlas."""
        if not self.connected or self._db is None:
            return []
        try:
            cursor = (
                self._db.analyzed_repos.find({}, {"_id": 0})
                .sort("updated_at", -1)
                .limit(limit)
            )
            return list(cursor)
        except Exception:
            return []

    def save_preference(self, key: str, value: Any, user_id: str = "default") -> bool:
        """Persist a single user preference in MongoDB Atlas."""
        if not self.connected or self._db is None:
            return False
        try:
            self._db.user_preferences.update_one(
                {"user_id": user_id},
                {
                    "$set": {
                        f"preferences.{key}": value,
                        "updated_at": datetime.now(timezone.utc).isoformat(),
                    }
                },
                upsert=True,
            )
            return True
        except Exception:
            return False

    def get_preferences(self, user_id: str = "default") -> dict[str, Any]:
        """Retrieve saved user preferences."""
        if not self.connected or self._db is None:
            return {}
        try:
            doc = self._db.user_preferences.find_one({"user_id": user_id}, {"_id": 0})
            return (doc or {}).get("preferences", {})
        except Exception:
            return {}
