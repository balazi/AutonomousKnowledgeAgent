"""Knowledge specialist agent."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agentic.tools.knowledge import search_articles


def run_knowledge_agent(
    ticket_text: str,
    core_db_path: Path | str,
    account_id: str = "cultpass",
    *,
    retrieval_mode: str = "lexical",
) -> dict[str, Any]:
    """Retrieve account-scoped articles for the current ticket."""
    articles = search_articles(ticket_text, core_db_path, account_id, retrieval_mode=retrieval_mode)
    return {
        "articles": articles,
        "confidence": articles[0]["score"] if articles else 0.0,
    }
