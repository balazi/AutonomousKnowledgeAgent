"""Lexical knowledge-base retrieval with transparent relevance scores."""

from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any


_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could",
    "do", "does", "for", "from", "get", "have", "how", "i", "in", "is", "it",
    "me", "my", "of", "on", "or", "please", "the", "this", "to", "was", "what",
    "when", "where", "why", "with", "you", "your", "can't", "cannot",
    "account", "cant",
}
_SYNONYMS = {
    "logged": "login",
    "logging": "login",
    "log": "login",
    "signin": "login",
    "signed": "login",
    "booking": "reservation",
    "bookings": "reservation",
    "book": "reservation",
    "reserve": "reservation",
    "reserved": "reservation",
    "cancelled": "cancel",
    "cancellation": "cancel",
    "charges": "charge",
    "charged": "charge",
    "payments": "payment",
    "fees": "fee",
}


def _tokens(text: str) -> set[str]:
    return {
        _SYNONYMS.get(token, token)
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if token not in _STOP_WORDS and len(token) > 1
    }


def search_articles(
    query: str,
    db_path: Path | str,
    account_id: str = "cultpass",
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Search the account-specific article corpus and return scored matches."""
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Core database not found at {path}. Run `python setup_databases.py` first."
        )
    query_terms = _tokens(query)
    if not query_terms:
        return []

    with closing(sqlite3.connect(path)) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """SELECT title, content, tags FROM knowledge
               WHERE account_id = ? ORDER BY title""",
            (account_id,),
        ).fetchall()

    matches: list[dict[str, Any]] = []
    for row in rows:
        title_terms = _tokens(row["title"])
        tag_terms = _tokens(row["tags"])
        content_terms = _tokens(row["content"])
        weighted_overlap = (
            3 * len(query_terms & title_terms)
            + 2 * len(query_terms & tag_terms)
            + len(query_terms & content_terms)
        )
        score = weighted_overlap / (3 * len(query_terms))
        if score > 0:
            matches.append(
                {
                    "title": row["title"],
                    "content": row["content"],
                    "tags": row["tags"],
                    "score": min(score, 1.0),
                    "ranking_score": score,
                }
            )
    matches.sort(key=lambda item: (-item["ranking_score"], item["title"]))
    return matches[: max(0, limit)]
