"""Lexical retrieval and optional locally trained latent-vector reranking."""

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
    *,
    retrieval_mode: str = "lexical",
) -> list[dict[str, Any]]:
    """Search the account-specific article corpus and return scored matches."""
    if retrieval_mode not in {"lexical", "hybrid"}:
        raise ValueError("retrieval_mode must be 'lexical' or 'hybrid'.")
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
    for row_index, row in enumerate(rows):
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
                    "_row_index": row_index,
                }
            )
    if retrieval_mode == "hybrid" and matches:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize

        documents = [
            " ".join(sorted(_tokens(f"{row['title']} {row['tags']} {row['content']}")))
            for row in rows
        ]
        vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
        matrix = vectorizer.fit_transform(documents)
        query_vector = vectorizer.transform([" ".join(sorted(query_terms))])
        dimensions = min(6, matrix.shape[0] - 1, matrix.shape[1] - 1)
        if dimensions > 0:
            model = TruncatedSVD(n_components=dimensions, random_state=0)
            article_vectors = normalize(model.fit_transform(matrix))
            query_embedding = normalize(model.transform(query_vector))
            similarities = (article_vectors @ query_embedding.T).ravel()
        else:
            similarities = (matrix @ query_vector.T).toarray().ravel()
        for item in matches:
            item["semantic_score"] = min(1.0, max(0.0, float(similarities[item["_row_index"]])))
            item["ranking_score"] += 0.2 * item["semantic_score"]
    for item in matches:
        del item["_row_index"]
    matches.sort(key=lambda item: (-item["ranking_score"], item["title"]))
    return matches[: max(0, limit)]
