"""Read-only customer lookup and privacy-conscious long-term memory."""

from __future__ import annotations

import hashlib
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any


def customer_key(email: str) -> str:
    """Return a stable pseudonymous key; this does not anonymize the email."""
    normalized = email.strip().lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def lookup_customer(email: str, db_path: Path | str) -> dict[str, Any] | None:
    """Return a customer's subscription and reservation summary, if found."""
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Cultpass database not found at {path}. Run `python setup_databases.py` first."
        )
    with closing(sqlite3.connect(path)) as connection:
        connection.row_factory = sqlite3.Row
        user = connection.execute(
            """SELECT user_id, full_name, email, is_blocked
               FROM users WHERE lower(email) = lower(?)""",
            (email.strip(),),
        ).fetchone()
        if user is None:
            return None

        subscription = connection.execute(
            """SELECT status, tier, monthly_quota
               FROM subscriptions WHERE user_id = ?""",
            (user["user_id"],),
        ).fetchone()
        reservations = connection.execute(
            """SELECT e.title, e.when_at, r.status
               FROM reservations AS r
               JOIN experiences AS e ON e.experience_id = r.experience_id
               WHERE r.user_id = ? ORDER BY e.when_at""",
            (user["user_id"],),
        ).fetchall()

    return {
        "name": user["full_name"],
        "email": user["email"],
        "is_blocked": bool(user["is_blocked"]),
        "subscription": dict(subscription) if subscription else None,
        "reservations": [dict(row) for row in reservations],
    }


def get_subscription_status(email: str, db_path: Path | str) -> dict[str, Any] | None:
    """Return a customer's current subscription details."""
    customer = lookup_customer(email, db_path)
    if customer is None:
        return None
    return customer["subscription"]


def list_customer_reservations(email: str, db_path: Path | str) -> list[dict[str, str]] | None:
    """Return a customer's reservations, or None when the customer is unknown."""
    customer = lookup_customer(email, db_path)
    if customer is None:
        return None
    return customer["reservations"]


def redact_sensitive_text(text: str) -> str:
    """Redact common direct identifiers before storing a local interaction summary."""
    redacted = re.sub(
        r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
        "[redacted email]",
        text,
        flags=re.IGNORECASE,
    )
    redacted = re.sub(r"\b(?:\d[ -]*?){13,19}\b", "[redacted number]", redacted)
    return re.sub(r"(?<!\w)\+?\d[\d(). -]{7,}\d(?!\w)", "[redacted phone]", redacted)


def find_memories(
    email: str,
    query: str,
    db_path: Path | str,
    account_id: str = "cultpass",
    limit: int = 3,
) -> list[dict[str, str]]:
    """Find keyword-relevant prior outcomes for this customer only."""
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Core database not found at {path}. Run `python setup_databases.py` first."
        )
    query_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    if not query_terms:
        return []

    with closing(sqlite3.connect(path)) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """SELECT issue_type, customer_message, resolution, preference, created_at
               FROM conversation_memories
               WHERE account_id = ? AND customer_key = ?
               ORDER BY memory_id DESC""",
            (account_id, customer_key(email)),
        ).fetchall()

    ranked: list[tuple[int, dict[str, str]]] = []
    for row in rows:
        item = {
            "issue_type": row["issue_type"],
            "customer_message": row["customer_message"],
            "resolution": row["resolution"],
            "preference": row["preference"],
            "created_at": row["created_at"],
        }
        terms = set(
            re.findall(
                r"[a-z0-9]+",
                f"{item['issue_type']} {item['customer_message']} {item['resolution']}".lower(),
            )
        )
        overlap = len(query_terms & terms)
        if overlap:
            ranked.append((overlap, item))
    ranked.sort(key=lambda pair: -pair[0])
    return [item for _, item in ranked[: max(0, limit)]]


def get_customer_preferences(
    email: str,
    db_path: Path | str,
    account_id: str = "cultpass",
) -> list[str]:
    """Return the most recent explicit preferences for one customer."""
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Core database not found at {path}. Run `python setup_databases.py` first."
        )
    with closing(sqlite3.connect(path)) as connection:
        rows = connection.execute(
            """SELECT preference FROM conversation_memories
               WHERE account_id = ? AND customer_key = ? AND preference != ''
               ORDER BY memory_id DESC LIMIT 5""",
            (account_id, customer_key(email)),
        ).fetchall()
    return list(dict.fromkeys(row[0] for row in rows))


def save_memory(
    email: str,
    issue_type: str,
    resolution: str,
    db_path: Path | str,
    account_id: str = "cultpass",
    customer_message: str = "",
    preference: str = "",
) -> None:
    """Store a redacted interaction, response, and optional explicit preference."""
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Core database not found at {path}. Run `python setup_databases.py` first."
        )
    if not email.strip() or not issue_type.strip() or not resolution.strip():
        return
    with closing(sqlite3.connect(path)) as connection:
        with connection:
            connection.execute(
                """INSERT INTO conversation_memories
                   (account_id, customer_key, issue_type, customer_message, resolution, preference)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    account_id,
                    customer_key(email),
                    issue_type,
                    redact_sensitive_text(customer_message),
                    resolution,
                    preference,
                ),
            )
