"""Safe support-request operations backed by the local UDA-Hub database."""

from __future__ import annotations

import sqlite3
import uuid
from contextlib import closing
from pathlib import Path
from typing import Any

from agentic.tools.customer_data import customer_key, redact_sensitive_text


_REVIEWABLE_ISSUES = {
    "billing_refund",
    "subscription",
    "safety",
    "account",
    "login",
    "reservation",
    "unknown",
}


def create_support_request(
    email: str,
    issue_type: str,
    summary: str,
    db_path: Path | str,
    account_id: str = "cultpass",
) -> dict[str, Any]:
    """Create a pending human-review request; never execute a refund or account change."""
    if not email.strip():
        raise ValueError("A customer email is required to create a support request.")
    if issue_type not in _REVIEWABLE_ISSUES:
        raise ValueError(f"Unsupported support request issue type: {issue_type}")
    if not summary.strip():
        raise ValueError("A support request summary must not be empty.")

    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Core database not found at {path}. Run `python setup_databases.py` first."
        )
    request_id = str(uuid.uuid4())
    with closing(sqlite3.connect(path)) as connection:
        with connection:
            connection.execute(
                """INSERT INTO support_requests
                   (request_id, account_id, customer_key, issue_type, summary, status)
                   VALUES (?, ?, ?, ?, ?, 'pending_review')""",
                (
                    request_id,
                    account_id,
                    customer_key(email),
                    issue_type,
                    redact_sensitive_text(summary),
                ),
            )
    return {"request_id": request_id, "status": "pending_review"}
