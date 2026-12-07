"""Long-term interaction and customer-preference memory specialist."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from agentic.tools.customer_data import (
    find_memories,
    get_customer_preferences,
    save_memory,
)


def recall_customer_memory(
    email: str,
    ticket_text: str,
    core_db_path: Path | str,
    account_id: str = "cultpass",
) -> dict[str, Any]:
    """Recall similar prior interactions and explicit preferences."""
    return {
        "memory_context": find_memories(email, ticket_text, core_db_path, account_id),
        "customer_preferences": get_customer_preferences(email, core_db_path, account_id),
    }


def extract_preference(ticket_text: str) -> str:
    """Capture only explicit contact preferences; do not infer them."""
    text = ticket_text.lower()
    if "email" in text and any(
        phrase in text for phrase in ("prefer", "rather than", "instead of", "no calls", "don't call")
    ):
        return "Prefers email contact."
    if any(phrase in text for phrase in ("text me", "prefer text", "by text message")):
        return "Prefers text-message contact."
    if re.search(r"\b(?:do not|don't|never) call me\b", text):
        return "Do not contact by phone."
    return ""


def remember_interaction(
    *,
    email: str,
    issue_type: str,
    ticket_text: str,
    response: str,
    core_db_path: Path | str,
    account_id: str = "cultpass",
) -> str:
    """Persist a redacted interaction and any newly explicit preference."""
    preference = extract_preference(ticket_text)
    save_memory(
        email,
        issue_type,
        response,
        core_db_path,
        account_id,
        customer_message=ticket_text,
        preference=preference,
    )
    return preference
