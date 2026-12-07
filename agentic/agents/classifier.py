"""Deterministic ticket classification and escalation policy."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any


_INTENTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "safety",
        ("unsafe", "emergency", "injury", "harassment", "threat", "danger"),
    ),
    (
        "billing_refund",
        ("refund", "chargeback", "charged", "charge", "payment", "billing", "invoice"),
    ),
    (
        "login",
        ("login", "log in", "sign in", "password", "locked out", "can't access", "cannot access"),
    ),
    (
        "reservation",
        ("reservation", "reserve", "booking", "book", "qr code", "check in", "check-in"),
    ),
    (
        "subscription",
        ("subscription", "membership", "cancel my plan", "pause my plan", "quota", "renewal"),
    ),
    (
        "accessibility",
        ("accessibility", "wheelchair", "accommodation", "accessible"),
    ),
    (
        "technical",
        ("app error", "error message", "crash", "bug", "not loading", "technical issue"),
    ),
    (
        "account",
        ("change my email", "update my email", "profile", "delete my data", "privacy"),
    ),
)

_URGENT_WORDS = ("urgent", "asap", "immediately", "today", "unsafe", "emergency")
OVERDUE_AFTER = timedelta(hours=48)


def classify_ticket(
    ticket_text: str,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a stable category, priority, and handoff flag for a ticket."""
    ticket_metadata = metadata or {}
    received_at = ticket_metadata.get("received_at")
    is_overdue = False
    if "received_at" in ticket_metadata:
        if not isinstance(received_at, str):
            raise ValueError("metadata.received_at must be an ISO 8601 string.")
        try:
            received = datetime.fromisoformat(received_at.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError("metadata.received_at must be an ISO 8601 string.") from error
        if received.tzinfo is None:
            received = received.replace(tzinfo=timezone.utc)
        now = datetime.now(timezone.utc)
        if received > now:
            raise ValueError("metadata.received_at must not be in the future.")
        is_overdue = now - received >= OVERDUE_AFTER

    tags = ticket_metadata.get("tags", [])
    if isinstance(tags, str):
        tags = [tag.strip() for tag in tags.split(",") if tag.strip()]
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        raise ValueError("metadata.tags must be a string or a list of strings.")

    normalized = " ".join(f"{ticket_text} {' '.join(tags)}".lower().split())
    issue_type = "unknown"
    for category, phrases in _INTENTS:
        if any(phrase in normalized for phrase in phrases):
            issue_type = category
            break

    priority_rank = {"low": 0, "normal": 1, "medium": 1, "high": 2, "urgent": 3}
    text_priority = "high" if any(word in normalized for word in _URGENT_WORDS) else "normal"
    if "emergency" in normalized or "unsafe" in normalized:
        text_priority = "urgent"
    metadata_priority = str(ticket_metadata.get("urgency", "normal")).lower()
    if metadata_priority not in priority_rank:
        raise ValueError("metadata.urgency must be low, normal, medium, high, or urgent.")
    priority = max(
        (text_priority, metadata_priority),
        key=lambda item: priority_rank[item],
    )
    if issue_type == "safety":
        priority = "urgent"
    elif is_overdue and priority_rank[priority] < priority_rank["high"]:
        priority = "high"

    complexity = str(ticket_metadata.get("complexity", "normal")).lower()
    if complexity not in {"low", "normal", "medium", "high", "complex"}:
        raise ValueError("metadata.complexity must be low, normal, medium, high, or complex.")

    handoff_reasons = {
        "safety": "Safety-related messages require immediate human review.",
        "billing_refund": "Payment and refund decisions require support review.",
        "unknown": "No supported topic could be confidently identified.",
    }
    if complexity in {"high", "complex"}:
        handoff_reason = "High-complexity tickets require human review."
    else:
        handoff_reason = handoff_reasons.get(issue_type, "")
    if priority in {"high", "urgent"} and not handoff_reason:
        handoff_reason = (
            "Ticket received at least 48 hours ago requires human review."
            if is_overdue
            else f"{priority.title()} ticket priority requires human review."
        )
    return {
        "issue_type": issue_type,
        "priority": priority,
        "complexity": complexity,
        "is_overdue": is_overdue,
        "requires_human": bool(handoff_reason),
        "handoff_reason": handoff_reason,
    }
