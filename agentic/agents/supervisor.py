"""Routing decisions for the hierarchical UDA-Hub supervisor."""

from __future__ import annotations

from typing import Any


def initial_route(state: dict[str, Any]) -> tuple[str, str]:
    """Route safety cases immediately and verify high-priority customers first."""
    if state.get("issue_type") == "safety":
        return "escalation_agent", state.get("handoff_reason", "Human review required.")
    if state.get("priority") in {"high", "urgent"}:
        return "account_agent", "High-priority case: verify customer context before review."
    return "knowledge_agent", "Ticket category supports automated knowledge retrieval."


def final_route(state: dict[str, Any]) -> tuple[str, str]:
    """Choose escalation or memory persistence after specialist resolution."""
    if state.get("requires_human"):
        return "escalation_agent", state.get("handoff_reason", "Human review required.")
    return "memory_agent", "Grounded response is ready."
