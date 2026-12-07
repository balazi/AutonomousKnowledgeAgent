"""Compose a customer response grounded in retrieved knowledge."""

from __future__ import annotations

import math
from typing import Any


MIN_RELEVANCE = 0.12
AMBIGUITY_RATIO = 0.90


def resolve_ticket(state: dict[str, Any]) -> dict[str, Any]:
    """Draft an answer from the best-matching article without inventing policy."""
    articles = state.get("articles", [])
    if state.get("requires_human"):
        return {
            "response": "",
            "requires_human": True,
            "handoff_reason": state.get("handoff_reason")
            or "This category requires human review.",
            "used_article": articles[0]["title"] if articles else "",
        }

    if not articles:
        return {
            "response": "",
            "requires_human": True,
            "handoff_reason": "No relevant knowledge article was found.",
        }

    article = articles[0]
    account = state.get("customer_context")
    if account and account.get("is_blocked"):
        return {
            "response": "",
            "requires_human": True,
            "handoff_reason": "The matched customer account is blocked and needs review.",
        }

    confidence = state.get("confidence")
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not math.isfinite(confidence)
        or not 0 <= confidence <= 1
    ):
        raise ValueError("A valid knowledge confidence score between 0 and 1 is required.")
    if confidence < MIN_RELEVANCE:
        return {
            "response": "",
            "requires_human": True,
            "handoff_reason": "The best knowledge match is below the confidence threshold.",
        }

    ranking_scores = [candidate.get("ranking_score") for candidate in articles[:2]]
    if any(
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not math.isfinite(score)
        or score <= 0
        for score in ranking_scores
    ):
        raise ValueError("Retrieved articles must have valid positive ranking scores.")
    if len(ranking_scores) > 1 and ranking_scores[1] >= AMBIGUITY_RATIO * ranking_scores[0]:
        return {
            "response": "",
            "requires_human": True,
            "handoff_reason": "Knowledge matches are ambiguous and require human review.",
        }

    response = f"{article['content']}\n\nSource: {article['title']}"
    preferences = state.get("customer_preferences", [])
    if preferences:
        response += f"\n\nI’ll keep your stated preference in mind: {preferences[0]}"
    return {
        "response": response,
        "used_article": article["title"],
        "requires_human": False,
        "handoff_reason": "",
    }


def create_escalation(state: dict[str, Any]) -> dict[str, Any]:
    """Prepare a transparent human-review recommendation and concise summary."""
    issue_type = state.get("issue_type", "unknown")
    reason = state.get("handoff_reason") or "This case needs human review."
    article = state.get("articles", [])
    article_note = f"Relevant article: {article[0]['title']}." if article else ""
    memories = state.get("memory_context", [])
    memory_note = (
        "Related prior support outcome: " + memories[0]["resolution"]
        if memories
        else ""
    )
    summary = " ".join(
        part
        for part in (
            f"Category: {issue_type}.",
            f"Priority: {state.get('priority', 'normal')}.",
            f"Reason: {reason}",
            article_note,
            memory_note,
            f"Customer message: {state.get('ticket_text', '').strip()}",
        )
        if part
    )
    return {
        "response": (
            "I can't safely resolve this automatically. Please route this ticket "
            "to a support teammate for review; no account or payment changes have "
            "been made."
        ),
        "escalation_summary": summary,
        "used_article": article[0]["title"] if article else "",
        "requires_human": True,
    }
