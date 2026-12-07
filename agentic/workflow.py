"""LangGraph orchestration for the hierarchical UDA-Hub support team."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NotRequired, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agentic.agents.account_agent import run_account_agent
from agentic.agents.classifier import classify_ticket
from agentic.agents.escalation_agent import run_escalation_agent
from agentic.agents.knowledge_agent import run_knowledge_agent
from agentic.agents.memory_agent import recall_customer_memory, remember_interaction
from agentic.agents.resolver import resolve_ticket
from agentic.agents.supervisor import final_route, initial_route
from agentic.tools.observability import DEFAULT_LOG_PATH, log_event


ROOT = Path(__file__).resolve().parents[1]
CORE_DB = ROOT / "data" / "core" / "udahub.db"
EXTERNAL_DB = ROOT / "data" / "external" / "cultpass.db"
MIN_RELEVANCE = 0.12


class TicketState(TypedDict):
    ticket_text: str
    thread_id: NotRequired[str]
    ticket_id: NotRequired[str]
    customer_email: NotRequired[str]
    account_id: NotRequired[str]
    metadata: NotRequired[dict[str, Any]]
    issue_type: NotRequired[str]
    priority: NotRequired[str]
    complexity: NotRequired[str]
    requires_human: NotRequired[bool]
    handoff_reason: NotRequired[str]
    articles: NotRequired[list[dict[str, Any]]]
    confidence: NotRequired[float]
    customer_context: NotRequired[dict[str, Any] | None]
    memory_context: NotRequired[list[dict[str, Any]]]
    customer_preferences: NotRequired[list[str]]
    response: NotRequired[str]
    escalation_summary: NotRequired[str]
    used_article: NotRequired[str]
    support_request: NotRequired[dict[str, Any]]
    phase: NotRequired[str]
    next_agent: NotRequired[str]
    route_reason: NotRequired[str]


def create_workflow(
    core_db_path: Path | str = CORE_DB,
    external_db_path: Path | str = EXTERNAL_DB,
    checkpointer: Any | None = None,
    log_path: Path | str = DEFAULT_LOG_PATH,
):
    """Build and compile a hierarchical StateGraph of specialized agents."""
    core_path = Path(core_db_path)
    external_path = Path(external_db_path)

    def emit(state: TicketState, event: str, **fields: Any) -> None:
        metadata = state.get("metadata", {})
        log_event(
            event,
            log_path=log_path,
            thread_id=state.get("thread_id", ""),
            ticket_id=state.get("ticket_id", ""),
            account_id=state.get("account_id", "cultpass"),
            channel=metadata.get("channel", ""),
            urgency=metadata.get("urgency", ""),
            received_at=metadata.get("received_at", ""),
            **fields,
        )

    def classify_node(state: TicketState) -> dict[str, Any]:
        ticket_text = state.get("ticket_text", "")
        if not ticket_text.strip():
            raise ValueError("ticket_text must not be empty.")
        raw_metadata = state.get("metadata") or {}
        if not isinstance(raw_metadata, dict):
            raise ValueError("metadata must be an object.")
        metadata = dict(raw_metadata)
        metadata.setdefault(
            "received_at",
            datetime.now(timezone.utc).isoformat(),
        )
        received_at = metadata["received_at"]
        if not isinstance(received_at, str):
            raise ValueError("metadata.received_at must be an ISO 8601 string.")
        try:
            datetime.fromisoformat(received_at.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError("metadata.received_at must be an ISO 8601 string.") from error
        ticket_id = state.get("ticket_id") or str(uuid.uuid4())
        classification = classify_ticket(ticket_text, metadata)
        emit(
            {**state, "metadata": metadata, "ticket_id": ticket_id},
            "agent.completed",
            agent="classifier",
            issue_type=classification["issue_type"],
            priority=classification["priority"],
            complexity=classification["complexity"],
            outcome="classified",
        )
        return {
            **classification,
            "metadata": metadata,
            "ticket_id": ticket_id,
            "articles": [],
            "confidence": 0.0,
            "customer_context": None,
            "memory_context": [],
            "customer_preferences": [],
            "response": "",
            "escalation_summary": "",
            "used_article": "",
            "support_request": {},
            "phase": "classified",
        }

    def supervisor_node(state: TicketState) -> dict[str, Any]:
        if state.get("phase") == "classified":
            destination, reason = initial_route(state)
        else:
            destination, reason = final_route(state)
        emit(
            state,
            "route.selected",
            agent="supervisor",
            destination=destination,
            reason=reason,
            issue_type=state.get("issue_type", "unknown"),
            priority=state.get("priority", "normal"),
        )
        return {"next_agent": destination, "route_reason": reason, "phase": "supervised"}

    def knowledge_node(state: TicketState) -> dict[str, Any]:
        metadata = state.get("metadata", {})
        tags = metadata.get("tags", [])
        if isinstance(tags, str):
            tags = [tag.strip() for tag in tags.split(",") if tag.strip()]
        query = " ".join([state["ticket_text"], *tags])
        result = run_knowledge_agent(
            query,
            core_path,
            state.get("account_id", "cultpass"),
        )
        emit(
            state,
            "tool.completed",
            agent="knowledge_agent",
            tool="search_articles",
            result_count=len(result["articles"]),
            top_score=result["confidence"],
            outcome="matched" if result["articles"] else "no_match",
        )
        emit(
            state,
            "agent.completed",
            agent="knowledge_agent",
            result_count=len(result["articles"]),
            outcome="retrieved" if result["articles"] else "no_match",
        )
        return result

    def account_node(state: TicketState) -> dict[str, Any]:
        email = state.get("customer_email", "").strip()
        if not email:
            emit(state, "agent.completed", agent="account_agent", outcome="not_requested")
            return {"customer_context": None}
        customer = run_account_agent(email, external_path)
        emit(
            state,
            "tool.completed",
            agent="account_agent",
            tool="lookup_customer",
            outcome="found" if customer else "not_found",
        )
        if customer:
            emit(
                state,
                "tool.completed",
                agent="account_agent",
                tool="get_subscription_status",
                outcome="found" if customer.get("subscription") else "not_found",
            )
            emit(
                state,
                "tool.completed",
                agent="account_agent",
                tool="list_customer_reservations",
                result_count=len(customer.get("reservations", [])),
                outcome="completed",
            )
        emit(
            state,
            "agent.completed",
            agent="account_agent",
            outcome="found" if customer else "not_found",
        )
        return {"customer_context": customer}

    def memory_recall_node(state: TicketState) -> dict[str, Any]:
        email = state.get("customer_email", "").strip()
        if not email or not state.get("customer_context"):
            return {"memory_context": [], "customer_preferences": []}
        result = recall_customer_memory(
            email,
            state["ticket_text"],
            core_path,
            state.get("account_id", "cultpass"),
        )
        emit(
            state,
            "tool.completed",
            agent="memory_agent",
            tool="recall_customer_memory",
            result_count=len(result["memory_context"]),
            preference_count=len(result["customer_preferences"]),
            outcome="completed",
        )
        return result

    def resolver_node(state: TicketState) -> dict[str, Any]:
        result = resolve_ticket(state)
        if (
            not result.get("requires_human")
            and state.get("confidence", 0.0) < MIN_RELEVANCE
        ):
            result.update(
                requires_human=True,
                handoff_reason="The best knowledge match is below the confidence threshold.",
                response="",
            )
        emit(
            state,
            "agent.completed",
            agent="resolver",
            outcome="escalate" if result.get("requires_human") else "resolved",
            confidence=state.get("confidence", 0.0),
            article=result.get("used_article", ""),
        )
        return {**result, "phase": "resolved"}

    def escalation_node(state: TicketState) -> dict[str, Any]:
        result = run_escalation_agent(state, core_db_path=core_path)
        request = result.get("support_request")
        if request:
            emit(
                state,
                "tool.completed",
                agent="escalation_agent",
                tool="create_support_request",
                request_id=request["request_id"],
                status=request["status"],
                outcome="queued_for_human_review",
            )
        emit(
            state,
            "agent.completed",
            agent="escalation_agent",
            outcome="queued_for_human_review" if request else "handoff_recommended",
        )
        return result

    def memory_store_node(state: TicketState) -> dict[str, Any]:
        email = state.get("customer_email", "").strip()
        preference = ""
        if email and state.get("customer_context") and state.get("response"):
            preference = remember_interaction(
                email=email,
                issue_type=state.get("issue_type", "unknown"),
                ticket_text=state["ticket_text"],
                response=state["response"],
                core_db_path=core_path,
                account_id=state.get("account_id", "cultpass"),
            )
            emit(
                state,
                "tool.completed",
                agent="memory_agent",
                tool="store_interaction",
                outcome="stored",
                preference_recorded=bool(preference),
            )
        outcome = "escalated" if state.get("requires_human") else "resolved"
        emit(
            state,
            "workflow.completed",
            outcome=outcome,
            issue_type=state.get("issue_type", "unknown"),
            confidence=state.get("confidence", 0.0),
            article=state.get("used_article", ""),
            support_request_id=state.get("support_request", {}).get("request_id", ""),
        )
        return {"stored_preference": preference}

    def route_after_supervisor(state: TicketState) -> str:
        return state["next_agent"]

    graph = StateGraph(TicketState)
    graph.add_node("classifier", classify_node)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("knowledge_agent", knowledge_node)
    graph.add_node("account_agent", account_node)
    graph.add_node("memory_recall", memory_recall_node)
    graph.add_node("resolver", resolver_node)
    graph.add_node("escalation_agent", escalation_node)
    graph.add_node("memory_agent", memory_store_node)
    graph.add_edge(START, "classifier")
    graph.add_edge("classifier", "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "knowledge_agent": "knowledge_agent",
            "account_agent": "account_agent",
            "escalation_agent": "escalation_agent",
            "memory_agent": "memory_agent",
        },
    )
    graph.add_edge("knowledge_agent", "account_agent")
    graph.add_edge("account_agent", "memory_recall")
    graph.add_edge("memory_recall", "resolver")
    graph.add_edge("resolver", "supervisor")
    graph.add_edge("escalation_agent", "memory_agent")
    graph.add_edge("memory_agent", END)
    return graph.compile(checkpointer=checkpointer or MemorySaver())


orchestrator = create_workflow()
