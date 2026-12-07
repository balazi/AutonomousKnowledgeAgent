"""LangGraph orchestration for the hierarchical UDA-Hub support team."""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from operator import add
from pathlib import Path
from typing import Annotated, Any, NotRequired, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agentic.agents.account_agent import run_account_agent
from agentic.agents.classifier import classify_ticket
from agentic.agents.escalation_agent import run_escalation_agent
from agentic.agents.knowledge_agent import run_knowledge_agent
from agentic.agents.memory_agent import recall_customer_memory, remember_interaction
from agentic.agents.resolver import resolve_ticket
from agentic.agents.supervisor import final_route, initial_route
from agentic.tools.customer_data import customer_key
from agentic.tools.observability import DEFAULT_LOG_PATH, log_event


ROOT = Path(__file__).resolve().parents[1]
CORE_DB = ROOT / "data" / "core" / "udahub.db"
EXTERNAL_DB = ROOT / "data" / "external" / "cultpass.db"
_FOLLOW_UP = re.compile(r"\b(?:it|its|this|that|these|those|them|what about|how about)\b", re.I)
_CONTEXT_CATEGORY = {
    "subscription": "subscription",
    "reservation": "reservation",
    "login": "login",
    "accessibility": "accessibility",
    "technical": "technical issue",
    "account": "profile",
}


class ThreadMessage(TypedDict):
    role: str
    agent: str
    content: str
    ticket_id: str
    account_id: str
    customer_key: str


class ToolUsage(TypedDict):
    agent: str
    tool: str
    outcome: str
    ticket_id: str


class TicketState(TypedDict):
    ticket_text: str
    messages: Annotated[list[ThreadMessage], add]
    tool_usage: Annotated[list[ToolUsage], add]
    thread_id: NotRequired[str]
    ticket_id: NotRequired[str]
    context_used: NotRequired[bool]
    contextual_ticket_text: NotRequired[str]
    customer_email: NotRequired[str]
    account_id: NotRequired[str]
    metadata: NotRequired[dict[str, Any]]
    issue_type: NotRequired[str]
    priority: NotRequired[str]
    complexity: NotRequired[str]
    is_overdue: NotRequired[bool]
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
    *,
    retrieval_mode: str = "lexical",
):
    """Build and compile a hierarchical StateGraph of specialized agents."""
    if retrieval_mode not in {"lexical", "hybrid"}:
        raise ValueError("retrieval_mode must be 'lexical' or 'hybrid'.")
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

    def message(state: TicketState, role: str, agent: str, content: str) -> ThreadMessage:
        return {
            "role": role,
            "agent": agent,
            "content": content,
            "ticket_id": state.get("ticket_id", ""),
            "account_id": state.get("account_id", "cultpass"),
            "customer_key": customer_key(state["customer_email"]) if state.get("customer_email", "").strip() else "",
        }

    def tool_usage(state: TicketState, agent: str, tool: str, outcome: str) -> ToolUsage:
        return {
            "agent": agent,
            "tool": tool,
            "outcome": outcome,
            "ticket_id": state.get("ticket_id", ""),
        }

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
        ticket_id = state.get("ticket_id") or str(uuid.uuid4())
        classification = classify_ticket(ticket_text, metadata)
        context_used = False
        contextual_text = ticket_text
        previous_user = next(
            (item for item in reversed(state.get("messages", [])) if item["role"] == "user"),
            None,
        )
        previous_reply = next(
            (item for item in reversed(state.get("messages", [])) if item["role"] == "assistant"),
            None,
        )
        current_customer = customer_key(state["customer_email"]) if state.get("customer_email", "").strip() else ""
        previous_topic = _CONTEXT_CATEGORY.get(state.get("issue_type", ""))
        if (
            classification["issue_type"] == "unknown"
            and _FOLLOW_UP.search(ticket_text)
            and previous_user
            and previous_reply
            and previous_reply["ticket_id"] == previous_user["ticket_id"]
            and previous_user.get("account_id") == state.get("account_id", "cultpass")
            and previous_user.get("customer_key") == current_customer
            and previous_topic
            and not state.get("requires_human", True)
        ):
            classification = classify_ticket(f"{ticket_text} {previous_topic}", metadata)
            contextual_text = f"{ticket_text} {previous_topic}"
            context_used = True
        emit(
            {**state, "metadata": metadata, "ticket_id": ticket_id},
            "agent.completed",
            agent="classifier",
            issue_type=classification["issue_type"],
            priority=classification["priority"],
            complexity=classification["complexity"],
            is_overdue=classification["is_overdue"],
            context_used=context_used,
            outcome="classified",
        )
        return {
            **classification,
            "metadata": metadata,
            "ticket_id": ticket_id,
            "context_used": context_used,
            "contextual_ticket_text": contextual_text,
            "messages": [
                message({**state, "ticket_id": ticket_id}, "user", "", ticket_text),
                message(
                    {**state, "ticket_id": ticket_id},
                    "agent",
                    "classifier",
                    f"Category: {classification['issue_type']}; priority: {classification['priority']}.",
                ),
            ],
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
        return {
            "next_agent": destination,
            "route_reason": reason,
            "phase": "supervised",
            "messages": [
                message(state, "agent", "supervisor", f"Route to {destination}: {reason}")
            ],
        }

    def knowledge_node(state: TicketState) -> dict[str, Any]:
        metadata = state.get("metadata", {})
        tags = metadata.get("tags", [])
        if isinstance(tags, str):
            tags = [tag.strip() for tag in tags.split(",") if tag.strip()]
        query = " ".join([state["contextual_ticket_text"], *tags])
        result = run_knowledge_agent(
            query,
            core_path,
            state.get("account_id", "cultpass"),
            retrieval_mode=retrieval_mode,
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
        outcome = "matched" if result["articles"] else "no_match"
        return {
            **result,
            "messages": [
                message(state, "agent", "knowledge_agent", f"Knowledge search: {outcome}.")
            ],
            "tool_usage": [tool_usage(state, "knowledge_agent", "search_articles", outcome)],
        }

    def account_node(state: TicketState) -> dict[str, Any]:
        email = state.get("customer_email", "").strip()
        if not email:
            emit(state, "agent.completed", agent="account_agent", outcome="not_requested")
            return {
                "customer_context": None,
                "messages": [message(state, "agent", "account_agent", "Account lookup not requested.")],
            }
        customer = run_account_agent(email, external_path)
        usage = [
            tool_usage(
                state, "account_agent", "lookup_customer", "found" if customer else "not_found"
            )
        ]
        emit(
            state,
            "tool.completed",
            agent="account_agent",
            tool="lookup_customer",
            outcome="found" if customer else "not_found",
        )
        if customer:
            usage.extend([
                tool_usage(
                    state, "account_agent", "get_subscription_status",
                    "found" if customer.get("subscription") else "not_found",
                ),
                tool_usage(state, "account_agent", "list_customer_reservations", "completed"),
            ])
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
        return {
            "customer_context": customer,
            "messages": [
                message(
                    state, "agent", "account_agent",
                    f"Account lookup: {'found' if customer else 'not_found'}.",
                )
            ],
            "tool_usage": usage,
        }

    def memory_recall_node(state: TicketState) -> dict[str, Any]:
        email = state.get("customer_email", "").strip()
        if not email or not state.get("customer_context"):
            return {"memory_context": [], "customer_preferences": []}
        result = recall_customer_memory(
            email,
            state["contextual_ticket_text"],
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
        return {
            **result,
            "messages": [message(state, "agent", "memory_agent", "Customer memory recalled.")],
            "tool_usage": [
                tool_usage(state, "memory_agent", "find_memories", "completed"),
                tool_usage(state, "memory_agent", "get_customer_preferences", "completed"),
            ],
        }

    def resolver_node(state: TicketState) -> dict[str, Any]:
        result = resolve_ticket(state)
        emit(
            state,
            "agent.completed",
            agent="resolver",
            outcome="escalate" if result.get("requires_human") else "resolved",
            confidence=state.get("confidence", 0.0),
            article=result.get("used_article", ""),
        )
        outcome = "escalate" if result.get("requires_human") else "resolved"
        return {
            **result,
            "phase": "resolved",
            "messages": [message(state, "agent", "resolver", f"Resolution decision: {outcome}.")],
        }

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
        usage = []
        if request:
            usage.append(tool_usage(
                state, "escalation_agent", "create_support_request", "queued_for_human_review"
            ))
        return {
            **result,
            "messages": [message(state, "agent", "escalation_agent", "Human handoff prepared.")],
            "tool_usage": usage,
        }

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
        usage = []
        if email and state.get("customer_context") and state.get("response"):
            usage.append(tool_usage(state, "memory_agent", "save_memory", "stored"))
        return {
            "stored_preference": preference,
            "messages": [
                message(
                    state, "assistant",
                    "escalation_agent" if state.get("requires_human") else "resolver",
                    state["response"],
                )
            ],
            "tool_usage": usage,
        }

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
