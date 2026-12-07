from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
import uuid
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from agentic.agents.classifier import classify_ticket
from agentic.agents.resolver import MIN_RELEVANCE, resolve_ticket
from agentic.tools.customer_data import (
    find_memories,
    get_customer_preferences,
    get_subscription_status,
    list_customer_reservations,
    lookup_customer,
)
from agentic.tools.knowledge import search_articles
from agentic.workflow import create_workflow
from setup_databases import (
    EXTERNAL_DIR,
    initialize_core_database,
    initialize_databases,
)


class UdaHubWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.core_db = root / "core.db"
        self.external_db = root / "external.db"
        self.log_path = root / "logs" / "events.jsonl"
        self.article_count = initialize_databases(self.core_db, self.external_db)
        self.graph = create_workflow(
            self.core_db,
            self.external_db,
            log_path=self.log_path,
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def invoke(self, text: str, email: str = "", thread_id: str = "test-thread"):
        return self.graph.invoke(
            {
                "ticket_text": text,
                "customer_email": email,
                "thread_id": thread_id,
                "ticket_id": f"{thread_id}-{uuid.uuid4().hex}",
            },
            config={"configurable": {"thread_id": thread_id}},
        )

    def test_seed_contains_at_least_fourteen_articles(self) -> None:
        with (EXTERNAL_DIR / "cultpass_articles.jsonl").open(encoding="utf-8") as source:
            articles = [json.loads(line) for line in source if line.strip()]
        self.assertGreaterEqual(len(articles), 14)
        self.assertEqual(self.article_count, len(articles))

    def test_core_database_has_required_ticket_tables(self) -> None:
        with closing(sqlite3.connect(self.core_db)) as connection:
            tables = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
        self.assertTrue(
            {
                "accounts",
                "users",
                "tickets",
                "ticket_metadata",
                "ticket_messages",
                "knowledge",
            }.issubset(tables)
        )

    def test_setup_migrates_prior_memory_table(self) -> None:
        old_db = Path(self.temp_dir.name) / "old-core.db"
        with closing(sqlite3.connect(old_db)) as connection:
            with connection:
                connection.execute(
                    """CREATE TABLE conversation_memories (
                       memory_id INTEGER PRIMARY KEY AUTOINCREMENT,
                       account_id TEXT NOT NULL,
                       customer_key TEXT NOT NULL,
                       issue_type TEXT NOT NULL,
                       resolution TEXT NOT NULL,
                       created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                    )"""
                )
        initialize_core_database(old_db)
        with closing(sqlite3.connect(old_db)) as connection:
            columns = {
                row[1]
                for row in connection.execute(
                    "PRAGMA table_info(conversation_memories)"
                )
            }
        self.assertTrue({"customer_message", "preference"}.issubset(columns))

    def test_retrieval_finds_login_article_for_login_issue(self) -> None:
        results = search_articles("I cannot log in after resetting my password", self.core_db)
        self.assertTrue(results)
        self.assertEqual(results[0]["title"], "Troubleshooting Login and Password Reset")

    def test_hybrid_retrieval_reranks_lexical_candidates_without_inventing_matches(self) -> None:
        lexical = search_articles("reservation attendance", self.core_db, limit=10)
        hybrid = search_articles(
            "reservation attendance", self.core_db, limit=10, retrieval_mode="hybrid"
        )
        lexical_titles = [item["title"] for item in lexical]
        hybrid_titles = [item["title"] for item in hybrid]
        self.assertEqual(set(lexical_titles), set(hybrid_titles))
        title = "What's Included in a CultPass Subscription"
        self.assertLess(hybrid_titles.index(title), lexical_titles.index(title))
        lexical_by_title = {item["title"]: item for item in lexical}
        for item in hybrid:
            self.assertEqual(item["score"], lexical_by_title[item["title"]]["score"])
            self.assertGreaterEqual(item["semantic_score"], 0)
            self.assertLessEqual(item["semantic_score"], 1.000001)
        self.assertEqual(search_articles("zyxwvxyz", self.core_db, retrieval_mode="hybrid"), [])
        self.assertEqual(search_articles(
            "reservation", self.core_db, account_id="another-account", retrieval_mode="hybrid"
        ), [])
        with self.assertRaises(ValueError):
            search_articles("reservation", self.core_db, retrieval_mode="invalid")

    def test_hybrid_retrieval_is_available_in_the_workflow(self) -> None:
        graph = create_workflow(
            self.core_db, self.external_db, log_path=self.log_path, retrieval_mode="hybrid"
        )
        result = graph.invoke(
            {"ticket_text": "What is included in my CultPass subscription?"},
            config={"configurable": {"thread_id": "hybrid"}},
        )
        self.assertFalse(result["requires_human"])
        self.assertIn("semantic_score", result["articles"][0])
        self.assertIn("What's Included in a CultPass Subscription", result["response"])

    def test_hybrid_scores_duplicate_titles_independently(self) -> None:
        with closing(sqlite3.connect(self.core_db)) as connection, connection:
            connection.execute(
                "INSERT INTO knowledge (article_id, account_id, title, content, tags) VALUES (?, ?, ?, ?, ?)",
                ("duplicate-title", "cultpass", "Troubleshooting Login and Password Reset",
                 "A spacewalk requires special equipment.", "spacewalk"),
            )
        matches = search_articles("password spacewalk", self.core_db, limit=20, retrieval_mode="hybrid")
        duplicates = [
            item["semantic_score"] for item in matches
            if item["title"] == "Troubleshooting Login and Password Reset"
        ]
        self.assertEqual(len(duplicates), 2)
        self.assertNotEqual(duplicates[0], duplicates[1])

    def test_known_customer_response_is_grounded(self) -> None:
        result = self.invoke("What is included in my CultPass subscription?", email="bob.stone@granite.com")
        self.assertEqual(result["issue_type"], "subscription")
        self.assertFalse(result["requires_human"])
        self.assertEqual(result["used_article"], "What's Included in a CultPass Subscription")
        self.assertIn("Source:", result["response"])

    def test_low_nonzero_relevance_escalates_before_answering(self) -> None:
        message = "password " + " ".join(f"unrelatedword{i}" for i in range(25))
        result = self.invoke(message)
        self.assertEqual(result["issue_type"], "login")
        self.assertGreater(result["confidence"], 0)
        self.assertLess(result["confidence"], MIN_RELEVANCE)
        self.assertTrue(result["requires_human"])
        self.assertIn("below the confidence threshold", result["escalation_summary"])
        self.assertNotIn(result["articles"][0]["content"], result["response"])
        events = [json.loads(line) for line in self.log_path.read_text(encoding="utf-8").splitlines()]
        self.assertTrue(any(
            event.get("agent") == "resolver" and event.get("outcome") == "escalate"
            for event in events
        ))

    def test_ambiguous_matches_escalate_but_capped_scores_are_ranked(self) -> None:
        ambiguous = self.invoke("I need help with my reservation", thread_id="ambiguous")
        self.assertTrue(ambiguous["requires_human"])
        self.assertIn("ambiguous", ambiguous["escalation_summary"])
        self.assertNotIn(ambiguous["articles"][0]["content"], ambiguous["response"])

        clear = self.invoke("cancel my subscription", thread_id="clear-capped")
        self.assertEqual(clear["articles"][0]["score"], 1.0)
        self.assertEqual(clear["articles"][1]["score"], 1.0)
        self.assertGreater(clear["articles"][0]["ranking_score"], clear["articles"][1]["ranking_score"])
        self.assertFalse(clear["requires_human"])
        self.assertEqual(clear["used_article"], "How to Cancel or Pause a Subscription")

    def test_resolver_confidence_and_ambiguity_boundaries(self) -> None:
        article = {"title": "Best", "content": "Grounded instructions", "ranking_score": 1.0}
        second = {"title": "Other", "content": "Other instructions", "ranking_score": 0.9}
        with self.subTest("below confidence"):
            result = resolve_ticket({"articles": [article], "confidence": MIN_RELEVANCE - 0.001})
            self.assertTrue(result["requires_human"])
            self.assertEqual(result["response"], "")
        with self.subTest("threshold included"):
            result = resolve_ticket({"articles": [article], "confidence": MIN_RELEVANCE})
            self.assertFalse(result["requires_human"])
            self.assertIn(article["content"], result["response"])
        with self.subTest("ambiguity boundary included"):
            result = resolve_ticket({"articles": [article, second], "confidence": 1.0})
            self.assertTrue(result["requires_human"])
            self.assertEqual(result["response"], "")
            self.assertIn("ambiguous", result["handoff_reason"])
        with self.subTest("below ambiguity boundary"):
            result = resolve_ticket({
                "articles": [article, {**second, "ranking_score": 0.899}],
                "confidence": 1.0,
            })
            self.assertFalse(result["requires_human"])
        with self.subTest("invalid confidence"):
            with self.assertRaises(ValueError):
                resolve_ticket({"articles": [article]})
        with self.subTest("no article"):
            result = resolve_ticket({"articles": [], "confidence": 0.0})
            self.assertTrue(result["requires_human"])
            self.assertIn("No relevant", result["handoff_reason"])
        with self.subTest("policy reason preserved"):
            result = resolve_ticket({
                "articles": [article],
                "confidence": 0.01,
                "requires_human": True,
                "handoff_reason": "Policy review required.",
            })
            self.assertEqual(result["handoff_reason"], "Policy review required.")

    def test_metadata_urgency_and_complexity_affect_routing(self) -> None:
        high = self.graph.invoke(
            {
                "ticket_text": "I need help with my reservation.",
                "thread_id": "high-metadata",
                "metadata": {"channel": "email", "urgency": "high"},
            },
            config={"configurable": {"thread_id": "high-metadata"}},
        )
        self.assertEqual(high["priority"], "high")
        self.assertTrue(high["requires_human"])
        self.assertIn("High ticket priority", high["escalation_summary"])

        urgent = self.graph.invoke(
            {
                "ticket_text": "I need help with my reservation.",
                "thread_id": "urgent-metadata",
                "metadata": {
                    "channel": "email",
                    "urgency": "urgent",
                    "received_at": datetime.now(timezone.utc).isoformat(),
                },
            },
            config={"configurable": {"thread_id": "urgent-metadata"}},
        )
        self.assertEqual(urgent["priority"], "urgent")
        self.assertTrue(urgent["requires_human"])
        self.assertEqual(urgent["phase"], "supervised")

        complex_ticket = self.graph.invoke(
            {
                "ticket_text": "What is included in my subscription?",
                "thread_id": "complex-metadata",
                "metadata": {"complexity": "high", "channel": "chat"},
            },
            config={"configurable": {"thread_id": "complex-metadata"}},
        )
        self.assertEqual(complex_ticket["complexity"], "high")
        self.assertTrue(complex_ticket["requires_human"])
        self.assertIn("complexity", complex_ticket["escalation_summary"])

    def test_received_date_changes_supervisor_route_at_48_hours(self) -> None:
        now = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)

        class FixedDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return now if tz is not None else now.replace(tzinfo=None)

        text = "What is included in my CultPass subscription?"
        results = []
        with patch("agentic.agents.classifier.datetime", FixedDatetime):
            for name, received in (
                ("recent", now - timedelta(hours=48) + timedelta(seconds=1)),
                ("overdue", (now - timedelta(hours=48)).astimezone(
                    timezone(timedelta(hours=5, minutes=30))
                )),
            ):
                results.append(
                    self.graph.invoke(
                        {
                            "ticket_text": text,
                            "thread_id": name,
                            "metadata": {"received_at": received.isoformat()},
                        },
                        config={"configurable": {"thread_id": name}},
                    )
                )

        recent, overdue = results
        self.assertEqual(recent["priority"], "normal")
        self.assertFalse(recent["is_overdue"])
        self.assertFalse(recent["requires_human"])
        self.assertEqual(overdue["priority"], "high")
        self.assertTrue(overdue["is_overdue"])
        self.assertTrue(overdue["requires_human"])
        self.assertIn("at least 48 hours ago", overdue["escalation_summary"])
        events = [
            json.loads(line)
            for line in self.log_path.read_text(encoding="utf-8").splitlines()
        ]
        routes = {
            event["thread_id"]: event["destination"]
            for event in events
            if event["event"] == "route.selected"
            and event["destination"] in {"knowledge_agent", "account_agent"}
        }
        self.assertEqual(routes, {"recent": "knowledge_agent", "overdue": "account_agent"})

    def test_received_date_validation_and_naive_utc(self) -> None:
        now = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)

        class FixedDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return now if tz is not None else now.replace(tzinfo=None)

        with patch("agentic.agents.classifier.datetime", FixedDatetime):
            result = classify_ticket(
                "What is included in my subscription?",
                {"received_at": "2026-12-05T12:00:00"},
            )
            self.assertTrue(result["is_overdue"])
            for received in (None, "not-a-date", "2026-12-07T12:00:01Z"):
                with self.subTest(received=received):
                    with self.assertRaises(ValueError):
                        classify_ticket("subscription", {"received_at": received})

    def test_blocked_customer_is_escalated_without_account_action(self) -> None:
        result = self.invoke(
            "I can't log in to my account",
            email="alice.kingsley@wonderland.com",
        )
        self.assertTrue(result["requires_human"])
        self.assertIn("blocked", result["escalation_summary"])
        self.assertIn("no account or payment changes have been made", result["response"])

    def test_refund_request_is_escalated(self) -> None:
        result = self.invoke("Please refund the duplicate payment.")
        self.assertEqual(result["issue_type"], "billing_refund")
        self.assertTrue(result["requires_human"])
        self.assertIn("Refund Requests and Billing Disputes", result["escalation_summary"])

    def test_verified_refund_case_creates_pending_review_request(self) -> None:
        result = self.invoke(
            "Please review a duplicate payment and refund if eligible.",
            email="bob.stone@granite.com",
            thread_id="refund-request",
        )
        request = result["support_request"]
        self.assertEqual(request["status"], "pending_review")
        self.assertIn(request["request_id"], result["response"])
        with closing(sqlite3.connect(self.core_db)) as connection:
            row = connection.execute(
                "SELECT issue_type, status FROM support_requests WHERE request_id = ?",
                (request["request_id"],),
            ).fetchone()
        self.assertEqual(row, ("billing_refund", "pending_review"))

    def test_unknown_issue_is_escalated(self) -> None:
        result = self.invoke("Can you help me with something unusual?")
        self.assertEqual(result["issue_type"], "unknown")
        self.assertTrue(result["requires_human"])

    def test_follow_up_ticket_clears_previous_escalation_output(self) -> None:
        first = self.invoke("Please refund a duplicate payment.", thread_id="multi-ticket")
        self.assertTrue(first["escalation_summary"])

        second = self.invoke(
            "What is included in my subscription?",
            thread_id="multi-ticket",
        )
        self.assertFalse(second["requires_human"])
        self.assertEqual(second["escalation_summary"], "")
        history = list(
            self.graph.get_state_history(
                {"configurable": {"thread_id": "multi-ticket"}}
            )
        )
        self.assertGreater(len(history), 1)

    def test_follow_up_uses_prior_thread_topic_for_classification_and_retrieval(self) -> None:
        first = self.invoke(
            "What is included in my CultPass subscription?", thread_id="follow-up"
        )
        self.assertFalse(first["requires_human"])
        follow_up = self.invoke("How do I cancel it?", thread_id="follow-up")
        self.assertEqual(follow_up["issue_type"], "subscription")
        self.assertTrue(follow_up["context_used"])
        self.assertFalse(follow_up["requires_human"])
        self.assertEqual(follow_up["used_article"], "How to Cancel or Pause a Subscription")
        self.assertIn("Manage Plan", follow_up["response"])

        standalone = self.invoke("How do I cancel it?", thread_id="unrelated")
        self.assertFalse(standalone["context_used"])
        self.assertTrue(standalone["requires_human"])
        urgent = self.invoke("How do I pause it today?", thread_id="follow-up")
        self.assertTrue(urgent["context_used"])
        self.assertEqual(urgent["priority"], "high")
        self.assertTrue(urgent["requires_human"])

    def test_follow_up_context_never_overrides_new_topics_or_customer_scope(self) -> None:
        self.invoke(
            "What is included in my CultPass subscription?",
            email="bob.stone@granite.com",
            thread_id="scoped-follow-up",
        )
        different_customer = self.invoke(
            "How do I cancel it?",
            email="cathy.bloom@florals.org",
            thread_id="scoped-follow-up",
        )
        self.assertFalse(different_customer["context_used"])
        self.assertTrue(different_customer["requires_human"])
        safety = self.invoke(
            "There is an unsafe situation at the venue.",
            email="cathy.bloom@florals.org",
            thread_id="scoped-follow-up",
        )
        self.assertEqual(safety["issue_type"], "safety")
        self.assertTrue(safety["requires_human"])
        self.assertFalse(safety["context_used"])
        after_escalation = self.invoke(
            "How do I handle it?",
            email="cathy.bloom@florals.org",
            thread_id="scoped-follow-up",
        )
        self.assertFalse(after_escalation["context_used"])
        self.assertTrue(after_escalation["requires_human"])

    def test_thread_messages_and_tool_usage_are_inspectable_across_turns(self) -> None:
        first_text = "Where can I see my monthly quota?"
        second_text = "How do I reset my password?"
        first = self.invoke(first_text, email="bob.stone@granite.com", thread_id="history")
        second = self.invoke(second_text, email="bob.stone@granite.com", thread_id="history")
        config = {"configurable": {"thread_id": "history"}}
        snapshot = self.graph.get_state(config)

        self.assertEqual(snapshot.values["messages"], second["messages"])
        self.assertEqual(snapshot.values["tool_usage"], second["tool_usage"])
        customer_messages = [
            item for item in second["messages"] if item["role"] == "user"
        ]
        assistant_messages = [
            item for item in second["messages"] if item["role"] == "assistant"
        ]
        self.assertEqual([item["content"] for item in customer_messages], [first_text, second_text])
        self.assertEqual(
            [item["content"] for item in assistant_messages],
            [first["response"], second["response"]],
        )
        self.assertEqual(
            [item["ticket_id"] for item in customer_messages],
            [first["ticket_id"], second["ticket_id"]],
        )
        self.assertTrue(any(item["role"] == "agent" for item in second["messages"]))
        for ticket in (first, second):
            tools = {
                item["tool"]: item["outcome"]
                for item in second["tool_usage"] if item["ticket_id"] == ticket["ticket_id"]
            }
            self.assertEqual(tools["search_articles"], "matched")
            self.assertEqual(tools["lookup_customer"], "found")
            self.assertEqual(tools["save_memory"], "stored")
            self.assertIn("find_memories", tools)
            self.assertIn("get_customer_preferences", tools)
        history = list(self.graph.get_state_history(config))
        self.assertTrue(any(
            any(entry["role"] == "user" for entry in item.values.get("messages", []))
            and not item.values.get("tool_usage", [])
            for item in history
        ))
        self.assertTrue(any(
            any(entry["tool"] == "search_articles" for entry in item.values.get("tool_usage", []))
            for item in history
        ))
        other = self.invoke("How do I reset my password?", thread_id="other-history")
        self.assertEqual(len([m for m in other["messages"] if m["role"] == "user"]), 1)
        self.assertNotIn(first_text, [m["content"] for m in other["messages"]])
        self.assertNotIn("lookup_customer", [t["tool"] for t in other["tool_usage"]])

    def test_thread_tool_usage_records_actual_escalation_path(self) -> None:
        result = self.invoke(
            "Please refund the duplicate payment.",
            email="bob.stone@granite.com",
            thread_id="review-history",
        )
        self.assertTrue(result["requires_human"])
        self.assertTrue(any(
            entry["tool"] == "create_support_request"
            and entry["outcome"] == "queued_for_human_review"
            for entry in result["tool_usage"]
        ))
        self.assertEqual(result["messages"][-1]["content"], result["response"])

    def test_customer_lookup_and_memory_are_scoped_and_email_is_not_stored(self) -> None:
        customer = lookup_customer("BOB.STONE@GRANITE.COM", self.external_db)
        self.assertIsNotNone(customer)
        self.assertEqual(customer["name"], "Bob Stone")
        self.assertEqual(get_subscription_status("bob.stone@granite.com", self.external_db)["monthly_quota"], 4)
        self.assertTrue(list_customer_reservations("bob.stone@granite.com", self.external_db))

        self.invoke("Where can I see my monthly quota?", email="bob.stone@granite.com")
        memories = find_memories(
            "bob.stone@granite.com",
            "monthly quota subscription",
            self.core_db,
        )
        other_customer_memories = find_memories(
            "cathy.bloom@florals.org",
            "monthly quota subscription",
            self.core_db,
        )
        self.assertTrue(memories)
        self.assertEqual(other_customer_memories, [])
        with closing(sqlite3.connect(self.core_db)) as connection:
            stored = connection.execute(
                """SELECT customer_key, customer_message, resolution
                   FROM conversation_memories"""
            ).fetchall()
        self.assertTrue(stored)
        self.assertTrue(
            all(
                "bob.stone@granite.com" not in str(value)
                for row in stored
                for value in row
            )
        )

    def test_preferences_and_interaction_memory_personalize_a_later_session(self) -> None:
        first = self.invoke(
            "I need a password reset. Please email me at alt@example.org; "
            "I prefer email rather than phone calls.",
            email="bob.stone@granite.com",
            thread_id="preference-first",
        )
        self.assertFalse(first["requires_human"])

        new_graph = create_workflow(
            self.core_db,
            self.external_db,
            log_path=self.log_path,
        )
        second = new_graph.invoke(
            {
                "ticket_text": "How do I reset my password?",
                "customer_email": "bob.stone@granite.com",
                "thread_id": "preference-second",
            },
            config={"configurable": {"thread_id": "preference-second"}},
        )
        self.assertIn("Prefers email contact.", second["response"])
        self.assertTrue(get_customer_preferences("bob.stone@granite.com", self.core_db))
        histories = find_memories(
            "bob.stone@granite.com",
            "password reset email",
            self.core_db,
        )
        self.assertTrue(histories)
        self.assertTrue(
            any("[redacted email]" in item["customer_message"] for item in histories)
        )
        self.assertTrue(
            all("alt@example.org" not in item["customer_message"] for item in histories)
        )

    def test_structured_logs_record_routes_tools_and_outcomes_without_pii(self) -> None:
        self.invoke(
            "What is included in my subscription?",
            email="bob.stone@granite.com",
            thread_id="logged-ticket",
        )
        events = [
            json.loads(line)
            for line in self.log_path.read_text(encoding="utf-8").splitlines()
        ]
        event_names = {event["event"] for event in events}
        self.assertIn("route.selected", event_names)
        self.assertIn("tool.completed", event_names)
        self.assertIn("workflow.completed", event_names)
        serialized = self.log_path.read_text(encoding="utf-8")
        self.assertNotIn("bob.stone@granite.com", serialized)
        self.assertNotIn("ticket_text", serialized)

    def test_graph_contains_specialist_agent_nodes(self) -> None:
        node_names = set(self.graph.get_graph().nodes)
        self.assertTrue(
            {
                "supervisor",
                "classifier",
                "knowledge_agent",
                "account_agent",
                "resolver",
                "escalation_agent",
                "memory_agent",
            }.issubset(node_names)
        )


if __name__ == "__main__":
    unittest.main()
