from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
import uuid
from contextlib import closing
from pathlib import Path

from agentic.agents.classifier import classify_ticket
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

    def test_known_customer_response_is_grounded(self) -> None:
        result = self.invoke("What is included in my CultPass subscription?", email="bob.stone@granite.com")
        self.assertEqual(result["issue_type"], "subscription")
        self.assertFalse(result["requires_human"])
        self.assertEqual(result["used_article"], "What's Included in a CultPass Subscription")
        self.assertIn("Source:", result["response"])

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
                    "received_at": "2026-12-07T10:00:00+00:00",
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
