"""Create and seed the local Cultpass and UDA-Hub SQLite databases."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
EXTERNAL_DIR = ROOT / "data" / "external"
CORE_DIR = ROOT / "data" / "core"
EXTERNAL_DB = EXTERNAL_DIR / "cultpass.db"
CORE_DB = CORE_DIR / "udahub.db"

EXTERNAL_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    full_name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    is_blocked INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS subscriptions (
    subscription_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL UNIQUE REFERENCES users(user_id),
    status TEXT NOT NULL,
    tier TEXT NOT NULL,
    monthly_quota INTEGER NOT NULL,
    started_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS experiences (
    experience_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    location TEXT NOT NULL,
    when_at TEXT NOT NULL,
    slots_available INTEGER NOT NULL,
    is_premium INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS reservations (
    reservation_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id),
    experience_id TEXT NOT NULL REFERENCES experiences(experience_id),
    status TEXT NOT NULL
);
"""

CORE_SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
    account_id TEXT PRIMARY KEY,
    account_name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL REFERENCES accounts(account_id),
    external_user_id TEXT NOT NULL,
    user_name TEXT NOT NULL,
    UNIQUE (account_id, external_user_id)
);
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL REFERENCES accounts(account_id),
    user_id TEXT NOT NULL REFERENCES users(user_id),
    channel TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS ticket_metadata (
    ticket_id TEXT PRIMARY KEY REFERENCES tickets(ticket_id),
    status TEXT NOT NULL,
    main_issue_type TEXT,
    tags TEXT
);
CREATE TABLE IF NOT EXISTS ticket_messages (
    message_id TEXT PRIMARY KEY,
    ticket_id TEXT NOT NULL REFERENCES tickets(ticket_id),
    role TEXT NOT NULL CHECK (role IN ('user', 'agent', 'ai', 'system')),
    content TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS knowledge (
    article_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL REFERENCES accounts(account_id),
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    tags TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS conversation_memories (
    memory_id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_id TEXT NOT NULL REFERENCES accounts(account_id),
    customer_key TEXT NOT NULL,
    issue_type TEXT NOT NULL,
    customer_message TEXT NOT NULL DEFAULT '',
    resolution TEXT NOT NULL,
    preference TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_memories_customer ON conversation_memories(account_id, customer_key);
CREATE TABLE IF NOT EXISTS support_requests (
    request_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL REFERENCES accounts(account_id),
    customer_key TEXT NOT NULL,
    issue_type TEXT NOT NULL,
    summary TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_support_requests_customer
    ON support_requests(account_id, customer_key);
"""


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    return rows


def _seed_external(connection: sqlite3.Connection) -> None:
    users = _read_jsonl(EXTERNAL_DIR / "cultpass_users.jsonl")
    experiences = _read_jsonl(EXTERNAL_DIR / "cultpass_experiences.jsonl")
    connection.executemany(
        "INSERT OR IGNORE INTO users (user_id, full_name, email, is_blocked) VALUES (?, ?, ?, ?)",
        [
            (user["id"], user["name"], user["email"], int(user["is_blocked"]))
            for user in users
        ],
    )
    connection.executemany(
        """INSERT OR IGNORE INTO experiences
           (experience_id, title, description, location, when_at, slots_available, is_premium)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        [
            (
                f"experience-{index:03d}",
                experience["title"],
                experience["description"],
                experience["location"],
                (date.today() + timedelta(days=index)).isoformat(),
                12,
                int(index % 2 == 0),
            )
            for index, experience in enumerate(experiences, start=1)
        ],
    )
    connection.executemany(
        """INSERT OR IGNORE INTO subscriptions
           (subscription_id, user_id, status, tier, monthly_quota, started_at)
           VALUES (?, ?, ?, ?, ?, ?)""",
        [
            (
                f"subscription-{user['id']}",
                user["id"],
                "active",
                "premium" if index % 2 else "basic",
                4,
                date.today().isoformat(),
            )
            for index, user in enumerate(users, start=1)
        ],
    )
    experience_ids = [
        row[0]
        for row in connection.execute(
            "SELECT experience_id FROM experiences ORDER BY experience_id LIMIT 2"
        )
    ]
    if users and experience_ids:
        for user in users:
            for index, experience_id in enumerate(experience_ids, start=1):
                connection.execute(
                    """INSERT OR IGNORE INTO reservations
                       (reservation_id, user_id, experience_id, status)
                       VALUES (?, ?, ?, 'reserved')""",
                    (
                        f"reservation-{user['id']}-{index}",
                        user["id"],
                        experience_id,
                    ),
                )


def _seed_core(connection: sqlite3.Connection) -> int:
    articles = _read_jsonl(EXTERNAL_DIR / "cultpass_articles.jsonl")
    if len(articles) < 14:
        raise ValueError(
            f"Expected at least 14 Cultpass knowledge articles; found {len(articles)}."
        )
    users = _read_jsonl(EXTERNAL_DIR / "cultpass_users.jsonl")
    connection.execute(
        "INSERT OR IGNORE INTO accounts (account_id, account_name) VALUES (?, ?)",
        ("cultpass", "CultPass Card"),
    )
    for user in users:
        connection.execute(
            """INSERT OR IGNORE INTO users
               (user_id, account_id, external_user_id, user_name)
               VALUES (?, 'cultpass', ?, ?)""",
            (f"cultpass-{user['id']}", user["id"], user["name"]),
        )
    connection.executemany(
        """INSERT OR IGNORE INTO knowledge
           (article_id, account_id, title, content, tags)
           VALUES (?, 'cultpass', ?, ?, ?)""",
        [
            (f"cultpass-article-{index:03d}", item["title"], item["content"], item["tags"])
            for index, item in enumerate(articles, start=1)
        ],
    )

    demo_ticket_id = "demo-login-ticket"
    demo_user_id = f"cultpass-{users[0]['id']}"
    connection.execute(
        """INSERT OR IGNORE INTO tickets
           (ticket_id, account_id, user_id, channel)
           VALUES (?, 'cultpass', ?, 'chat')""",
        (demo_ticket_id, demo_user_id),
    )
    connection.execute(
        """INSERT OR IGNORE INTO ticket_metadata
           (ticket_id, status, main_issue_type, tags)
           VALUES (?, 'open', 'login', 'login, access')""",
        (demo_ticket_id,),
    )
    connection.execute(
        """INSERT OR IGNORE INTO ticket_messages (message_id, ticket_id, role, content)
           VALUES ('demo-login-message', ?, 'user', ?)""",
        (demo_ticket_id, "I can't log in to my Cultpass account."),
    )
    return len(articles)


def initialize_external_database(external_db_path: Path | str = EXTERNAL_DB) -> None:
    """Create and seed the external Cultpass account database."""
    external_path = Path(external_db_path)
    external_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(external_path)) as connection:
        with connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.executescript(EXTERNAL_SCHEMA)
            _seed_external(connection)


def _migrate_core_schema(connection: sqlite3.Connection) -> None:
    columns = {
        row[1]
        for row in connection.execute("PRAGMA table_info(conversation_memories)")
    }
    for name in ("customer_message", "preference"):
        if name not in columns:
            connection.execute(
                f"ALTER TABLE conversation_memories ADD COLUMN {name} TEXT NOT NULL DEFAULT ''"
            )


def initialize_core_database(core_db_path: Path | str = CORE_DB) -> int:
    """Create and seed the UDA-Hub core database from the included JSONL data."""
    core_path = Path(core_db_path)
    core_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(core_path)) as connection:
        with connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.executescript(CORE_SCHEMA)
            _migrate_core_schema(connection)
            return _seed_core(connection)


def initialize_databases(
    core_db_path: Path | str = CORE_DB,
    external_db_path: Path | str = EXTERNAL_DB,
) -> int:
    """Create and seed both databases without deleting existing records."""
    external_path = Path(external_db_path)
    initialize_external_database(external_path)
    return initialize_core_database(core_db_path)


if __name__ == "__main__":
    count = initialize_databases()
    print(f"Seeded {count} Cultpass knowledge articles.")
    print(f"External database: {EXTERNAL_DB}")
    print(f"Core database: {CORE_DB}")
