"""
Chat storage in SQLite (standard library only, no ORM).

Every request opens its own short-lived connection with connect(), so nothing
is shared between threads.
"""

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id            TEXT PRIMARY KEY,
    title         TEXT,
    persona_id    TEXT,
    system_prompt TEXT NULL,
    created_at    TEXT,
    updated_at    TEXT
);
CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT REFERENCES conversations(id) ON DELETE CASCADE,
    role            TEXT,
    content         TEXT,
    meta            TEXT NULL,
    created_at      TEXT
);
CREATE INDEX IF NOT EXISTS messages_by_conversation ON messages(conversation_id, id);
"""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@contextmanager
def connect(path):
    """One connection: commits on success, rolls back on error, always closes."""
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(path):
    with connect(path) as conn:
        conn.executescript(SCHEMA)


# ---------------------------------------------------------------- conversations
def create_conversation(conn, persona_id, system_prompt=None, title=None):
    cid, t = str(uuid.uuid4()), now()
    conn.execute(
        "INSERT INTO conversations (id, title, persona_id, system_prompt, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (cid, title, persona_id, system_prompt, t, t))
    return get_conversation(conn, cid)


def list_conversations(conn):
    rows = conn.execute("SELECT * FROM conversations ORDER BY updated_at DESC, created_at DESC")
    return [dict(r) for r in rows]


def get_conversation(conn, cid):
    row = conn.execute("SELECT * FROM conversations WHERE id = ?", (cid,)).fetchone()
    return dict(row) if row else None


def update_conversation(conn, cid, **fields):
    """Change any of title, persona_id, system_prompt. Returns the updated row (or None)."""
    allowed = {k: v for k, v in fields.items() if k in ("title", "persona_id", "system_prompt")}
    if allowed:
        sets = ", ".join(f"{k} = ?" for k in allowed)
        conn.execute(f"UPDATE conversations SET {sets}, updated_at = ? WHERE id = ?",
                     (*allowed.values(), now(), cid))
    return get_conversation(conn, cid)


def touch_conversation(conn, cid):
    conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now(), cid))


def delete_conversation(conn, cid):
    """Deletes the conversation and (by ON DELETE CASCADE) its messages."""
    return conn.execute("DELETE FROM conversations WHERE id = ?", (cid,)).rowcount > 0


# ---------------------------------------------------------------- messages
def _message(row):
    m = dict(row)
    m["meta"] = json.loads(m["meta"]) if m["meta"] else None
    return m


def add_message(conn, cid, role, content, meta=None):
    cur = conn.execute(
        "INSERT INTO messages (conversation_id, role, content, meta, created_at) VALUES (?, ?, ?, ?, ?)",
        (cid, role, content, json.dumps(meta) if meta is not None else None, now()))
    touch_conversation(conn, cid)
    return cur.lastrowid


def set_message_meta(conn, message_id, meta):
    conn.execute("UPDATE messages SET meta = ? WHERE id = ?", (json.dumps(meta), message_id))


def get_messages(conn, cid):
    rows = conn.execute("SELECT * FROM messages WHERE conversation_id = ? ORDER BY id", (cid,))
    return [_message(r) for r in rows]
