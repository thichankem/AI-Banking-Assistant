"""Persist answer reports and explicit support requests."""

from contextlib import closing
from contextvars import ContextVar
from datetime import UTC, datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import time
from urllib.parse import quote, urlsplit
from uuid import uuid4

import httpx

TICKET_STATES = frozenset({"received", "in_progress", "resolved", "closed"})
_DELIVERY_LEASE = 60
support_draft = ContextVar("support_draft", default=None)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS answer_feedback (
    id TEXT PRIMARY KEY, session_id TEXT NOT NULL, turn_id TEXT NOT NULL,
    reason TEXT NOT NULL, citations TEXT NOT NULL, status TEXT NOT NULL, updated_at TEXT NOT NULL,
    UNIQUE(session_id, turn_id, reason)
);
CREATE TABLE IF NOT EXISTS support_ticket (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, request_key TEXT NOT NULL,
    fields TEXT NOT NULL, destination TEXT NOT NULL, status TEXT NOT NULL,
    external_id TEXT NOT NULL DEFAULT '', lease_until REAL NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
    UNIQUE(owner, request_key)
);
CREATE INDEX IF NOT EXISTS support_ticket_owner ON support_ticket(owner, created_at);
"""


def _now():
    """Return the current UTC timestamp as an ISO 8601 string."""
    return datetime.now(UTC).isoformat()


def _json(value):
    """Serialize value as deterministic UTF-8 JSON without NaN/Infinity."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _row(connection, sql, args):
    """Execute sql and return the first row as a dict, or None."""
    row = connection.execute(sql, args).fetchone()
    if row is not None:
        return dict(row)
    return None


class OperationsConflict(ValueError):
    """Raised when an idempotent ticket request key is reused with different fields."""


class OperationsStore:
    """SQLite store for answer feedback reports and support tickets."""

    def __init__(self, path):
        """Ensure the operations database file exists with 0600 permissions and initialize schema."""
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        os.close(descriptor)
        with closing(self._connect()) as db:
            db.executescript(_SCHEMA)

    def _connect(self):
        """Open a SQLite connection configured with Row factory and 10s timeout."""
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def report_answer(self, session_id, turn_id, reason, citations):
        """Idempotently record a user feedback report for a turn and return its id and status."""
        args = (session_id, turn_id, reason)
        with closing(self._connect()) as db, db:
            db.execute(
                """INSERT INTO answer_feedback VALUES (?, ?, ?, ?, ?, 'new', ?)
                   ON CONFLICT(session_id, turn_id, reason) DO NOTHING""",
                (uuid4().hex, *args, _json(citations), _now()),
            )
            return _row(db, "SELECT id, status FROM answer_feedback WHERE session_id=? AND turn_id=? AND reason=?", args)

    def feedback(self, status, limit):
        """List recent answer feedback records optionally filtered by status."""
        with closing(self._connect()) as db:
            records = db.execute(
                """SELECT id, turn_id, reason, citations, status, updated_at FROM answer_feedback
                   WHERE (? IS NULL OR status=?) ORDER BY updated_at DESC, id DESC LIMIT ?""",
                (status, status, limit),
            )
            return [{**dict(row), "citations": json.loads(row["citations"])} for row in records]

    def review_feedback(self, report_id, status):
        """Update the review status of a feedback report, returning True if a row changed."""
        with closing(self._connect()) as db, db:
            return bool(db.execute(
                "UPDATE answer_feedback SET status=?, updated_at=? WHERE id=?", (status, _now(), report_id),
            ).rowcount)

    def create_ticket(self, owner, key, fields, destination):
        """Idempotently create a support ticket, raising OperationsConflict on mismatched fields."""
        encoded = _json(fields)
        now = _now()
        state = "received"
        if destination != "local":
            state = "pending_delivery"
        with closing(self._connect()) as db, db:
            db.execute(
                """INSERT INTO support_ticket (id, owner, request_key, fields, destination, status, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(owner, request_key) DO NOTHING""",
                ("AB-" + uuid4().hex, owner, key, encoded, destination, state, now, now),
            )
            ticket = _row(db, "SELECT * FROM support_ticket WHERE owner=? AND request_key=?", (owner, key))
            if ticket["fields"] != encoded:
                raise OperationsConflict("The request key already refers to a different ticket")
            return ticket

    def ticket(self, owner, ticket_id):
        """Fetch a single support ticket owned by owner, or None."""
        with closing(self._connect()) as db:
            return _row(db, "SELECT * FROM support_ticket WHERE owner=? AND id=?", (owner, ticket_id))

    def tickets(self, owner, limit, *, local_only=False):
        """List support tickets optionally filtered by owner and local destination."""
        with closing(self._connect()) as db:
            return [dict(row) for row in db.execute(
                """SELECT * FROM support_ticket WHERE (? IS NULL OR owner=?)
                   AND (? = 0 OR destination='local') ORDER BY created_at DESC, id DESC LIMIT ?""",
                (owner, owner, int(local_only), limit),
            )]

    def set_local_status(self, ticket_id, status):
        """Update the status of a locally stored support ticket, returning True if updated."""
        with closing(self._connect()) as db, db:
            return bool(db.execute(
                "UPDATE support_ticket SET status=?, updated_at=? WHERE id=? AND destination='local'",
                (status, _now(), ticket_id),
            ).rowcount)

    def sync_ticket(self, ticket, gateway, *, deliver=False):
        """Refresh an external ticket's status or deliver an unsent ticket under a lease."""
        if gateway is None or ticket["destination"] != gateway.destination:
            return ticket
        if ticket["external_id"]:
            try:
                _, state = gateway.status(ticket["external_id"])
            except (httpx.HTTPError, ValueError):
                return ticket
            with closing(self._connect()) as db, db:
                db.execute(
                    "UPDATE support_ticket SET status=?, updated_at=? WHERE id=? AND updated_at=?",
                    (state, _now(), ticket["id"], ticket["updated_at"]),
                )
            return self.ticket(ticket["owner"], ticket["id"])
        if not deliver:
            return ticket
        now = time.time()
        lease = now + _DELIVERY_LEASE
        with closing(self._connect()) as db, db:
            claimed = db.execute(
                """UPDATE support_ticket SET lease_until=? WHERE id=? AND external_id='' AND lease_until<=?""",
                (lease, ticket["id"], now),
            ).rowcount
        if claimed:
            external_id = ""
            state = "pending_delivery"
            try:
                key = sha256((ticket["owner"] + "\0" + ticket["request_key"]).encode()).hexdigest()
                external_id, state = gateway.create(json.loads(ticket["fields"]), key)
            except (httpx.HTTPError, ValueError):
                pass
            with closing(self._connect()) as db, db:
                db.execute(
                    "UPDATE support_ticket SET external_id=?, status=?, lease_until=0, updated_at=? WHERE id=? AND lease_until=?",
                    (external_id, state, _now(), ticket["id"], lease),
                )
        return self.ticket(ticket["owner"], ticket["id"])


class TicketGateway:
    """Adapter for a support system that honors Idempotency-Key."""

    def __init__(self, url, token, transport=None):
        """Validate the HTTPS endpoint and API token and initialize the ticket gateway."""
        parsed = urlsplit(url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("The support endpoint must be an HTTPS URL")
        if not token:
            raise ValueError("The support endpoint requires an API token")
        self.url = url.rstrip("/")
        self.destination = "external:" + sha256(self.url.encode()).hexdigest()
        self.token = token
        self.transport = transport

    def _request(self, method, url, *, fields=None, key=None):
        """Send an authenticated request to the external support API and validate ticket_id and status."""
        headers = {"Authorization": "Bearer " + self.token, "Accept": "application/json"}
        if key:
            headers["Idempotency-Key"] = key
        with httpx.Client(timeout=10, follow_redirects=False, transport=self.transport) as client:
            response = client.request(method, url, json=fields, headers=headers)
            response.raise_for_status()
            result = response.json()
        if not isinstance(result, dict):
            raise ValueError("Invalid support system response")
        ticket_id, status = result.get("ticket_id"), result.get("status")
        if (not isinstance(ticket_id, str) or not 1 <= len(ticket_id) <= 100
                or not all(char.isascii() and (char.isalnum() or char in "-_.") for char in ticket_id)
                or ticket_id in {".", ".."} or not isinstance(status, str) or status not in TICKET_STATES):
            raise ValueError("Unrecognized support ticket ID or status")
        return ticket_id, status

    def create(self, fields, key):
        """POST a new support ticket with the given Idempotency-Key."""
        return self._request("POST", self.url, fields=fields, key=key)

    def status(self, ticket_id):
        """GET a ticket's current status and verify the returned ID matches ticket_id."""
        returned_id, state = self._request("GET", self.url + "/" + quote(ticket_id, safe=""))
        if returned_id != ticket_id:
            raise ValueError("Support system returned a different ticket")
        return returned_id, state
