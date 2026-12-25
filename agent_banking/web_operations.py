"""Workspace health, answer feedback and customer support HTTP endpoints."""

from functools import lru_cache
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from agent_banking.config.settings import settings
from agent_banking.core.operations import OperationsConflict, OperationsStore, TicketGateway
from agent_banking.core.workspace_access import current_account, internal_session_id

FeedbackReason = Literal["wrong_amount", "wrong_date", "wrong_citation", "other"]
FeedbackStatus = Literal["new", "confirmed", "dismissed"]
TicketStatus = Literal["received", "in_progress", "resolved", "closed"]
IssueType = Literal["nuot_the_atm", "mat_the_khoa_the", "tra_soat_giao_dich", "gian_lan_lua_dao", "khac"]

_CITATION_KEYS = (
    "source", "file_name", "document_version", "page_numbers", "sheet_name", "cell_range", "cell_ranges", "chunk_id",
)


class FeedbackRequest(BaseModel):
    """Request schema for submitting answer quality feedback."""

    session_id: str = Field(min_length=1, max_length=256)
    turn_id: str = Field(min_length=1, max_length=128)
    reason: FeedbackReason


class FeedbackReview(BaseModel):
    """Request schema for updating a feedback entry's review status."""

    status: FeedbackStatus


class SupportRequest(BaseModel):
    """Request schema for creating a customer support ticket."""

    request_key: UUID
    issue_type: IssueType
    description: str = Field(min_length=5, max_length=1000)


class SupportReview(BaseModel):
    """Request schema for updating a local support ticket's status."""

    status: TicketStatus


@lru_cache(maxsize=8)
def _open_store(path):
    """Open and cache an OperationsStore instance for the given database path."""
    return OperationsStore(path)


def _store():
    """Return the configured operations SQLite store instance."""
    configured = settings.env("ABANK_OPERATIONS_DB", "").strip()
    return _open_store(settings.path(configured or "agent_banking/vector_db/workspace_operations.sqlite3").resolve())


def _gateway():
    """Build a TicketGateway when an external support URL is configured."""
    url = settings.env("ABANK_SUPPORT_TICKETS_URL", "").strip()
    if not url:
        return None
    token = settings.secret("ABANK_SUPPORT_API_TOKEN").get_secret_value()
    try:
        return TicketGateway(url, token)
    except ValueError as error:
        raise HTTPException(503, "Support ticket integration configuration is invalid.") from error


def _account(*, operator=False):
    """Return the current authenticated account or raise HTTP 403."""
    account = current_account.get()
    if account is None or operator and account.role != "operator":
        raise HTTPException(403, "An account with appropriate permissions is required.")
    return account


def _ticket_view(ticket, *, operator=False):
    """Format a support ticket record for customer or operator responses."""
    data = {key: ticket[key] for key in ("id", "status", "created_at", "updated_at")}
    data["destination"] = "workspace"
    if ticket["destination"] != "local":
        data["destination"] = "external"
    data["external_id"] = ticket["external_id"] or None
    if operator:
        import json
        data.update(owner=ticket["owner"], **json.loads(ticket["fields"]))
    return data


def build_operations_router(get_agent, get_store, clean_session):
    """Construct the FastAPI router for access, readiness, feedback, and support endpoints."""
    router = APIRouter()

    @router.get("/api/access")
    def access():
        """Return access mode and capability flags for the current caller."""
        account = current_account.get()
        if account is None:
            return {"mode": "demo", "can_debug": True, "can_submit_support": False}
        return {"mode": "accounts", "can_debug": account.role == "operator", "can_submit_support": True}

    @router.get("/api/ready")
    def readiness():
        """Report whether the vector store index is reachable and non-empty."""
        try:
            ready = get_store().count() > 0
        except (OSError, RuntimeError, ValueError):
            ready = False
        if not ready:
            return JSONResponse({"status": "index_unavailable"}, status_code=503)
        return {"status": "ready"}

    @router.post("/api/answer-feedback", status_code=201)
    def submit_feedback(req: FeedbackRequest):
        """Record feedback against a completed assistant turn in the caller's session."""
        session_id = internal_session_id(clean_session(req.session_id))
        session = get_agent().get_session_detail(session_id)
        answer = next((
            message for message in (session or {}).get("messages", [])
            if message.get("role") == "assistant" and message.get("turn_id") == req.turn_id
            and message.get("audit_status") not in {"ERROR", "CANCELED"}
        ), None)
        if answer is None:
            raise HTTPException(404, "Answer not found in this session.")
        citations = [
            {key: citation[key] for key in _CITATION_KEYS if key in citation}
            for citation in (answer.get("citations") or [])[:20] if isinstance(citation, dict)
        ]
        return _store().report_answer(session_id, req.turn_id, req.reason, citations)

    @router.get("/api/operator/feedback")
    def list_feedback(status: FeedbackStatus | None = None, limit: int = Query(50, ge=1, le=200)):
        """List answer feedback entries for operators."""
        _account(operator=True)
        return {"feedback": _store().feedback(status, limit)}

    @router.patch("/api/operator/feedback/{report_id}")
    def review_feedback(report_id: str, req: FeedbackReview):
        """Update the review status of an answer feedback entry."""
        _account(operator=True)
        if not _store().review_feedback(report_id, req.status):
            raise HTTPException(404, "Feedback entry not found.")
        return {"id": report_id, "status": req.status}

    @router.post("/api/support/tickets", status_code=201)
    def request_support(req: SupportRequest):
        """Guard, persist, and dispatch a new customer support ticket."""
        account = _account()
        description = get_agent().runtime.guard_artifact(req.description)
        if len(description) < 5:
            raise HTTPException(422, "Please describe the issue without including sensitive information.")
        gateway = _gateway()
        destination = "local"
        if gateway is not None:
            destination = gateway.destination
        store = _store()
        try:
            ticket = store.create_ticket(account.username, str(req.request_key), {
                "requester": account.username, "issue_type": req.issue_type, "description": description,
            }, destination)
        except OperationsConflict as error:
            raise HTTPException(409, "Request ID was already used for different content.") from error
        ticket = store.sync_ticket(ticket, gateway, deliver=True)
        if ticket["status"] == "pending_delivery":
            return JSONResponse(_ticket_view(ticket), status_code=202)
        return _ticket_view(ticket)

    @router.get("/api/support/tickets")
    def list_tickets(limit: int = Query(50, ge=1, le=100)):
        """List support tickets owned by the current authenticated account."""
        return {"tickets": [_ticket_view(ticket) for ticket in _store().tickets(_account().username, limit)]}

    def owned_ticket(ticket_id):
        """Fetch a support ticket owned by the current account or raise HTTP 404."""
        account = _account()
        store = _store()
        ticket = store.ticket(account.username, ticket_id)
        if ticket is None:
            raise HTTPException(404, "Support ticket not found.")
        return store, ticket

    @router.get("/api/support/tickets/{ticket_id}")
    def ticket_status(ticket_id: str):
        """Return a support ticket's status, syncing external tickets when linked."""
        store, ticket = owned_ticket(ticket_id)
        if ticket["external_id"]:
            ticket = store.sync_ticket(ticket, _gateway())
        return _ticket_view(ticket)

    @router.post("/api/support/tickets/{ticket_id}/retry")
    def retry_ticket(ticket_id: str):
        """Retry delivery of a pending support ticket and return its updated view."""
        store, ticket = owned_ticket(ticket_id)
        if ticket["status"] == "pending_delivery":
            ticket = store.sync_ticket(ticket, _gateway(), deliver=True)
        if ticket["status"] == "pending_delivery":
            return JSONResponse(_ticket_view(ticket), status_code=202)
        return _ticket_view(ticket)

    @router.get("/api/operator/tickets")
    def operator_tickets(limit: int = Query(50, ge=1, le=200)):
        """List local-queue support tickets for operators."""
        _account(operator=True)
        return {"tickets": [_ticket_view(ticket, operator=True) for ticket in _store().tickets(None, limit, local_only=True)]}

    @router.patch("/api/operator/tickets/{ticket_id}")
    def update_ticket(ticket_id: str, req: SupportReview):
        """Update the status of a ticket in the internal operator queue."""
        _account(operator=True)
        if not _store().set_local_status(ticket_id, req.status):
            raise HTTPException(404, "Ticket not found in the internal operator queue.")
        return {"id": ticket_id, "status": req.status}

    return router
