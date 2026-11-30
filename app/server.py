"""Local-only web server. Binds to 127.0.0.1 and serves an allow-listed set of files."""
from __future__ import annotations

import html
import json
import re
import sys
import threading
import time
from collections import deque
from datetime import date
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from . import __version__, catalog, planner
from .agent import THINKING_LEVELS, Agent
from .assistant import Assistant
from .config import ROOT, WEB_DIR
from .guardrails import InvalidQuestion, clean_question
from .sessions import Session, SessionStore

HOST = "127.0.0.1"  # not configurable: this edition has no authentication
MAX_BODY_BYTES = 4096
MAX_DRAIN_BYTES = 65536
REQUESTS_PER_MINUTE = 30
BODY_DEADLINE_SECONDS = 5.0  # the whole request body must arrive within this time
TOO_MANY = "Too many requests. Wait a minute and try again."
RETRY_LATER = (("Retry-After", "60"),)
SESSION_HEADER = "X-ContextIQ-Session"
SESSION_ENDED = "Your demo session ended. Sign in again."
RECORDS_OFF = "Leave records are not available."
SIGN_IN_NOTE = "Demo sign-in with no password. A real system needs single sign-on."
POST_PATHS = ("/api/ask", "/api/ask/stream", "/api/notice", "/api/session")
# The fields sent to the browser. Anything else held about a person stays on the server.
EMPLOYEE_FIELDS = (
    "employee_id", "full_name", "department", "job_title", "manager_name", "employment_type", "hire_date",
)
REQUEST_FIELDS = (
    "request_id", "leave_type", "start_date", "end_date", "working_days", "status", "submitted_on",
    "approved_by_name",
)


class ApiError(Exception):
    """A request that cannot be served. The message is safe to show to the user."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status

SECURITY_HEADERS = (
    (
        "Content-Security-Policy",
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; "
        "form-action 'self'; frame-ancestors 'none'",
    ),
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "no-referrer"),
    ("Cross-Origin-Opener-Policy", "same-origin"),
    ("Cross-Origin-Resource-Policy", "same-origin"),
    ("Permissions-Policy", "camera=(), microphone=(), geolocation=()"),
)

CONTENT_TYPES = {
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ttf": "font/ttf",
    ".otf": "font/otf",
    ".txt": "text/plain; charset=utf-8",
}

PAGES = {"/": "index.html", "/index.html": "index.html", "/playbook": "playbook.html"}
PLACEHOLDER = re.compile(r"\{\{\s*([a-z_]+\.[a-z0-9_]+)\s*\}\}")


class RateLimiter:
    def __init__(self, limit: int, window: float = 60.0, clock=time.monotonic) -> None:
        self.limit, self.window, self._clock = limit, window, clock
        self._events: deque[float] = deque()
        self._lock = threading.Lock()

    def allow(self) -> bool:
        with self._lock:
            now = self._clock()
            while self._events and now - self._events[0] >= self.window:
                self._events.popleft()
            if len(self._events) >= self.limit:
                return False
            self._events.append(now)
            return True


def render(template: str, context: dict[str, str]) -> str:
    """Fill {{group.key}} placeholders with HTML-escaped values."""

    def substitute(match: re.Match) -> str:
        return html.escape(str(context[match.group(1)]), quote=True)

    return PLACEHOLDER.sub(substitute, template)


def request_path(target: str) -> str:
    """The path of a request target, or an empty string if it cannot be parsed."""
    try:
        return urlsplit(target).path
    except ValueError:
        return ""


def encode_json(payload: object) -> bytes:
    # A lone surrogate cannot be encoded, so it is replaced and the reply is still sent.
    return json.dumps(payload, ensure_ascii=False).encode("utf-8", "replace")


def first_clause(text: str) -> str:
    """Text up to the first comma that is not inside brackets, so conditions stay attached."""
    depth = 0
    for index, character in enumerate(text):
        depth += {"(": 1, ")": -1}.get(character, 0)
        if character == "," and depth == 0:
            return text[:index].strip()
    return text.strip()


class AppServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        port: int,
        assistant: Assistant,
        brand: dict,
        model: str = "",
        web_dir: Path = WEB_DIR,
        rate_limit: int = REQUESTS_PER_MINUTE,
        agent: Agent | None = None,
    ) -> None:
        super().__init__((HOST, port), Handler)
        self.assistant = assistant
        self.agent = agent
        self.sessions = SessionStore()
        self.brand = brand
        self.model = model
        self.web_dir = Path(web_dir)
        self.limiter = RateLimiter(rate_limit)
        bound = self.server_address[1]
        self.allowed_hosts = frozenset({f"127.0.0.1:{bound}", f"localhost:{bound}"})
        self.allowed_origins = frozenset(f"http://{h}" for h in self.allowed_hosts)
        # Only files that exist at start-up can ever be served, which rules out path traversal.
        assets = self.web_dir / "assets"
        self.files = {
            f"/assets/{p.relative_to(assets).as_posix()}": p
            for p in assets.rglob("*")
            if p.is_file() and p.suffix in CONTENT_TYPES
        }

    def context(self) -> dict[str, str]:
        meta = self.assistant.policy.meta
        values = {f"brand.{k}": v for k, v in self.brand.items()}
        values.update({f"policy.{k}": v for k, v in meta.items()})
        values["app.version"] = __version__
        return values

    @property
    def records(self):
        """The leave database, or None when the records feature is off."""
        return self.agent.database if self.agent else None

    def employees(self) -> dict:
        records = self.records
        return {
            "available": records is not None,
            "employees": records.directory() if records else [],
            "thinking_levels": list(THINKING_LEVELS),
            "note": SIGN_IN_NOTE,
        }

    def profile(self, employee_id: int) -> dict:
        """What a signed-in employee may see about their own leave."""
        records = self.records
        employee = records.employee(employee_id) if records else None
        if employee is None:
            raise ApiError(HTTPStatus.UNAUTHORIZED, SESSION_ENDED)
        return {
            "employee": {name: getattr(employee, name) for name in EMPLOYEE_FIELDS},
            "leave_year": records.leave_year,
            "balance": records.balance(employee_id),
            "requests": [
                {name: row[name] for name in REQUEST_FIELDS} for row in records.requests(employee_id)
            ],
            "flags": self.agent.record_notes(employee_id, date.today()),
        }

    def overview(self) -> list[dict]:
        items = []
        for section in self.assistant.policy.sections:
            if not section.at_a_glance:
                continue
            name, _, detail = section.text.partition(":")
            headline = first_clause(detail.strip().rstrip("."))
            items.append({"name": name, "headline": headline, "source": section.as_source()})
        return items


class Handler(BaseHTTPRequestHandler):
    server_version = "LocalPolicyAssistant"
    timeout = 10
    server: AppServer

    def version_string(self) -> str:
        return self.server_version

    # ---- responses ---------------------------------------------------------
    def _send(self, status: int, body: bytes, content_type: str, cache: str = "no-store", extra=()) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        for name, value in (*SECURITY_HEADERS, *extra):
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, payload: object, extra=()) -> None:
        body = encode_json(payload)
        self._send(status, body, "application/json; charset=utf-8", extra=extra)

    def _error(self, status: int, message: str, extra=()) -> None:
        self._json(status, {"error": message}, extra=extra)

    def send_error(self, code, message=None, explain=None):  # used by the base class
        self._error(code, HTTPStatus(code).phrase)

    # ---- logging: method, path and status only. Questions are never logged. -
    def log_request(self, code="-", size="-") -> None:
        path = request_path(getattr(self, "path", ""))[:80]
        code = getattr(code, "value", code)
        sys.stderr.write(f"{self.command or '-'} {path.encode('unicode_escape').decode()} {code}\n")

    def log_message(self, format, *args) -> None:  # noqa: A002
        return

    # ---- guards -------------------------------------------------------------
    def _host_allowed(self) -> bool:
        return (self.headers.get("Host") or "").lower() in self.server.allowed_hosts

    # ---- GET ----------------------------------------------------------------
    def do_HEAD(self) -> None:
        self.do_GET()

    def do_GET(self) -> None:
        if not self._host_allowed():
            return self._error(HTTPStatus.FORBIDDEN, "Open the app at its local address.")
        path = request_path(self.path)
        try:
            if path in PAGES:
                template = (self.server.web_dir / PAGES[path]).read_text(encoding="utf-8")
                page = render(template, self.server.context()).encode("utf-8")
                return self._send(HTTPStatus.OK, page, "text/html; charset=utf-8")
            if path == "/favicon.ico":
                path = "/assets/brand/favicon-32.png"
            if path in self.server.files:
                file = self.server.files[path]
                return self._send(HTTPStatus.OK, file.read_bytes(), CONTENT_TYPES[file.suffix], "no-cache")
            if path == "/api/health":
                return self._json(HTTPStatus.OK, self._health())
            if path == "/api/employees":
                return self._json(HTTPStatus.OK, self.server.employees())
            if path == "/api/me":
                session = self._session()
                if session is None:
                    raise ApiError(HTTPStatus.UNAUTHORIZED, SESSION_ENDED)
                return self._json(HTTPStatus.OK, self.server.profile(session.employee_id))
            if path == "/api/overview":
                return self._json(HTTPStatus.OK, {"items": self.server.overview()})
            if path == "/api/knowledge":
                return self._json(HTTPStatus.OK, catalog.knowledge(self.server.assistant))
            if path == "/api/quality":
                return self._json(HTTPStatus.OK, catalog.quality())
            if path == "/source.pdf":
                source = ROOT / "data" / "source" / "ContextIQ_leave_policy.pdf"
                if source.is_file():
                    return self._send(
                        HTTPStatus.OK,
                        source.read_bytes(),
                        "application/pdf",
                        extra=(("Content-Disposition", 'inline; filename="ContextIQ_leave_policy.pdf"'),),
                    )
            if path == "/playbook.pdf":
                pdf = ROOT / "docs" / "playbook.pdf"
                if pdf.is_file():
                    name = f"{self.server.brand['name']}-Quality-Playbook.pdf"
                    name = re.sub(r"[^A-Za-z0-9._-]", "-", name)
                    return self._send(
                        HTTPStatus.OK,
                        pdf.read_bytes(),
                        "application/pdf",
                        extra=(("Content-Disposition", f'attachment; filename="{name}"'),),
                    )
        except ApiError as error:
            return self._error(error.status, str(error))
        except Exception as error:  # never leak details to the browser
            sys.stderr.write(f"error while serving a page: {type(error).__name__}\n")
            return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "Something went wrong.")
        return self._error(HTTPStatus.NOT_FOUND, "Not found.")

    def _health(self) -> dict:
        assistant = self.server.assistant
        meta = assistant.policy.meta
        return {
            "status": "ok",
            "name": self.server.brand["name"],
            "version": __version__,
            "ai_available": assistant.ai_available,
            "ai_calls_remaining": assistant.ai_calls_remaining,
            "model": self.server.model if assistant.ai_available else None,
            "policy": {k: meta[k] for k in ("document_id", "version", "effective_date")},
            "sections": len(assistant.policy.sections),
            "records_available": self.server.records is not None,
        }

    # ---- POST ---------------------------------------------------------------
    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self._error(HTTPStatus.LENGTH_REQUIRED, "Content-Length is required.")
        if length < 0:
            return self._error(HTTPStatus.BAD_REQUEST, "Invalid Content-Length.")

        def reject(status: int, message: str, extra=()) -> None:
            self._read_body(min(length, MAX_DRAIN_BYTES))  # drain so the client can read the reply
            self._error(status, message, extra=extra)

        if not self._host_allowed():
            return reject(HTTPStatus.FORBIDDEN, "Open the app at its local address.")
        origin = self.headers.get("Origin")
        fetch_site = self.headers.get("Sec-Fetch-Site")
        if (origin and origin.lower() not in self.server.allowed_origins) or (
            fetch_site and fetch_site not in ("same-origin", "none")
        ):
            return reject(HTTPStatus.FORBIDDEN, "Cross-site requests are not allowed.")
        path = request_path(self.path)
        if path not in POST_PATHS:
            return reject(HTTPStatus.NOT_FOUND, "Not found.")
        content_type = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if content_type != "application/json":
            return reject(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Send JSON.")
        if length > MAX_BODY_BYTES:
            return reject(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "The request is too large.")
        # /api/session is limited after its body is read, so signing out is never refused.
        if path != "/api/session" and not self.server.limiter.allow():
            return reject(HTTPStatus.TOO_MANY_REQUESTS, TOO_MANY, extra=RETRY_LATER)
        raw = self._read_body(length)
        if raw is None:
            return self._error(HTTPStatus.REQUEST_TIMEOUT, "The request took too long to arrive.")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (ValueError, RecursionError):
            return self._error(HTTPStatus.BAD_REQUEST, "The request is not valid JSON.")
        if not isinstance(payload, dict):
            return self._error(HTTPStatus.BAD_REQUEST, "The request must be a JSON object.")
        if (
            path == "/api/session"
            and payload not in ({"action": "sign_out"}, {"action": "reset"})
            and not self.server.limiter.allow()
        ):
            return self._error(HTTPStatus.TOO_MANY_REQUESTS, TOO_MANY, extra=RETRY_LATER)

        try:
            if path in ("/api/ask", "/api/ask/stream"):
                session = self._session()
                if session is None and self.headers.get(SESSION_HEADER) is not None:
                    # Never fall back to a signed-out answer when a sign-in was expected.
                    raise ApiError(HTTPStatus.UNAUTHORIZED, SESSION_ENDED)
                if path == "/api/ask/stream":
                    clean_question(payload.get("question"))  # reject bad input before streaming starts
                    return self._stream(payload, session)
                body = self._answer(payload, session)
            elif path == "/api/session":
                body = self._change_session(payload)
            else:
                body = planner.plan(payload.get("days"), payload.get("start_date"))
        except ApiError as error:
            return self._error(error.status, str(error))
        except (InvalidQuestion, planner.InvalidRequest) as error:
            return self._error(HTTPStatus.BAD_REQUEST, str(error))
        except Exception as error:
            sys.stderr.write(f"error while answering: {type(error).__name__}\n")
            return self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "Something went wrong.")
        return self._json(HTTPStatus.OK, body)

    def _read_body(self, length: int) -> bytes | None:
        """Read the body under one overall deadline. Returns None if it arrives too slowly."""
        deadline = time.monotonic() + BODY_DEADLINE_SECONDS
        received = bytearray()
        try:
            while len(received) < length:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                self.connection.settimeout(remaining)
                chunk = self.rfile.read1(length - len(received))
                if not chunk:
                    break
                received += chunk
        except OSError:  # includes socket timeouts
            self.close_connection = True
            return None
        finally:
            self.connection.settimeout(self.timeout)
        return bytes(received)

    def _session(self) -> Session | None:
        if self.server.records is None:
            return None
        return self.server.sessions.get(self.headers.get(SESSION_HEADER))

    def _change_session(self, payload: dict) -> dict:
        """Sign in as a demo employee, sign out, or clear the conversation memory."""
        if self.server.records is None:
            raise ApiError(HTTPStatus.NOT_FOUND, RECORDS_OFF)
        store = self.server.sessions
        token = self.headers.get(SESSION_HEADER)
        if set(payload) == {"action"} and payload["action"] == "sign_out":
            store.drop(token)
            return {"ok": True}
        if set(payload) == {"action"} and payload["action"] == "reset":
            session = store.get(token)
            if session is None:
                raise ApiError(HTTPStatus.UNAUTHORIZED, SESSION_ENDED)
            store.reset(session)
            return {"ok": True}
        employee_id = payload.get("employee_id")
        if (
            set(payload) != {"employee_id"}
            or type(employee_id) is not int
            or not 0 < employee_id < 2**31
            or self.server.records.employee(employee_id) is None
        ):
            raise ApiError(HTTPStatus.BAD_REQUEST, "Choose an employee from the list.")
        profile = self.server.profile(employee_id)
        store.drop(token)  # switching user ends the previous session and its memory
        return {"session": store.create(employee_id).token, "profile": profile}

    def _answer(self, payload: dict, session: Session | None = None, on_stage=None) -> dict:
        use_ai = payload.get("use_ai") is True
        agent = self.server.agent
        if agent is None:
            answer = self.server.assistant.ask(payload.get("question"), use_ai=use_ai, on_stage=on_stage)
        else:
            # Who is asking comes from the session only. Nothing in the body can change it.
            store = self.server.sessions
            generation, history = store.history(session) if session else (0, ())
            answer = agent.ask(
                payload.get("question"),
                employee_id=session.employee_id if session else None,
                history=history,
                use_ai=use_ai,
                effort=payload.get("effort"),
                on_stage=on_stage,
            )
            if session and answer.status == "answered":
                store.remember(session, generation, clean_question(payload.get("question")), answer.text)
        body = answer.to_dict()
        body["ai_calls_remaining"] = self.server.assistant.ai_calls_remaining
        return body

    def _stream(self, payload: dict, session: Session | None) -> None:
        """One JSON object per line, written as each stage starts and ends."""
        self.close_connection = True
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        for name, value in SECURITY_HEADERS:
            self.send_header(name, value)
        self.end_headers()
        connected = True

        def write(event: dict) -> None:
            nonlocal connected
            if not connected:
                return
            try:
                self.wfile.write(encode_json(event) + b"\n")
                self.wfile.flush()
            except OSError:  # the browser went away
                connected = False

        def on_stage(name: str, state: str, label: str | None = None) -> None:
            event = {"event": "stage", "name": name, "state": state}
            if label:
                event["label"] = label
            write(event)

        try:
            write({"event": "answer", "answer": self._answer(payload, session, on_stage)})
        except Exception as error:
            sys.stderr.write(f"error while answering: {type(error).__name__}\n")
            write({"event": "error", "message": "Something went wrong."})
