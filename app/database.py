"""Read-only access to the leave database, and a restricted runner for model-written SQL.

The source file is only ever opened with mode=ro. Free SQL never runs against it: every call to
LeaveDatabase.query builds a new in-memory database holding one employee's rows, so other
people's records are not there to be read. On top of that, the SQL text is checked, an
authorizer denies everything that is not on a short list, and time, work, size and memory are
capped. The memory cap (PRAGMA hard_heap_limit) applies to SQLite in the whole process, so
this module's database work takes turns and a hostile query cannot starve another request.
"""
from __future__ import annotations

import math
import re
import sqlite3
import threading
import time
from contextlib import closing
from dataclasses import dataclass
from datetime import date
from pathlib import Path, PurePath

DEFAULT_LEAVE_YEAR = 2026

MAX_SQL_CHARS = 2000
MAX_QUOTED_CHARS = 100  # keeps LIKE patterns and strftime output small
MAX_SELECTS = 8  # SELECT and VALUES keywords in one statement
UNGUARDED_MAX_SELECTS = 2  # used if this SQLite build cannot enforce the memory cap
MAX_CTE_NAME_USES = 12  # a WITH name that is reused over and over grows exponentially
MAX_ROWS = 50
MAX_COLUMNS = 20
MAX_CELL_CHARS = 200
MAX_COLUMN_NAME_CHARS = 80
QUERY_TIME_LIMIT = 1.0  # seconds
MAX_VM_STEPS = 200_000  # one person's records need a small fraction of this
PROGRESS_INTERVAL = 100  # SQLite instructions between budget checks
HEAP_LIMIT_BYTES = 64 * 1024 * 1024

# Applied with Connection.setlimit, which exists from Python 3.11.
SQLITE_LIMITS = (
    ("SQLITE_LIMIT_LENGTH", 100_000),
    ("SQLITE_LIMIT_SQL_LENGTH", 4 * MAX_SQL_CHARS),
    ("SQLITE_LIMIT_COLUMN", MAX_COLUMNS),
    ("SQLITE_LIMIT_EXPR_DEPTH", 60),
    ("SQLITE_LIMIT_COMPOUND_SELECT", 5),
    ("SQLITE_LIMIT_VDBE_OP", 25_000),
    ("SQLITE_LIMIT_FUNCTION_ARG", 8),
    ("SQLITE_LIMIT_ATTACHED", 0),
    ("SQLITE_LIMIT_LIKE_PATTERN_LENGTH", MAX_QUOTED_CHARS),
    ("SQLITE_LIMIT_VARIABLE_NUMBER", 0),
    ("SQLITE_LIMIT_TRIGGER_DEPTH", 0),
    ("SQLITE_LIMIT_WORKER_THREADS", 0),
)

READABLE = frozenset({"employees", "leave_requests", "leave_balances"})
# Left out on purpose: anything that can build large values (printf, format, replace, quote,
# hex, zeroblob, randomblob, group_concat, concat, json) or reach outside the query.
ALLOWED_FUNCTIONS = frozenset(
    """abs avg coalesce count current_date current_time current_timestamp date datetime glob
    ifnull iif instr julianday length like lower ltrim max min nullif round rtrim strftime
    substr substring sum time total trim typeof unixepoch upper""".split()
)

EMPLOYEE_COLUMNS = (
    "employee_id", "full_name", "email", "department", "job_title", "manager_id",
    "employment_type", "location", "hire_date", "annual_entitlement",
)
REQUEST_COLUMNS = (
    "request_id", "employee_id", "leave_type", "start_date", "end_date", "working_days",
    "status", "submitted_on", "approved_by", "notes",
)
BALANCE_COLUMNS = (
    "annual_entitlement", "annual_used", "annual_remaining", "annual_pending", "sick_days_taken",
)

SCOPED_SCHEMA = (
    """CREATE TABLE employees (
      employee_id INTEGER PRIMARY KEY, full_name TEXT, email TEXT, department TEXT, job_title TEXT,
      manager_id INTEGER, manager_name TEXT, employment_type TEXT, location TEXT, hire_date DATE,
      annual_entitlement INTEGER)""",
    """CREATE TABLE leave_requests (
      request_id INTEGER PRIMARY KEY, employee_id INTEGER, leave_type TEXT, start_date DATE,
      end_date DATE, working_days INTEGER, status TEXT, submitted_on DATE, approved_by INTEGER,
      approved_by_name TEXT, notes TEXT)""",
)

EMPLOYEE_SQL = """
SELECT e.employee_id, e.full_name, e.email, e.department, e.job_title, e.manager_id,
       m.full_name AS manager_name, e.employment_type, e.location, e.hire_date, e.annual_entitlement
FROM employees e LEFT JOIN employees m ON m.employee_id = e.manager_id
WHERE e.employee_id = ?
"""
REQUESTS_SQL = """
SELECT r.request_id, r.employee_id, r.leave_type, r.start_date, r.end_date, r.working_days,
       r.status, r.submitted_on, r.approved_by, a.full_name AS approved_by_name, r.notes
FROM leave_requests r LEFT JOIN employees a ON a.employee_id = r.approved_by
WHERE r.employee_id = ?
ORDER BY r.start_date, r.request_id
"""

NOT_FOUND_FILE = "The leave database file was not found."
INVALID = "The leave database is missing required tables or columns, or cannot be opened."
UNREADABLE = "The leave database could not be read."
NO_EMPLOYEE = "No employee record was found."
NOT_ALLOWED = (
    "That query is not allowed. Only one read-only, non-recursive SELECT on employees, "
    "leave_requests and leave_balances can run."
)
TOO_SLOW = "The query needed too much work and was stopped. Simplify it."
TOO_MUCH_MEMORY = "The query needed too much memory and was stopped. Simplify it."
TOO_LARGE = "The query produced or used a value that is too large."
TOO_COMPLEX = "The query is too complex. Simplify it."
TOO_WIDE = f"The query returns too many columns (the limit is {MAX_COLUMNS}). Name only the columns you need."
FAILED = "The query could not be run. Check the SQL and the table and column names."
ONE_STATEMENT = "Send one statement at a time."

SQL_TOKEN = re.compile(
    r"""(?P<skip>[ \t\r\n]+|--[^\n]*|/\*.*?(?:\*/|\Z))
    |(?P<quoted>'(?:[^']|'')*'|"(?:[^"]|"")*"|`(?:[^`]|``)*`|\[[^\]]*\])
    |(?P<word>[A-Za-z0-9_]+)
    |(?P<other>.)""",
    re.X | re.S,
)
CONTROL_CHARACTERS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Quote openers left over after matching mean an unterminated string. The rest are parameters.
FORBIDDEN_SYMBOLS = frozenset("'\"`[?:@#$")
SAFE_SQLITE_MESSAGES = (
    "no such column", "no such table", "no such function", "ambiguous column name",
    "misuse of", "wrong number of arguments",
)
# Parts of SQLite's messages for statements that exceed one of its size limits.
COMPLEXITY_MESSAGES = (
    "tree is too large", "pattern too complex", "too many terms", "too many arguments",
    "too many from clause", "tables in a join", "parser stack overflow", "too many references",
)
SQLITE_LOCK = threading.RLock()


class DatabaseError(RuntimeError):
    """The database is missing, invalid or unreadable. The message is safe to print."""


class QueryError(DatabaseError):
    """A rejected or failed query. The message is safe for the user and the model."""


@dataclass(frozen=True)
class Employee:
    employee_id: int
    full_name: str
    email: str
    department: str
    job_title: str
    manager_name: str | None
    employment_type: str
    location: str
    hire_date: str
    annual_entitlement: int


@dataclass(frozen=True)
class QueryResult:
    sql: str
    columns: tuple[str, ...]
    rows: tuple[tuple, ...]
    truncated: bool  # rows were left out, or a long value was shortened
    ms: int


def read_only_uri(path: PurePath) -> str:
    """An SQLite URI that cannot write. Handles spaces, '?', '#', drive letters and shares."""
    uri = path.as_uri()
    if not uri.startswith("file:///"):  # a Windows share: SQLite rejects a host name here
        uri = "file:////" + uri[len("file://"):]
    return f"{uri}?mode=ro"


def check_sql(sql: object, max_selects: int = MAX_SELECTS) -> tuple[str, frozenset[str]]:
    """Apply the rules on the SQL text. Returns the single statement to run and its WITH names."""
    if not isinstance(sql, str) or not sql.strip():
        raise QueryError("Send one SQL SELECT statement as text.")
    if len(sql) > MAX_SQL_CHARS:
        raise QueryError(f"The query is longer than {MAX_SQL_CHARS} characters.")
    try:
        sql.encode("utf-8")
    except UnicodeError:
        raise QueryError("The query contains characters that are not allowed.") from None
    if CONTROL_CHARACTERS.search(sql):
        raise QueryError("The query contains characters that are not allowed.")
    if "||" in sql:
        raise QueryError("The || operator is not allowed. Select the columns separately.")

    tokens: list[tuple[str, str]] = []
    end = None  # where the first statement ends
    for match in SQL_TOKEN.finditer(sql):
        kind, value = match.lastgroup, match.group()
        if kind == "skip":
            continue
        if end is not None:
            if value != ";":
                raise QueryError(ONE_STATEMENT)
            continue
        if value == ";":
            end = match.start()
            continue
        if kind == "other" and (value in FORBIDDEN_SYMBOLS or not " " < value <= "~"):
            raise QueryError("The query has an unfinished quote, a parameter or a character that is not allowed.")
        if kind == "quoted":
            quote, value = value[0], value[1:-1]
            if quote != "[":
                value = value.replace(quote * 2, quote)
            if len(value) > MAX_QUOTED_CHARS:
                raise QueryError(f"A quoted value is longer than {MAX_QUOTED_CHARS} characters.")
        tokens.append((kind, value))

    if not tokens or tokens[0][0] != "word" or tokens[0][1].upper() not in ("SELECT", "WITH"):
        raise QueryError("Only a SELECT statement, or WITH followed by SELECT, is allowed.")
    keywords = [value.upper() if kind == "word" else "" for kind, value in tokens]
    if keywords.count("SELECT") + keywords.count("VALUES") > max_selects:
        raise QueryError("The query has too many SELECT or VALUES clauses. Simplify it.")
    names = _with_names(tokens, keywords)
    if sum(kind != "other" and value.lower() in names for kind, value in tokens) > MAX_CTE_NAME_USES:
        raise QueryError("The query reuses a WITH name too many times. Simplify it.")
    return sql[:end].strip(), frozenset(names)


def _with_names(tokens: list[tuple[str, str]], keywords: list[str]) -> set[str]:
    """Names defined by WITH, found by their 'name [(columns)] AS [[NOT] MATERIALIZED] (' shape."""
    names = set()
    for index, keyword in enumerate(keywords):
        if keyword != "AS":
            continue
        after = index + 1
        while after < len(tokens) and keywords[after] in ("NOT", "MATERIALIZED"):
            after += 1
        if after >= len(tokens) or tokens[after][1] != "(":
            continue
        before = index - 1
        if before >= 0 and tokens[before] == ("other", ")"):  # skip back over a column list
            while before >= 0 and tokens[before] != ("other", "("):
                before -= 1
            before -= 1
        if before >= 0 and tokens[before][0] != "other":
            names.add(tokens[before][1].lower())
    return names


def _authoriser(with_names: frozenset[str] = frozenset()):
    """Deny by default: only selecting, reading the three objects and calling listed functions."""
    # "SELECT count(*) FROM name" reports a read of that name with an empty column, also when the
    # name is a WITH table. Names that could be SQLite's own tables never qualify.
    own = frozenset(
        name for name in with_names
        if not name.startswith(("sqlite_", "pragma_")) and name not in ("dbstat", "json_each", "json_tree")
    )

    def authorise(action: int, first, second, database_name, source) -> int:
        if action == getattr(sqlite3, "SQLITE_SELECT", 21):
            return sqlite3.SQLITE_OK
        if action == getattr(sqlite3, "SQLITE_READ", 20):
            name = str(first).lower()
            if name in READABLE and database_name in (None, "main"):
                return sqlite3.SQLITE_OK
            if name in own and second == "" and database_name is None:
                return sqlite3.SQLITE_OK
        elif action == getattr(sqlite3, "SQLITE_FUNCTION", 31):
            if str(second).lower() in ALLOWED_FUNCTIONS:
                return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    return authorise


class _Budget:
    """Progress handler that stops a statement after too much time or too much work."""

    def __init__(self) -> None:
        self.deadline = time.monotonic() + QUERY_TIME_LIMIT
        self.steps = 0
        self.spent = False

    def __call__(self) -> int:
        self.steps += PROGRESS_INTERVAL
        if self.steps > MAX_VM_STEPS or time.monotonic() >= self.deadline:
            self.spent = True
        return int(self.spent)


def _restrict(connection: sqlite3.Connection, with_names: frozenset[str] = frozenset()) -> _Budget:
    """Lock a filled scoped database down before it sees any outside SQL."""
    setlimit = getattr(connection, "setlimit", None)
    if setlimit is not None:
        for name, value in SQLITE_LIMITS:
            category = getattr(sqlite3, name, None)
            if category is not None:
                setlimit(category, value)
    budget = _Budget()
    connection.set_progress_handler(budget, PROGRESS_INTERVAL)
    connection.set_authorizer(_authoriser(with_names))
    return budget


def _cap_sqlite_memory() -> bool:
    """Cap SQLite's memory and confirm that the cap works.

    Preparing a hostile query (nested WITH or subqueries) can need gigabytes before a single
    instruction runs, where no progress handler or per-connection limit helps.
    """
    try:
        with SQLITE_LOCK, closing(sqlite3.connect(":memory:")) as connection:
            row = connection.execute(f"PRAGMA hard_heap_limit = {int(HEAP_LIMIT_BYTES)}").fetchone()
            if not row or not 0 < row[0] <= HEAP_LIMIT_BYTES:
                return False
            try:
                connection.execute(f"SELECT length(randomblob({int(HEAP_LIMIT_BYTES) + 1}))").fetchone()
            except (MemoryError, sqlite3.Error):
                return True
    except (MemoryError, sqlite3.Error):
        pass
    return False


def _explain(error: BaseException, budget: _Budget | None) -> str:
    """A message that helps to fix the query without echoing anything from the database."""
    text = str(error)
    if budget is not None and budget.spent:
        return TOO_SLOW
    if isinstance(error, MemoryError):
        return TOO_MUCH_MEMORY
    if "not authorized to use function:" in text:
        return f"The function {text.rsplit(':', 1)[1].strip()[:40]} is not allowed."
    if "not authorized" in text or "prohibited" in text:
        return NOT_ALLOWED
    if "too many columns" in text:
        return TOO_WIDE
    if "too big" in text:
        return TOO_LARGE
    if any(part in text.lower() for part in COMPLEXITY_MESSAGES):
        return TOO_COMPLEX
    if "one statement at a time" in text:
        return ONE_STATEMENT
    if text.startswith(SAFE_SQLITE_MESSAGES) or text.endswith("syntax error"):
        return f"SQL error: {text[:150]}"
    return FAILED


def _cell(value: object) -> tuple[object, bool]:
    """A JSON-safe value, and whether it had to be shortened."""
    if isinstance(value, str) and len(value) > MAX_CELL_CHARS:
        return value[:MAX_CELL_CHARS] + "...", True
    if isinstance(value, bytes):
        return "(binary value)", False
    if isinstance(value, float) and not math.isfinite(value):
        return None, False
    return value, False


def _valid_id(value: object) -> bool:
    return type(value) is int and 0 < value < 2**63


class LeaveDatabase:
    """The leave records. Every call opens its own connection, so threads share nothing."""

    def __init__(self, path: Path) -> None:
        try:
            resolved = Path(path).resolve()
            found = resolved.is_file()
        except (OSError, ValueError, TypeError, RuntimeError):
            raise DatabaseError(NOT_FOUND_FILE) from None
        if not found:
            raise DatabaseError(NOT_FOUND_FILE)
        self._uri = read_only_uri(resolved)
        self._memory_capped = _cap_sqlite_memory()
        self.leave_year = DEFAULT_LEAVE_YEAR
        self._view_sql = ""
        self._validate()

    def _validate(self) -> None:
        required = {
            "employees": ("table", EMPLOYEE_COLUMNS),
            "leave_requests": ("table", REQUEST_COLUMNS),
            "leave_balances": ("view", ("employee_id", *BALANCE_COLUMNS)),
        }
        try:
            with SQLITE_LOCK, closing(self._connect()) as source:
                for name, (kind, columns) in required.items():
                    row = source.execute(
                        "SELECT sql FROM sqlite_master WHERE type = ? AND name = ?", (kind, name)
                    ).fetchone()
                    present = {c["name"] for c in source.execute(f"PRAGMA table_info({name})")}
                    if row is None or not set(columns) <= present:
                        raise DatabaseError(INVALID)
                    if kind == "view":
                        self._view_sql = row["sql"]
            year = re.search(r"BETWEEN\s*'(\d{4})-\d{2}-\d{2}'", self._view_sql, re.I)
            if year:
                self.leave_year = int(year.group(1))
            with SQLITE_LOCK, closing(self._scoped([], [])) as scoped:  # the view must work here too
                scoped.execute("SELECT * FROM leave_balances").fetchall()
        except (sqlite3.Error, sqlite3.Warning, MemoryError, ValueError):
            raise DatabaseError(INVALID) from None

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._uri, uri=True, timeout=2.0)
        connection.row_factory = sqlite3.Row
        return connection

    def _read(self, sql: str, parameters: tuple = ()) -> list[dict]:
        """Run one of this module's own parameterised queries on the source file."""
        try:
            with SQLITE_LOCK, closing(self._connect()) as source:
                return [dict(row) for row in source.execute(sql, parameters)]
        except (sqlite3.Error, MemoryError, ValueError):
            raise DatabaseError(UNREADABLE) from None

    def directory(self) -> list[dict]:
        return self._read(
            "SELECT employee_id, full_name, department FROM employees "
            "ORDER BY full_name COLLATE NOCASE, employee_id"
        )

    def employee(self, employee_id: int) -> Employee | None:
        if not _valid_id(employee_id):
            return None
        rows = self._read(EMPLOYEE_SQL, (employee_id,))
        if not rows:
            return None
        values = rows[0]
        del values["manager_id"]
        values["email"] = values["email"] or ""
        return Employee(**values)

    def names(self) -> tuple[str, ...]:
        return tuple(row["full_name"] for row in self.directory())

    def balance(self, employee_id: int) -> dict:
        rows = []
        if _valid_id(employee_id):
            rows = self._read(
                f"SELECT {', '.join(BALANCE_COLUMNS)} FROM leave_balances WHERE employee_id = ?",
                (employee_id,),
            )
        if not rows:
            raise QueryError(NO_EMPLOYEE)
        return rows[0]

    def _own_requests(self, employee_id: int) -> list[dict]:
        return self._read(REQUESTS_SQL, (employee_id,)) if _valid_id(employee_id) else []

    def requests(self, employee_id: int) -> list[dict]:
        hidden = ("employee_id", "approved_by")
        return [
            {key: value for key, value in row.items() if key not in hidden}
            for row in self._own_requests(employee_id)
        ]

    def record_flags(self, employee_id: int, today: date) -> list[dict]:
        """Things in the employee's own records that are worth checking with People & Culture."""
        rows = self._own_requests(employee_id)

        def label(row: dict) -> str:
            return f"Request {row['request_id']} ({row['leave_type']} leave, {row['start_date']} to {row['end_date']})"

        flags = [
            {"code": "pending_past_start", "text": f"{label(row)} is still pending although its start date has passed."}
            for row in rows
            if row["status"] == "Pending" and str(row["start_date"]) < today.isoformat()
        ]
        live = [row for row in rows if row["status"] != "Rejected"]
        for index, first in enumerate(live):
            for second in live[index + 1:]:
                start = max(str(first["start_date"]), str(second["start_date"]))
                end = min(str(first["end_date"]), str(second["end_date"]))
                if start <= end:
                    dates = start if start == end else f"{start} to {end}"
                    text = f"Requests {first['request_id']} and {second['request_id']} cover overlapping dates ({dates})."
                    flags.append({"code": "overlap", "text": text})
        flags.extend(
            {"code": "self_approved", "text": f"{label(row)} shows the same person as requester and approver."}
            for row in rows
            if row["status"] == "Approved" and row["approved_by"] == row["employee_id"]
        )
        return flags

    def _scoped(self, people: list[dict], requests: list[dict]) -> sqlite3.Connection:
        """A new in-memory database holding only the rows passed in."""
        connection = sqlite3.connect(":memory:", isolation_level=None)
        try:
            connection.text_factory = lambda raw: raw.decode("utf-8", "replace")
            # Under the memory cap nothing needs to spill to disk. Without it, large sorts must.
            connection.execute(f"PRAGMA temp_store = {'MEMORY' if self._memory_capped else 'FILE'}")
            for statement in (*SCOPED_SCHEMA, self._view_sql):
                connection.execute(statement)
            for table, rows in (("employees", people), ("leave_requests", requests)):
                for row in rows:
                    columns = ", ".join(row)
                    marks = ", ".join("?" * len(row))
                    connection.execute(f"INSERT INTO {table} ({columns}) VALUES ({marks})", tuple(row.values()))
        except BaseException:
            connection.close()
            raise
        return connection

    def query(self, employee_id: int, sql: str) -> QueryResult:
        """Run one SELECT over this employee's own records. Raises QueryError."""
        started = time.monotonic()
        max_selects = MAX_SELECTS if self._memory_capped else UNGUARDED_MAX_SELECTS
        statement, with_names = check_sql(sql, max_selects)
        people = self._read(EMPLOYEE_SQL, (employee_id,)) if _valid_id(employee_id) else []
        if not people:
            raise QueryError(NO_EMPLOYEE)
        requests = self._own_requests(employee_id)
        budget = None
        try:
            with SQLITE_LOCK, closing(self._scoped(people, requests)) as scoped:
                budget = _restrict(scoped, with_names)
                cursor = scoped.execute(statement)
                if cursor.description is None:
                    raise QueryError(NOT_ALLOWED)
                if len(cursor.description) > MAX_COLUMNS:
                    raise QueryError(TOO_WIDE)
                fetched = cursor.fetchmany(MAX_ROWS + 1)
                columns = tuple(str(d[0])[:MAX_COLUMN_NAME_CHARS] for d in cursor.description)
        except QueryError:
            raise
        except (sqlite3.Error, sqlite3.Warning, MemoryError, ValueError, OverflowError) as error:
            raise QueryError(_explain(error, budget)) from None
        truncated = len(fetched) > MAX_ROWS
        rows = []
        for record in fetched[:MAX_ROWS]:
            cells = [_cell(value) for value in record]
            truncated = truncated or any(shortened for _, shortened in cells)
            rows.append(tuple(value for value, _ in cells))
        ms = int((time.monotonic() - started) * 1000)
        return QueryResult(statement, columns, tuple(rows), truncated, ms)
