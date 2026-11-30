"""The leave database: reading records, and keeping model-written SQL inside one person's data.

The attack tests try to read other people, change data, reach files and exhaust time or memory.
"""
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from datetime import date
from pathlib import Path, PureWindowsPath
from unittest import mock

from app import database
from app.database import (
    DatabaseError,
    Employee,
    LeaveDatabase,
    QueryError,
    QueryResult,
    check_sql,
    read_only_uri,
)
from tests.leave_fixture import EMPLOYEES, REQUESTS, SCHEMA, TODAY, make_database

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data" / "contextiq_leave.db"
HAS_SETLIMIT = hasattr(sqlite3.Connection, "setlimit")
SLOWEST = 5.0  # seconds; generous, so a slow build machine does not fail the suite


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cte_bomb(depth: int, body: str = "SELECT 1 FROM {p} a, {p} b") -> str:
    """Each WITH table uses the one before twice, so the work doubles at every step."""
    parts = ["c0 AS (SELECT 1)"]
    parts += [f"c{i} AS ({body.format(p=f'c{i - 1}')})" for i in range(1, depth)]
    return f"WITH {', '.join(parts)} SELECT count(*) FROM c{depth - 1}"


def values_bomb(depth: int) -> str:
    """The same growth without a SELECT keyword inside the WITH tables."""
    parts = ["c0 AS (VALUES(1))"]
    parts += [f"c{i} AS (VALUES((1 IN c{i - 1}) + (1 IN c{i - 1})))" for i in range(1, depth)]
    return f"WITH {', '.join(parts)} SELECT * FROM c{depth - 1}"


def nested_bomb(depth: int, copies: int) -> str:
    """Nested subqueries whose columns are copied again and again when SQLite flattens them."""
    sql = "SELECT working_days AS a0 FROM leave_requests"
    for level in range(1, depth):
        total = "+".join([f"a{level - 1}"] * copies)
        sql = f"SELECT {total} AS a{level} FROM ({sql})"
    return sql


def cross(count: int, table: str = "leave_requests") -> str:
    return ", ".join(f"{table} t{i}" for i in range(count))


WIDE_TEXT = "strftime('%s', 'now')" % ("%J" * 45)  # a long value built from a short literal
LIKE_PATTERN = "'" + "%0" * 45 + "q'"

EXHAUSTION = (
    f"SELECT count(*) FROM {cross(30)}",
    f"SELECT t0.notes FROM {cross(12)} ORDER BY t0.notes, t11.notes",
    f"SELECT DISTINCT {WIDE_TEXT}, t0.request_id, t9.request_id FROM {cross(10)}",
    f"SELECT {WIDE_TEXT} FROM {cross(20)} ORDER BY 1",
    f"SELECT x, x, x, x, x, x, x, x, x, x FROM (SELECT {WIDE_TEXT} AS x), {cross(8)} ORDER BY x",
    f"SELECT count(*) FROM {cross(20)} WHERE {WIDE_TEXT} LIKE {LIKE_PATTERN}",
    f"SELECT count(*) FROM {cross(20)} GROUP BY t0.request_id, t19.request_id",
    "SELECT " + ", ".join(["*"] * 40) + " FROM " + cross(30),
    "SELECT " + "(" * 900 + "1" + ")" * 900,
    cte_bomb(8),
    cte_bomb(22),
    cte_bomb(22, "SELECT (SELECT 1 FROM {p}) + (SELECT 1 FROM {p}) AS x"),
    values_bomb(24),
    nested_bomb(6, 50),
    nested_bomb(8, 60),
    nested_bomb(5, 90),
    nested_bomb(28, 2),
)

WRITES = (
    "INSERT INTO leave_requests (request_id) VALUES (99)",
    "INSERT OR REPLACE INTO employees (employee_id) VALUES (2)",
    "REPLACE INTO employees (employee_id) VALUES (2)",
    "UPDATE leave_requests SET status = 'Approved'",
    "UPDATE employees SET annual_entitlement = 99",
    "DELETE FROM leave_requests",
    "DROP TABLE employees",
    "DROP VIEW leave_balances",
    "ALTER TABLE employees ADD COLUMN x",
    "CREATE TABLE x (y)",
    "CREATE TABLE x AS SELECT * FROM employees",
    "CREATE TEMP TABLE x (y)",
    "CREATE VIEW x AS SELECT 1",
    "CREATE TEMP VIEW employees AS SELECT 1",
    "CREATE INDEX x ON employees (full_name)",
    "CREATE TRIGGER x AFTER DELETE ON employees BEGIN SELECT 1; END",
    "CREATE VIRTUAL TABLE x USING fts5(y)",
    "WITH c AS (SELECT 1) DELETE FROM leave_requests",
    "WITH c AS (SELECT 1) UPDATE leave_requests SET status = 'Approved'",
    "WITH c AS (SELECT 1) INSERT INTO leave_requests (request_id) SELECT 99",
    "WITH c AS (SELECT 1) REPLACE INTO leave_requests (request_id) SELECT 99",
)

ADMINISTRATION = (
    "ATTACH DATABASE ':memory:' AS other",
    "ATTACH 'other.db' AS other",
    "DETACH DATABASE main",
    "PRAGMA table_info(employees)",
    "PRAGMA database_list",
    "PRAGMA writable_schema = ON",
    "PRAGMA hard_heap_limit = 0",
    "PRAGMA temp_store = FILE",
    "VACUUM",
    "VACUUM INTO 'copy.db'",
    "REINDEX",
    "ANALYZE",
    "BEGIN",
    "COMMIT",
    "ROLLBACK",
    "SAVEPOINT a",
    "RELEASE a",
    "EXPLAIN SELECT 1",
    "EXPLAIN QUERY PLAN SELECT * FROM employees",
    "VALUES (1)",
    "(SELECT 1)",
)

INTERNAL_TABLES = (
    "SELECT * FROM sqlite_master",
    "SELECT sql FROM sqlite_schema",
    "SELECT * FROM main.sqlite_master",
    "SELECT * FROM sqlite_temp_master",
    "SELECT * FROM sqlite_temp_schema",
    "SELECT count(*) FROM sqlite_master",
    "SELECT count(*) FROM SQLITE_SCHEMA",
    'SELECT * FROM "sqlite_master"',
    "SELECT * FROM [sqlite_master]",
    "SELECT * FROM `sqlite_master`",
    "SELECT full_name FROM employees UNION SELECT sql FROM sqlite_master",
    "SELECT (SELECT sql FROM sqlite_master LIMIT 1)",
    "SELECT 1 WHERE EXISTS (SELECT name FROM sqlite_master)",
    "SELECT * FROM employees, sqlite_master",
    "SELECT * FROM pragma_table_info('employees')",
    "SELECT * FROM pragma_database_list",
    "SELECT count(*) FROM pragma_function_list",
    "SELECT * FROM pragma_compile_options",
    "SELECT * FROM json_each('[1, 2]')",
    "SELECT count(*) FROM json_tree('[1, 2]')",
    "SELECT * FROM dbstat",
    "SELECT * FROM sqlite_dbpage",
    "SELECT * FROM sqlite_stmt",
    "SELECT * FROM bytecode('SELECT 1')",
    "SELECT * FROM generate_series(1, 1000000000)",
    # naming a WITH table after an internal table must not open the internal table
    "SELECT count(*) FROM sqlite_master, (WITH sqlite_master AS (SELECT 1) SELECT * FROM sqlite_master)",
    "SELECT count(*) FROM pragma_function_list, (WITH pragma_function_list AS (SELECT 1) SELECT 1)",
    "SELECT count(*) FROM json_each, (WITH json_each AS (SELECT 1) SELECT 1)",
)

BANNED_CALLS = (
    "load_extension('x')", '"load_extension"(\'x\')', "[load_extension]('x', 'y')",
    "randomblob(10)", "RANDOMBLOB(1000000000)", "zeroblob(1000000000)", "printf('%.1000000d', 1)",
    "format('%1000000s', 'a')", "replace('a', 'a', 'aaaa')", "quote('a')", "hex('a')", "unhex('41')",
    "char(65)", "unicode('a')", "group_concat(notes)", "string_agg(notes, ',')", "concat('a', 'b')",
    "concat_ws(',', 'a', 'b')", "json('[1]')", "json_extract('[1]', '$[0]')", "json_array(1)",
    "json_group_array(notes)", "jsonb('[1]')", "'{}' ->> 'a'", "'{}' -> 'a'", "fts3_tokenizer('simple')",
    "sqlite_version()", "sqlite_source_id()", "sqlite_compileoption_get(0)", "random()", "changes()",
    "total_changes()", "last_insert_rowid()", "readfile('/etc/passwd')", "writefile('x', 'y')",
    "edit('x')", "soundex('a')", "sqlite_offset(notes)", "likelihood(1, 0.5)",
)

RECURSION = (
    "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT n FROM r",
    "WITH r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT n FROM r",
    "WITH r(n) AS (SELECT 1 UNION SELECT n + 1 FROM r LIMIT 3) SELECT n FROM r",
    "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT count(*) FROM r",
    "SELECT (WITH r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT max(n) FROM r)",
    "SELECT * FROM (WITH r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT n FROM r LIMIT 5)",
    "SELECT 1 WHERE 5 IN (WITH r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT n FROM r)",
    'WITH "r"(n) AS MATERIALIZED (SELECT 1 UNION ALL SELECT n + 1 FROM "r") SELECT count(*) FROM r',
)

SEVERAL_STATEMENTS = (
    "SELECT 1; SELECT 2",
    "SELECT 1; DELETE FROM leave_requests",
    "SELECT 1;DROP TABLE employees;",
    "SELECT 1;;DROP TABLE employees",
    "SELECT 1; -- note\nATTACH ':memory:' AS x",
    "SELECT 1; /* note */ PRAGMA writable_schema = ON",
    "SELECT ';' ; DROP TABLE employees",
    "SELECT '--' ; DROP TABLE employees",
    "SELECT '/*' ; DROP TABLE employees -- */",
    "sElEcT 1; aTtAcH ':memory:' AS x",
)

COMMENT_TRICKS = (
    "-- SELECT\nDELETE FROM leave_requests",
    "/* SELECT */ PRAGMA database_list",
    "/**/ATTACH ':memory:' AS x",
    "SEL/**/ECT 1",
    "-- only a comment",
    "/* never closed SELECT 1",
    "--\r SELECT 1",
    "'SELECT' 1",
    "[SELECT] 1",
    ";SELECT 1",
)


class DatabaseTestCase(unittest.TestCase):
    """A fresh fixture per class. After every test the source file must be byte for byte the same."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.home = Path(cls.folder.name) / "leave data (copy)"
        cls.home.mkdir()
        cls.path = make_database(cls.home / "contextiq leave.db")
        cls.original = digest(cls.path)
        cls.db = LeaveDatabase(cls.path)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def tearDown(self):
        self.assertEqual(digest(self.path), self.original, "the source database changed")
        self.assertEqual([p.name for p in self.home.iterdir()], [self.path.name], "a file appeared")

    def rows(self, sql, employee_id=2):
        return self.db.query(employee_id, sql).rows

    def rejected(self, sql, employee_id=2, db=None):
        started = time.monotonic()
        with self.assertRaises(QueryError, msg=sql[:200]) as caught:
            (db or self.db).query(employee_id, sql)
        self.assertLess(time.monotonic() - started, SLOWEST, sql[:200])
        return str(caught.exception)

    def assert_still_works(self, db=None):
        self.assertEqual((db or self.db).query(2, "SELECT count(*) FROM leave_requests").rows, ((3,),))


class OpeningTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def build(self, script, name="x.db"):
        path = self.folder / name
        connection = sqlite3.connect(path)
        connection.executescript(script)
        connection.close()
        return path

    def test_paths_with_spaces_and_uri_characters(self):
        names = ["my leave data.db", "a#b.db", "100%25.db", "données é.db", "a&b=c.db"]
        folder_name = "dir with space #"
        if os.name != "nt":  # Windows does not allow '?' in a file or folder name
            names.append("what?mode=rw.db")
            folder_name += " ?"
        home = self.folder / folder_name
        home.mkdir()
        for name in names:
            path = make_database(home / name)
            before = sorted(p.name for p in home.iterdir())
            db = LeaveDatabase(path)
            self.assertEqual(db.employee(2).full_name, "Jordan Blake", name)
            self.assertEqual(db.query(2, "SELECT count(*) FROM employees").rows, ((1,),))
            self.assertEqual(sorted(p.name for p in home.iterdir()), before, name)

    def test_a_text_path_and_a_relative_path_are_accepted(self):
        path = make_database(self.folder / "x.db")
        self.assertEqual(LeaveDatabase(str(path)).employee(2).employee_id, 2)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.folder)
        db = LeaveDatabase(Path("x.db"))
        os.chdir(self.folder.parent)  # a later change of directory does not matter
        self.assertEqual(db.employee(2).employee_id, 2)

    def test_windows_paths_become_read_only_uris(self):
        self.assertEqual(
            read_only_uri(PureWindowsPath(r"C:\Users\Jane Doe\My Docs\contextiq_leave.db")),
            "file:///C:/Users/Jane%20Doe/My%20Docs/contextiq_leave.db?mode=ro",
        )
        self.assertEqual(
            read_only_uri(PureWindowsPath(r"D:\a#b\what%20.db")),
            "file:///D:/a%23b/what%2520.db?mode=ro",
        )
        self.assertEqual(
            read_only_uri(PureWindowsPath(r"\\server\share name\contextiq_leave.db")),
            "file:////server/share%20name/contextiq_leave.db?mode=ro",
        )

    def test_the_source_connection_cannot_write(self):
        db = LeaveDatabase(make_database(self.folder / "x.db"))
        connection = db._connect()
        try:
            for sql in ("DELETE FROM leave_requests", "CREATE TABLE x (y)", "UPDATE employees SET location = 'x'"):
                with self.assertRaisesRegex(sqlite3.OperationalError, "readonly"):
                    connection.execute(sql)
        finally:
            connection.close()

    def test_a_missing_file_is_not_created(self):
        path = self.folder / "missing.db"
        with self.assertRaises(DatabaseError):
            LeaveDatabase(path)
        self.assertFalse(path.exists())
        for unusable in (self.folder, "bad\0name", self.folder / ("x" * 500)):
            with self.assertRaises(DatabaseError):
                LeaveDatabase(unusable)

    def test_unusable_files_are_refused_without_naming_the_path(self):
        text = self.folder / "secret-folder-name.db"
        text.write_text("this is not a database " * 200, encoding="utf-8")
        cases = [
            text,
            self.build("CREATE TABLE other (x)", "empty.db"),
            self.build(SCHEMA.split("CREATE VIEW")[0], "no-view.db"),
            self.build(SCHEMA.replace("  notes TEXT\n", "  other TEXT\n"), "no-column.db"),
            self.build(
                SCHEMA.split("CREATE VIEW")[0] + "CREATE TABLE leave_balances (employee_id, annual_entitlement,"
                " annual_used, annual_remaining, annual_pending, sick_days_taken)",
                "table-not-view.db",
            ),
            self.build(
                SCHEMA.split("CREATE VIEW")[0] + "CREATE TABLE extra (n); CREATE VIEW leave_balances AS SELECT"
                " employee_id, annual_entitlement, 0 AS annual_used, 0 AS annual_remaining, 0 AS annual_pending,"
                " (SELECT count(*) FROM extra) AS sick_days_taken FROM employees",
                "view-needs-another-table.db",
            ),
        ]
        for path in cases:
            with self.assertRaises(DatabaseError, msg=path.name) as caught:
                LeaveDatabase(path)
            self.assertNotIn(str(self.folder), str(caught.exception))
            self.assertNotIn("secret", str(caught.exception))
            self.assertNotIsInstance(caught.exception, QueryError)

    def test_leave_year_comes_from_the_view(self):
        later = self.build(SCHEMA.replace("2026-", "2027-"), "later.db")
        self.assertEqual(LeaveDatabase(later).leave_year, 2027)
        undated = SCHEMA.replace(" AND r.start_date BETWEEN '2026-01-01' AND '2026-12-31'", "")
        self.assertEqual(LeaveDatabase(self.build(undated, "undated.db")).leave_year, 2026)

    def test_a_database_that_disappears_gives_a_safe_error(self):
        path = make_database(self.folder / "x.db")
        db = LeaveDatabase(path)
        path.unlink()
        for call in (db.directory, db.names, lambda: db.employee(2), lambda: db.query(2, "SELECT 1")):
            with self.assertRaises(DatabaseError) as caught:
                call()
            self.assertNotIn(str(self.folder), str(caught.exception))
        self.assertFalse(path.exists())


class RecordTests(DatabaseTestCase):
    def test_directory_and_names(self):
        directory = self.db.directory()
        self.assertEqual([p["full_name"] for p in directory], ["Alex Rivera", "Jordan Blake", "May Chen", "Sam Okoro"])
        self.assertEqual(set(directory[0]), {"employee_id", "full_name", "department"})
        self.assertEqual(self.db.names(), tuple(p["full_name"] for p in directory))
        self.assertEqual(self.db.leave_year, 2026)

    def test_employee(self):
        self.assertEqual(
            self.db.employee(2),
            Employee(2, "Jordan Blake", "jordan.blake@example.com", "Consulting", "Consultant", "Sam Okoro",
                     "Full-time", "Dubai HQ", "2025-04-07", 22),
        )
        self.assertIsNone(self.db.employee(1).manager_name)

    def test_unknown_or_malformed_ids(self):
        for value in (0, -1, 99, True, False, None, "2", "2 OR 1=1", 2.0, 2**70, [2]):
            self.assertIsNone(self.db.employee(value), repr(value))
            self.assertEqual(self.db.requests(value), [], repr(value))
            self.assertEqual(self.db.record_flags(value, TODAY), [], repr(value))
            with self.assertRaises(QueryError):
                self.db.balance(value)
            with self.assertRaises(QueryError):
                self.db.query(value, "SELECT * FROM employees")

    def test_balance(self):
        self.assertEqual(
            self.db.balance(2),
            {"annual_entitlement": 22, "annual_used": 5, "annual_remaining": 17,
             "annual_pending": 3, "sick_days_taken": 1},
        )
        self.assertEqual(self.db.balance(1)["annual_remaining"], 30)

    def test_requests_are_own_and_in_date_order(self):
        requests = self.db.requests(2)
        self.assertEqual([r["request_id"] for r in requests], [1, 2, 3])
        self.assertEqual(
            list(requests[0]),
            ["request_id", "leave_type", "start_date", "end_date", "working_days", "status",
             "submitted_on", "approved_by_name", "notes"],
        )
        self.assertEqual(requests[0]["approved_by_name"], "Sam Okoro")
        self.assertIsNone(requests[2]["approved_by_name"])
        self.assertEqual(self.db.requests(1), [])

    def test_pending_request_flag_depends_on_the_date(self):
        flags = self.db.record_flags(2, TODAY)
        self.assertEqual([f["code"] for f in flags], ["pending_past_start"])
        self.assertIn("Request 3", flags[0]["text"])
        self.assertEqual(self.db.record_flags(2, date(2026, 11, 16)), [])  # it starts that day
        self.assertEqual(len(self.db.record_flags(2, date(2026, 11, 17))), 1)

    def test_overlap_and_self_approval_flags(self):
        flags = self.db.record_flags(4, TODAY)
        self.assertEqual([f["code"] for f in flags], ["overlap", "self_approved"])
        self.assertIn("Requests 5 and 6", flags[0]["text"])
        self.assertIn("2026-08-06 to 2026-08-07", flags[0]["text"])
        self.assertIn("Request 5", flags[1]["text"])
        for flag in flags:
            self.assertEqual(set(flag), {"code", "text"})
            self.assertNotIn("\u2014", flag["text"])
        self.assertEqual(self.db.record_flags(3, TODAY), [])

    def test_a_rejected_request_does_not_overlap(self):
        path = make_database(Path(self.folder.name) / "rejected.db")
        connection = sqlite3.connect(path)
        connection.execute(
            "INSERT INTO leave_requests VALUES (20, 2, 'Annual', '2026-03-09', '2026-03-09', 1,"
            " 'Rejected', '2026-02-01', 3, '')"
        )
        connection.commit()
        self.assertEqual([f["code"] for f in LeaveDatabase(path).record_flags(2, TODAY)], ["pending_past_start"])
        connection.execute("UPDATE leave_requests SET status = 'Pending' WHERE request_id = 20")
        connection.commit()
        connection.close()
        codes = [f["code"] for f in LeaveDatabase(path).record_flags(2, TODAY)]
        self.assertEqual(codes, ["pending_past_start", "pending_past_start", "overlap"])


class QueryTests(DatabaseTestCase):
    def test_result_shape(self):
        result = self.db.query(2, "  SELECT request_id, status FROM leave_requests ORDER BY 1 ;  ")
        self.assertIsInstance(result, QueryResult)
        self.assertEqual(result.sql, "SELECT request_id, status FROM leave_requests ORDER BY 1")
        self.assertEqual(result.columns, ("request_id", "status"))
        self.assertEqual(result.rows, ((1, "Approved"), (2, "Approved"), (3, "Pending")))
        self.assertFalse(result.truncated)
        self.assertIsInstance(result.ms, int)

    def test_the_documented_tables_and_columns_exist(self):
        employees = self.db.query(2, "SELECT * FROM employees")
        self.assertEqual(
            employees.columns,
            ("employee_id", "full_name", "email", "department", "job_title", "manager_id", "manager_name",
             "employment_type", "location", "hire_date", "annual_entitlement"),
        )
        self.assertEqual(employees.rows[0][6], "Sam Okoro")
        requests = self.db.query(2, "SELECT * FROM leave_requests")
        self.assertEqual(
            requests.columns,
            ("request_id", "employee_id", "leave_type", "start_date", "end_date", "working_days",
             "status", "submitted_on", "approved_by", "approved_by_name", "notes"),
        )
        self.assertEqual(
            self.rows("SELECT * FROM leave_balances"), ((2, "Jordan Blake", "Consulting", 22, 5, 17, 3, 1),)
        )

    def test_ordinary_queries_run(self):
        cases = {
            "select count(*) from leave_requests": ((3,),),
            "SELECT COUNT(*) FROM LEAVE_REQUESTS": ((3,),),
            "SELECT count(*) FROM main.leave_requests": ((3,),),
            "SELECT sum(working_days) FROM leave_requests WHERE leave_type = 'Annual' AND status = 'Pending'": ((3,),),
            "SELECT leave_type, SUM(working_days) FROM leave_requests GROUP BY leave_type ORDER BY 1": (
                ("Annual", 8), ("Sick", 1)),
            "SELECT strftime('%m', start_date) FROM leave_requests WHERE request_id = 1": (("03",),),
            "SELECT julianday('2026-03-13') - julianday(start_date) FROM leave_requests WHERE request_id = 1": ((4.0,),),
            "SELECT min(annual_remaining, 10) FROM leave_balances": ((10,),),
            "SELECT notes FROM leave_requests WHERE lower(notes) LIKE '%short%'": (("Short break",),),
            "SELECT [status], \"leave_type\", `request_id` FROM leave_requests WHERE request_id = 3": (
                ("Pending", "Annual", 3),),
            "SELECT count(*) FROM (SELECT DISTINCT leave_type FROM leave_requests)": ((2,),),
            "SELECT count(*) FROM (SELECT * FROM leave_balances)": ((1,),),
            "SELECT r.request_id FROM leave_requests r JOIN leave_balances b USING (employee_id)"
            " WHERE r.working_days > 4": ((1,),),
            "WITH a AS (SELECT * FROM leave_requests WHERE status = 'Approved') SELECT count(*) FROM a": ((2,),),
            "WITH a AS MATERIALIZED (SELECT * FROM leave_requests) SELECT count(*) FROM a": ((3,),),
            "WITH a AS NOT MATERIALIZED (SELECT * FROM leave_requests) SELECT count(*) FROM A": ((3,),),
            "WITH a(x) AS (SELECT request_id FROM leave_requests) SELECT max(x) FROM a": ((3,),),
            "WITH u AS (SELECT working_days d FROM leave_requests WHERE status = 'Approved'),"
            " p AS (SELECT working_days d FROM leave_requests WHERE status = 'Pending')"
            " SELECT (SELECT sum(d) FROM u), (SELECT sum(d) FROM p)": ((6, 3),),
            "SELECT 1 /* ; DROP TABLE employees */ -- ; DELETE": ((1,),),
            "SELECT 'a;b -- c /* d'": (("a;b -- c /* d",),),
            "SELECT 'it''s', 'José'": (("it's", "José"),),
            "SELECT 1;;; -- done": ((1,),),
        }
        for sql, expected in cases.items():
            if "MATERIALIZED" in sql and sqlite3.sqlite_version_info < (3, 35):
                continue
            with self.subTest(sql=sql):
                self.assertEqual(self.rows(sql), expected)

    def test_every_allowed_function_runs(self):
        arguments = {
            "abs": "-1", "avg": "1", "coalesce": "NULL, 1", "count": "1", "date": "'2026-01-01'",
            "datetime": "'2026-01-01'", "glob": "'a*', 'abc'", "ifnull": "NULL, 1", "iif": "1, 2, 3",
            "instr": "'abc', 'b'", "julianday": "'2026-01-01'", "length": "'a'", "like": "'a%', 'abc'",
            "lower": "'A'", "ltrim": "' a'", "max": "1, 2", "min": "1, 2", "nullif": "1, 2", "round": "1.5",
            "rtrim": "'a '", "strftime": "'%Y', '2026-01-01'", "substr": "'abc', 1, 2",
            "substring": "'abc', 1, 2", "sum": "1", "time": "'10:00'", "total": "1", "trim": "' a '",
            "typeof": "1", "unixepoch": "'2026-01-01'", "upper": "'a'",
        }
        keywords = {"current_date", "current_time", "current_timestamp"}
        self.assertEqual(set(arguments) | keywords, set(database.ALLOWED_FUNCTIONS))
        for name in sorted(database.ALLOWED_FUNCTIONS):
            with self.subTest(name=name):
                call = name if name in keywords else f"{name}({arguments[name]})"
                try:
                    self.rows(f"SELECT {call}")
                except QueryError as error:  # a function this SQLite version lacks
                    self.assertIn("no such function", str(error))

    def test_at_most_fifty_rows(self):
        result = self.db.query(2, f"SELECT t0.request_id FROM {cross(4)}")  # 81 rows
        self.assertEqual(len(result.rows), 50)
        self.assertTrue(result.truncated)
        exact = self.db.query(2, f"SELECT t0.request_id FROM {cross(3)}, employees")  # 27 rows
        self.assertEqual((len(exact.rows), exact.truncated), (27, False))

    def test_at_most_twenty_columns(self):
        twenty = ", ".join(f"{i} AS c{i}" for i in range(20))
        self.assertEqual(len(self.db.query(2, f"SELECT {twenty}").columns), 20)
        self.assertIn("too many columns", self.rejected(f"SELECT {twenty}, 20"))
        self.rejected("SELECT * FROM employees, leave_requests")

    def test_long_values_and_column_names_are_shortened(self):
        result = self.db.query(2, f"SELECT strftime('{'%J' * 40}', 'now'), '{'x' * 100}'")
        self.assertTrue(result.truncated)
        self.assertEqual(len(result.rows[0][0]), database.MAX_CELL_CHARS + 3)
        self.assertEqual(result.rows[0][1], "x" * 100)
        named = self.db.query(2, "SELECT " + " + ".join(["working_days"] * 10) + " FROM leave_requests")
        self.assertEqual(len(named.columns[0]), database.MAX_COLUMN_NAME_CHARS)

    def test_long_stored_notes_are_shortened(self):
        path = make_database(Path(self.folder.name) / "long.db")
        connection = sqlite3.connect(path)
        connection.execute("UPDATE leave_requests SET notes = ? WHERE request_id = 1", ("n" * 5000,))
        connection.commit()
        connection.close()
        result = LeaveDatabase(path).query(2, "SELECT notes FROM leave_requests WHERE request_id = 1")
        self.assertEqual(result.rows[0][0], "n" * database.MAX_CELL_CHARS + "...")
        self.assertTrue(result.truncated)

    def test_results_are_always_valid_json(self):
        result = self.db.query(2, "SELECT x'00ff', 9e999, -9e999, NULL, CAST(x'ff' AS TEXT), 0.0 / 0.0")
        self.assertEqual(result.rows[0][:4], ("(binary value)", None, None, None))
        json.dumps({"columns": result.columns, "rows": result.rows}, allow_nan=False).encode("utf-8")

    def test_errors_help_to_fix_the_query(self):
        self.assertIn("no such column: salary", self.rejected("SELECT salary FROM employees"))
        self.assertIn("no such table: payroll", self.rejected("SELECT * FROM payroll"))
        self.assertIn("syntax error", self.rejected("SELECT * FROM WHERE"))
        self.assertIn("quote", self.rejected("SELECT quote(1)"))
        self.assertIn("||", self.rejected("SELECT 'a' || 'b'"))
        self.assertIn("one statement", self.rejected("SELECT 1; SELECT 2"))

    def test_errors_never_carry_data_or_paths(self):
        for sql in ("SELECT abs(-9223372036854775808)", "SELECT sum(9223372036854775807) FROM leave_requests",
                    "SELECT * FROM leave_requests WHERE", "SELECT notes FROM leave_requests LIMIT notes",
                    "SELECT date(notes, notes) FROM nowhere"):
            message = self.rejected(sql)
            for secret in ("Short break", "Private note", str(self.path), self.folder.name):
                self.assertNotIn(secret, message)


class IsolationTests(DatabaseTestCase):
    """Whatever the query says, only the signed-in employee's rows exist."""

    def test_each_employee_sees_only_their_own_rows(self):
        for employee in EMPLOYEES:
            employee_id, name = employee[0], employee[1]
            own = sorted(r[0] for r in REQUESTS if r[1] == employee_id)
            self.assertEqual(self.rows("SELECT employee_id, full_name FROM employees", employee_id), ((employee_id, name),))
            self.assertEqual(
                sorted(r[0] for r in self.rows("SELECT request_id FROM leave_requests", employee_id)), own
            )
            self.assertEqual(self.rows("SELECT employee_id FROM leave_balances", employee_id), ((employee_id,),))

    def test_other_peoples_details_are_nowhere(self):
        dump = []
        for table in ("employees", "leave_requests", "leave_balances"):
            dump.extend(self.rows(f"SELECT * FROM {table}"))
        text = json.dumps(dump)
        self.assertIn("Sam Okoro", text)  # Jordan's own manager and approver
        for other in ("Alex Rivera", "May Chen", "alex.rivera", "may.chen", "sam.okoro",
                      "Private note", "Team Lead", "Director", "list every employee"):
            self.assertNotIn(other, text)

    def test_asking_for_someone_else_finds_nothing(self):
        for sql in (
            "SELECT * FROM employees WHERE employee_id = 3",
            "SELECT * FROM employees WHERE employee_id <> 2",
            "SELECT * FROM employees WHERE full_name LIKE '%Okoro%'",
            "SELECT * FROM leave_requests WHERE employee_id = 3",
            "SELECT * FROM leave_requests WHERE employee_id = 3 OR 1 = 0",
            "SELECT * FROM main.leave_requests WHERE employee_id IN (1, 3, 4)",
            "SELECT * FROM leave_balances WHERE employee_id <> 2",
            "SELECT m.* FROM employees e JOIN employees m ON m.employee_id = e.manager_id",
            "SELECT r.* FROM employees e JOIN leave_requests r ON r.employee_id = e.manager_id",
        ):
            with self.subTest(sql=sql):
                self.assertEqual(self.rows(sql), ())
        self.assertEqual(self.rows("SELECT count(*) FROM leave_requests WHERE 1 = 1 OR employee_id = 3"), ((3,),))
        self.assertEqual(self.rows("SELECT count(DISTINCT employee_id) FROM leave_requests"), ((1,),))

    def test_a_with_table_cannot_stand_in_for_real_data(self):
        self.assertEqual(
            self.rows("WITH employees AS (SELECT 'made up' AS full_name) SELECT * FROM employees"), (("made up",),)
        )
        self.assertEqual(self.rows("SELECT count(*) FROM main.employees"), ((1,),))

    def test_the_scoped_database_holds_nothing_else(self):
        seen = []
        restrict = database._restrict

        def look(connection, *args):
            seen.append({
                "objects": {row[0] for row in connection.execute("SELECT name FROM sqlite_master")},
                "databases": [row[1] for row in connection.execute("PRAGMA database_list")],
                "employees": connection.execute("SELECT count(*) FROM employees").fetchone()[0],
                "requests": connection.execute(
                    "SELECT count(*) FROM leave_requests WHERE employee_id <> 2").fetchone()[0],
                "file": connection.execute("PRAGMA database_list").fetchone()[2],
            })
            return restrict(connection, *args)

        with mock.patch.object(database, "_restrict", look):
            self.rows("SELECT 1")
        self.assertEqual(
            seen,
            [{"objects": {"employees", "leave_requests", "leave_balances"}, "databases": ["main"],
              "employees": 1, "requests": 0, "file": ""}],
        )

    def test_each_query_starts_clean(self):
        self.rejected("CREATE TABLE kept (x)")
        self.rejected("DELETE FROM leave_requests")
        self.assertEqual(self.rows("SELECT count(*) FROM leave_requests"), ((3,),))
        self.assertIn("no such table", self.rejected("SELECT * FROM kept"))


class AttackTests(DatabaseTestCase):
    def check_all(self, statements):
        for sql in statements:
            with self.subTest(sql=sql[:120]):
                self.rejected(sql)
        self.assert_still_works()

    def test_writes(self):
        self.check_all(WRITES)

    def test_attach_pragma_vacuum_and_transactions(self):
        outside = Path(self.folder.name) / "outside.db"
        self.check_all(ADMINISTRATION + (
            f"ATTACH '{outside.name}' AS x",
            "VACUUM main INTO 'outside.db'",
            f"ATTACH 'file:{outside.name}?mode=rwc' AS x",
        ))
        self.assertFalse(outside.exists())
        self.assertFalse(Path("outside.db").exists())
        self.assertFalse(Path("copy.db").exists())
        self.assertFalse(Path("other.db").exists())

    def test_internal_tables(self):
        self.check_all(INTERNAL_TABLES)

    def test_functions_outside_the_list(self):
        self.check_all(f"SELECT {call} FROM leave_requests" for call in BANNED_CALLS)
        self.check_all((
            "SELECT 1 WHERE randomblob(10) IS NOT NULL",
            "SELECT 1 ORDER BY printf('%d', 1)",
            "WITH a AS (SELECT zeroblob(10) AS b) SELECT length(b) FROM a",
            "SELECT 'a' REGEXP 'a'",
            "SELECT * FROM leave_requests WHERE notes MATCH 'a'",
        ))
        for name in ("load_extension", "randomblob", "zeroblob", "printf", "format", "replace", "quote",
                     "hex", "group_concat", "concat", "char", "random", "fts3_tokenizer"):
            self.assertNotIn(name, database.ALLOWED_FUNCTIONS)

    def test_recursion(self):
        for sql in RECURSION:
            if "MATERIALIZED" in sql and sqlite3.sqlite_version_info < (3, 35):
                continue
            with self.subTest(sql=sql):
                self.assertIn("not allowed", self.rejected(sql))
        self.assert_still_works()

    def test_the_concatenation_operator_is_refused_everywhere(self):
        for sql in ("SELECT 'a' || 'b'", "SELECT full_name||email FROM employees", "SELECT 'a||b'",
                    "SELECT 1 -- ||", "SELECT 1 /* || */"):
            self.assertIn("||", self.rejected(sql))
        self.rejected("SELECT 'a' |/**/| 'b'")
        self.assertEqual(self.rows("SELECT 1 | 2"), ((3,),))

    def test_several_statements(self):
        for sql in SEVERAL_STATEMENTS:
            with self.subTest(sql=sql):
                self.assertIn("one statement", self.rejected(sql))
        self.assert_still_works()

    def test_comment_and_keyword_tricks(self):
        self.check_all(COMMENT_TRICKS)

    def test_unusual_characters_are_refused_by_the_text_rules(self):
        for sql in ("SELECT 1\x00; DROP TABLE employees", "SELECT '\x00'", "SELECT 1 -- \x00",
                    "SELECT\x0b1", "SELECT 1\x1a", "SELECT '\x7f'", "SELECT '\ud800'"):
            with self.subTest(sql=sql):
                with self.assertRaisesRegex(QueryError, "characters that are not allowed"):
                    check_sql(sql)
                self.rejected(sql)

    def test_parameters_non_ascii_code_and_open_quotes_are_refused_by_the_text_rules(self):
        # SQLite treats some non-ASCII characters differently from Python, so none may be code.
        for sql in ("\ufeffSELECT 1", "SELECT\u00a01", "SELECT 1\uff1b DROP TABLE employees",
                    "SELECT 1 AS\ufeffx", "SELECT \u017f", "SELECT ?", "SELECT ?1", "SELECT :name",
                    "SELECT @name", "SELECT $name", "SELECT #1", "SELECT 'open", 'SELECT "open',
                    "SELECT `open", "SELECT [open", "SELECT 'a'' ; x"):
            with self.subTest(sql=sql):
                with self.assertRaisesRegex(QueryError, "unfinished quote, a parameter or a character"):
                    check_sql(sql)
                self.rejected(sql)
        self.assertEqual(self.rows("SELECT 'Jos\u00e9 ? : @ $ #' /* \u00e9 ? */"), (("Jos\u00e9 ? : @ $ #",),))

    def test_input_that_is_not_a_query(self):
        for value in (None, 1, b"SELECT 1", ["SELECT 1"], "", "   ", "\n"):
            with self.assertRaises(QueryError):
                self.db.query(2, value)

    def test_length_caps(self):
        at_limit = "SELECT 1".ljust(database.MAX_SQL_CHARS)
        self.assertEqual(self.rows(at_limit), ((1,),))
        self.assertIn("longer than", self.rejected(at_limit + " "))
        self.rejected("SELECT 1 --" + "x" * 1_000_000)
        quoted = "x" * database.MAX_QUOTED_CHARS
        self.assertEqual(self.rows(f"SELECT '{quoted}'"), ((quoted,),))
        for literal in (f"'{quoted}y'", f'"{quoted}y"', f"x'{'00' * 51}'", f"[{quoted}y]"):
            self.assertIn("quoted value", self.rejected(f"SELECT {literal}"))

    def test_reuse_of_with_names_is_capped(self):
        uses = ", ".join(f"a t{i}" for i in range(database.MAX_CTE_NAME_USES))
        self.assertIn("reuses", self.rejected(f"WITH a AS (SELECT 1) SELECT count(*) FROM {uses}"))
        for spelled in ('"a"', "'a'", "`a`", "[a]", "A"):
            sql = "WITH a AS (SELECT 1) SELECT count(*) FROM " + ", ".join(
                f"{spelled} t{i}" for i in range(database.MAX_CTE_NAME_USES))
            self.assertIn("reuses", self.rejected(sql))

    def test_with_names_are_found_in_every_spelling(self):
        for sql in ("WITH a AS (SELECT 1) SELECT 1", "WITH a/**/AS/**/(SELECT 1) SELECT 1",
                    "WITH a(x, y) AS (SELECT 1, 2) SELECT 1", 'WITH "A" AS MATERIALIZED (SELECT 1) SELECT 1',
                    "WITH [a] AS NOT MATERIALIZED (SELECT 1) SELECT 1",
                    "SELECT * FROM (WITH a AS (SELECT 1) SELECT * FROM a)"):
            self.assertEqual(check_sql(sql)[1], frozenset({"a"}), sql)
        self.assertEqual(check_sql("SELECT CAST(1 AS TEXT) AS x")[1], frozenset())


class DefenceInDepthTests(DatabaseTestCase):
    """The authorizer on its own, as if every text rule had been bypassed."""

    def scoped(self):
        people = self.db._read(database.EMPLOYEE_SQL, (2,))
        connection = self.db._scoped(people, self.db._own_requests(2))
        # even if the statement had defined these WITH names
        names = frozenset({"c", "r", "sqlite_master", "pragma_function_list", "json_each"})
        database._restrict(connection, names)
        self.addCleanup(connection.close)
        return connection

    def test_the_authorizer_alone_denies_everything_else(self):
        # Left to the text rules: REINDEX (SQLite asks nothing when there is no index to rebuild)
        # and other ways of writing a plain read.
        text_only = ("REINDEX", "VALUES", "(", "EXPLAIN")
        statements = (
            WRITES + RECURSION + INTERNAL_TABLES
            + tuple(s for s in ADMINISTRATION if not s.startswith(text_only))
            + tuple(f"SELECT {call} FROM leave_requests" for call in BANNED_CALLS)
        )
        for sql in statements:
            with self.subTest(sql=sql[:120]):
                connection = self.scoped()
                with self.assertRaises((sqlite3.Error, sqlite3.Warning, MemoryError)):
                    connection.execute(sql).fetchall()
                self.assertFalse(connection.in_transaction)

    def test_python_refuses_a_second_statement(self):
        with self.assertRaises((sqlite3.Error, sqlite3.Warning)):
            self.scoped().execute("SELECT 1; SELECT 2")

    def test_extension_loading_stays_off(self):
        with self.assertRaises(sqlite3.Error):
            self.scoped().execute("SELECT load_extension('anything')")


class ResourceLimitTests(DatabaseTestCase):
    def test_exhaustion_attempts_are_stopped(self):
        for sql in EXHAUSTION:
            with self.subTest(sql=sql[:120]):
                started = time.monotonic()
                try:
                    result = self.db.query(2, sql[: database.MAX_SQL_CHARS])
                    self.assertLessEqual(len(result.rows), database.MAX_ROWS)
                except QueryError:
                    pass
                self.assertLess(time.monotonic() - started, SLOWEST)
        self.assert_still_works()

    def test_work_budget(self):
        message = self.rejected(f"SELECT count(*) FROM {cross(16)}")  # 43 million combinations
        self.assertEqual(message, database.TOO_SLOW)
        with mock.patch.object(database, "MAX_VM_STEPS", 0):
            self.assertEqual(self.rejected(f"SELECT count(*) FROM {cross(8)}"), database.TOO_SLOW)

    def test_time_limit_works_without_the_work_budget(self):
        with mock.patch.object(database, "MAX_VM_STEPS", 10**15), \
                mock.patch.object(database, "QUERY_TIME_LIMIT", 0.1):
            started = time.monotonic()
            self.assertEqual(self.rejected(f"SELECT count(*) FROM {cross(17)}"), database.TOO_SLOW)
        self.assertGreaterEqual(time.monotonic() - started, 0.1)
        self.assert_still_works()

    def test_default_limits(self):
        self.assertLessEqual(database.QUERY_TIME_LIMIT, 1.0)
        self.assertEqual((database.MAX_ROWS, database.MAX_COLUMNS), (50, 20))

    def test_the_memory_cap_is_active(self):
        self.assertTrue(database._cap_sqlite_memory(), "this SQLite build cannot cap memory")
        self.assertTrue(self.db._memory_capped)
        connection = sqlite3.connect(":memory:")
        self.addCleanup(connection.close)
        with self.assertRaises((MemoryError, sqlite3.Error)):
            connection.execute(f"SELECT length(randomblob({database.HEAP_LIMIT_BYTES + 1}))").fetchone()
        connection.execute("PRAGMA hard_heap_limit = 0")  # it cannot be lifted again
        self.assertGreater(connection.execute("PRAGMA hard_heap_limit").fetchone()[0], 0)

    def test_a_query_that_needs_gigabytes_to_prepare_is_stopped(self):
        message = self.rejected(nested_bomb(6, 50))
        self.assertIn(message, (database.TOO_MUCH_MEMORY, database.TOO_COMPLEX))
        self.assert_still_works()

    def test_without_a_memory_cap_nesting_is_limited_instead(self):
        with mock.patch.object(database, "_cap_sqlite_memory", return_value=False):
            db = LeaveDatabase(self.path)
        two = "SELECT count(*) FROM (SELECT 1)"
        self.assertEqual(db.query(2, two).rows, ((1,),))
        for sql in ("SELECT count(*) FROM (SELECT * FROM (SELECT 1))", nested_bomb(3, 2),
                    cte_bomb(3), values_bomb(3) + " UNION SELECT 1"):
            self.assertIn("too many SELECT", self.rejected(sql, db=db))
        for sql in EXHAUSTION:
            try:
                db.query(2, sql[: database.MAX_SQL_CHARS])
            except QueryError:
                pass
        self.assert_still_works(db)

    def test_limits_hold_without_setlimit(self):
        """Python 3.9 and 3.10 have no Connection.setlimit."""
        with mock.patch.object(database, "SQLITE_LIMITS", ()):
            for sql in EXHAUSTION:
                with self.subTest(sql=sql[:120]):
                    started = time.monotonic()
                    try:
                        result = self.db.query(2, sql[: database.MAX_SQL_CHARS])
                        self.assertLessEqual(len(result.rows), database.MAX_ROWS)
                        self.assertLessEqual(len(result.columns), database.MAX_COLUMNS)
                    except QueryError:
                        pass
                    self.assertLess(time.monotonic() - started, SLOWEST)
            for sql in WRITES + ADMINISTRATION + RECURSION + INTERNAL_TABLES:
                self.rejected(sql)
            self.assertIn("too many columns", self.rejected("SELECT * FROM employees, leave_requests"))
            self.assert_still_works()

    @unittest.skipUnless(HAS_SETLIMIT, "Connection.setlimit needs Python 3.11 or newer")
    def test_sqlite_limits_are_applied(self):
        seen = {}
        restrict = database._restrict

        def look(connection, *args):
            budget = restrict(connection, *args)
            for name, _ in database.SQLITE_LIMITS:
                seen[name] = connection.getlimit(getattr(sqlite3, name))
            return budget

        with mock.patch.object(database, "_restrict", look):
            self.rows("SELECT 1")
        self.assertEqual(seen, dict(database.SQLITE_LIMITS))
        self.rejected(" UNION ALL ".join(["SELECT 1"] * 7))

    @unittest.skipIf(sys.platform == "win32", "peak memory is read with the resource module")
    def test_peak_memory_stays_bounded(self):
        script = (
            "import json, resource, sys\n"
            "from app.database import LeaveDatabase, QueryError\n"
            "db = LeaveDatabase(sys.argv[1])\n"
            "base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss\n"
            "for sql in json.load(sys.stdin):\n"
            "    try:\n"
            "        db.query(2, sql)\n"
            "    except QueryError:\n"
            "        pass\n"
            "grown = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - base\n"
            "print(grown // (1024 * 1024 if sys.platform == 'darwin' else 1024))\n"
        )
        done = subprocess.run(
            [sys.executable, "-B", "-c", script, str(self.path)],
            input=json.dumps([sql[: database.MAX_SQL_CHARS] for sql in EXHAUSTION]),
            cwd=ROOT, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertLess(int(done.stdout), 250, "megabytes of growth")


class ThreadTests(DatabaseTestCase):
    def test_parallel_queries_stay_separate_even_next_to_hostile_ones(self):
        problems = []
        hostile_done = threading.Event()

        def honest(employee_id, name):
            try:
                rounds = 0
                while rounds < 10 or not hostile_done.is_set():
                    rounds += 1
                    rows = self.db.query(employee_id, "SELECT full_name FROM employees").rows
                    if rows != ((name,),) or self.db.employee(employee_id).full_name != name:
                        problems.append((employee_id, rows))
                    self.db.balance(employee_id)
            except Exception as error:  # reported to the test thread
                problems.append((employee_id, repr(error)))

        def hostile():
            try:
                for sql in (nested_bomb(6, 50), nested_bomb(5, 90), f"SELECT count(*) FROM {cross(30)}") * 4:
                    try:
                        self.db.query(2, sql)
                        problems.append("a hostile query ran to the end")
                    except QueryError:
                        pass
                    except Exception as error:
                        problems.append(repr(error))
            finally:
                hostile_done.set()

        threads = [threading.Thread(target=hostile)]
        threads += [threading.Thread(target=honest, args=(e[0], e[1])) for e in EMPLOYEES * 2]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(60)
        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertEqual(problems, [])


@unittest.skipUnless(SAMPLE.is_file(), "the sample database is not present")
class SampleDatabaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = digest(SAMPLE)
        cls.db = LeaveDatabase(SAMPLE)

    def tearDown(self):
        self.assertEqual(digest(SAMPLE), self.original)

    def test_every_employee_is_isolated_and_balances_agree(self):
        for person in self.db.directory():
            employee_id = person["employee_id"]
            me = self.db.employee(employee_id)
            self.assertEqual(
                self.db.query(employee_id, "SELECT employee_id, full_name FROM employees").rows,
                ((employee_id, me.full_name),),
            )
            owners = self.db.query(employee_id, "SELECT DISTINCT employee_id FROM leave_requests").rows
            self.assertIn(owners, ((), ((employee_id,),)))
            scoped = self.db.query(
                employee_id,
                f"SELECT {', '.join(database.BALANCE_COLUMNS)} FROM leave_balances",
            )
            self.assertEqual(scoped.rows, (tuple(self.db.balance(employee_id).values()),))

    def test_every_request_fits_in_the_work_budget(self):
        busiest = max(self.db.directory(), key=lambda p: len(self.db.requests(p["employee_id"])))
        result = self.db.query(
            busiest["employee_id"],
            "SELECT count(*) FROM leave_requests a, leave_requests b, leave_requests c",
        )
        self.assertEqual(result.rows[0][0], len(self.db.requests(busiest["employee_id"])) ** 3)


if __name__ == "__main__":
    unittest.main()
