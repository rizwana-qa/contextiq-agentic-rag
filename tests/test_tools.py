"""The tool registry and the three tools: policy search, own leave records and the notice planner."""
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

from app.assistant import CONTEXT_SECTIONS
from app.database import LeaveDatabase
from app.guardrails import NOT_FOUND
from app.knowledge import load_policy
from app.planner import plan
from app.retrieval import Retriever
from app.tools import Tool, ToolContext, ToolRegistry, ToolResult, build_registry
from tests.leave_fixture import TODAY, make_database

POLICY = load_policy()
RETRIEVER = Retriever(POLICY)


class ToolTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.db = LeaveDatabase(make_database(Path(cls.folder.name) / "leave.db"))
        cls.registry = build_registry(RETRIEVER, POLICY, cls.db)
        cls.jordan = ToolContext(cls.db.employee(2), TODAY)
        cls.nobody = ToolContext(None, TODAY)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def call(self, name, arguments, context=None):
        result = self.registry.call(name, arguments, context or self.jordan)
        self.assertIsInstance(result, ToolResult)
        self.assertIsInstance(result.ms, int)
        self.assertGreaterEqual(result.ms, 0)
        # what the model and the interface receive must always be sendable
        json.dumps(
            [result.content, result.summary, result.sql, result.sources], allow_nan=False, ensure_ascii=False
        ).encode("utf-8")
        return result

    def assert_failed(self, result):
        self.assertFalse(result.ok)
        self.assertEqual(list(result.content), ["error"])
        self.assertTrue(result.content["error"])
        self.assertEqual(result.sources, [])
        return result.content["error"]


class RegistryTests(ToolTestCase):
    def test_names_and_lookup(self):
        self.assertEqual(self.registry.names, ("search_leave_policy", "query_leave_database", "notice_planner"))
        self.assertEqual(self.registry.get("notice_planner").name, "notice_planner")
        for unknown in ("", "nope", None, 3, ["notice_planner"]):
            self.assertIsNone(self.registry.get(unknown))

    def test_without_a_database_there_is_no_records_tool(self):
        registry = build_registry(RETRIEVER, POLICY, None)
        self.assertEqual(registry.names, ("search_leave_policy", "notice_planner"))
        result = registry.call("query_leave_database", {"sql": "SELECT 1"}, self.jordan)
        self.assertEqual(self.assert_failed(result), "Unknown tool.")

    def test_schemas(self):
        schemas = self.registry.schemas()
        self.assertEqual([s["function"]["name"] for s in schemas], list(self.registry.names))
        for schema in schemas:
            self.assertEqual(schema["type"], "function")
            self.assertEqual(set(schema["function"]), {"name", "description", "parameters"})
            parameters = schema["function"]["parameters"]
            self.assertEqual(parameters["type"], "object")
            self.assertFalse(parameters["additionalProperties"])
            self.assertTrue(set(parameters["required"]) <= set(parameters["properties"]))
        json.dumps(schemas)

    def test_no_tool_lets_the_caller_choose_the_employee_or_the_date(self):
        arguments = {name for s in self.registry.schemas() for name in s["function"]["parameters"]["properties"]}
        self.assertEqual(arguments, {"query", "sql", "working_days", "start_date"})

    def test_changing_a_returned_schema_changes_nothing(self):
        self.registry.schemas()[0]["function"]["parameters"]["properties"].clear()
        self.assertIn("query", self.registry.schemas()[0]["function"]["parameters"]["properties"])

    def test_labels_and_wording(self):
        for name in self.registry.names:
            tool = self.registry.get(name)
            self.assertTrue(tool.label and tool.description)
            self.assertNotIn(chr(0x2014), tool.label + tool.description + json.dumps(tool.parameters))
        self.assertEqual(self.registry.get("search_leave_policy").label, "Searching the policy")

    def test_duplicate_names_are_refused(self):
        tool = self.registry.get("notice_planner")
        with self.assertRaises(ValueError):
            ToolRegistry([tool, tool])

    def test_unknown_tool(self):
        for name in ("delete_records", "", None, 7):
            self.assertEqual(self.assert_failed(self.call(name, {})), "Unknown tool.")

    def test_arguments_may_be_a_json_string_or_a_dictionary(self):
        for arguments in ('{"working_days": 3}', {"working_days": 3}):
            self.assertTrue(self.call("notice_planner", arguments).ok)

    def test_bad_json_and_wrong_shapes(self):
        for arguments in ("{", "not json", "[1]", '"text"', "3", "null", "", "   ", None, 5, [], ("a",),
                          "[" * 50_000, "{" + " " * 20_000 + "}", '{"a":' * 3000):
            with self.subTest(arguments=str(arguments)[:40]):
                self.assert_failed(self.call("search_leave_policy", arguments))

    def test_missing_extra_and_wrong_types(self):
        cases = (
            ("search_leave_policy", {}),
            ("search_leave_policy", {"query": None}),
            ("search_leave_policy", {"query": 5}),
            ("search_leave_policy", {"query": ["sick leave"]}),
            ("search_leave_policy", {"query": "sick leave", "limit": 50}),
            ("query_leave_database", {"sql": {"text": "SELECT 1"}}),
            ("query_leave_database", {"sql": "SELECT 1", "employee_id": 3}),
            ("query_leave_database", {"query": "SELECT 1"}),
            ("notice_planner", {"start_date": "2026-12-20"}),
            ("notice_planner", {"working_days": "10"}),
            ("notice_planner", {"working_days": True}),
            ("notice_planner", {"working_days": 3, "start_date": 20261220}),
            ("notice_planner", {"working_days": 3, "today": "2020-01-01"}),
        )
        for name, arguments in cases:
            with self.subTest(name=name, arguments=arguments):
                result = self.call(name, arguments)
                self.assert_failed(result)
                self.assertIsNone(result.sql)

    def test_messages_say_what_was_wrong(self):
        self.assertIn("Missing argument: query", self.assert_failed(self.call("search_leave_policy", {})))
        self.assertIn("Unknown argument: limit",
                      self.assert_failed(self.call("search_leave_policy", {"query": "x", "limit": 1})))
        self.assertIn("working_days", self.assert_failed(self.call("notice_planner", {"working_days": "3"})))
        self.assert_failed(self.call("search_leave_policy", {"query": "x", "\ud800" * 100: 1}))

    def test_a_crashing_tool_leaks_nothing(self):
        def crash(arguments, context):
            raise RuntimeError("password=hunter2 at /srv/private/path")

        def not_a_result(arguments, context):
            return None

        def unsendable(arguments, context):
            return ToolResult(True, {"value": object()}, "done")

        def not_a_number(arguments, context):
            return ToolResult(True, {"value": float("nan")}, "done")

        empty = {"type": "object", "properties": {}, "required": []}
        for run in (crash, not_a_result, unsendable, not_a_number):
            registry = ToolRegistry([Tool("broken", "Broken", "A test tool.", empty, run)])
            result = registry.call("broken", {}, self.jordan)
            message = self.assert_failed(result)
            self.assertNotIn("hunter2", message + result.summary)
            self.assertNotIn("/srv", message + result.summary)


class PolicySearchTests(ToolTestCase):
    def test_supported_query_returns_the_top_clauses(self):
        result = self.call("search_leave_policy", {"query": "How many annual leave days do I get?"})
        expected = RETRIEVER.search("How many annual leave days do I get?").hits[:CONTEXT_SECTIONS]
        self.assertTrue(result.ok)
        self.assertTrue(result.content["found"])
        self.assertEqual([e["ref"] for e in result.content["excerpts"]], [h.section.ref for h in expected])
        self.assertEqual(result.sources, [h.section.as_source() for h in expected])
        for excerpt, source in zip(result.content["excerpts"], result.sources):
            self.assertEqual(set(excerpt), {"ref", "title", "pages", "text"})
            self.assertEqual((excerpt["text"], excerpt["pages"]), (source["text"], source["pages"]))
        refs = ", ".join(h.section.ref for h in expected)
        self.assertEqual(result.summary, f"{len(expected)} clauses: {refs}")
        self.assertIsNone(result.sql)

    def test_it_works_without_a_signed_in_employee(self):
        self.assertTrue(self.call("search_leave_policy", {"query": "carry over"}, self.nobody).content["found"])

    def test_unsupported_query(self):
        for query in ("Does the company offer a paid sabbatical year?", "What is the dental plan?", "leave"):
            with self.subTest(query=query):
                result = self.call("search_leave_policy", {"query": query})
                self.assertTrue(result.ok)
                self.assertEqual(result.content, {"found": False, "message": NOT_FOUND})
                self.assertEqual(result.sources, [])

    def test_empty_query(self):
        for query in ("", "   ", "\n\t"):
            self.assert_failed(self.call("search_leave_policy", {"query": query}))

    def test_query_is_capped(self):
        with mock.patch.object(RETRIEVER, "search", wraps=RETRIEVER.search) as search:
            self.call("search_leave_policy", {"query": "sick " * 1500})
        self.assertLessEqual(len(search.call_args.args[0]), 500)


class LeaveRecordTests(ToolTestCase):
    def query(self, sql, context=None):
        return self.call("query_leave_database", {"sql": sql}, context)

    def test_rows(self):
        result = self.query("SELECT annual_remaining, annual_pending FROM leave_balances;")
        self.assertTrue(result.ok)
        self.assertEqual(
            result.content,
            {"columns": ["annual_remaining", "annual_pending"], "rows": [[17, 3]], "truncated": False},
        )
        self.assertEqual(result.summary, "1 row")
        self.assertEqual(result.sql, "SELECT annual_remaining, annual_pending FROM leave_balances")
        self.assertEqual(result.sources, [])

    def test_summaries(self):
        self.assertEqual(self.query("SELECT * FROM leave_requests").summary, "3 rows")
        self.assertEqual(self.query("SELECT 1 WHERE 0").summary, "0 rows")
        many = self.query("SELECT 1 FROM leave_requests a, leave_requests b, leave_requests c, leave_requests d")
        self.assertEqual(many.summary, "50 rows, shortened")
        self.assertTrue(many.content["truncated"])

    def test_the_context_decides_whose_records_are_read(self):
        sql = "SELECT full_name FROM employees"
        self.assertEqual(self.query(sql).content["rows"], [["Jordan Blake"]])
        sam = ToolContext(self.db.employee(3), TODAY)
        self.assertEqual(self.query(sql, sam).content["rows"], [["Sam Okoro"]])
        other = self.query("SELECT * FROM leave_requests WHERE employee_id = 3")
        self.assertEqual(other.content["rows"], [])

    def test_a_rejected_query_keeps_its_sql(self):
        for sql in ("DELETE FROM leave_requests", "SELECT * FROM sqlite_master", "SELECT 1; SELECT 2",
                    "SELECT nothing FROM employees", "SELECT 'a' || 'b'"):
            with self.subTest(sql=sql):
                result = self.query(sql)
                message = self.assert_failed(result)
                self.assertEqual(result.sql, sql)
                self.assertEqual(result.summary, message)
        self.assertEqual(self.query("SELECT count(*) FROM leave_requests").content["rows"], [[3]])

    def test_sql_shown_for_a_rejection_is_bounded_and_sendable(self):
        self.assertEqual(len(self.query("SELECT " + "1" * 9000).sql), 2000)
        self.assert_failed(self.query("SELECT '\ud800'"))

    def test_no_signed_in_employee(self):
        with mock.patch.object(self.db, "query") as query:
            result = self.query("SELECT * FROM employees", self.nobody)
        self.assertIn("signed in", self.assert_failed(result))
        self.assertEqual(result.sql, "SELECT * FROM employees")
        query.assert_not_called()

    def test_an_unreadable_database_gives_a_safe_message(self):
        path = make_database(Path(self.folder.name) / "gone.db")
        db = LeaveDatabase(path)
        context = ToolContext(db.employee(2), TODAY)
        path.unlink()
        result = build_registry(RETRIEVER, POLICY, db).call(
            "query_leave_database", {"sql": "SELECT 1"}, context
        )
        message = self.assert_failed(result)
        self.assertNotIn(self.folder.name, message)
        self.assertEqual(result.sql, "SELECT 1")

    def test_description_documents_the_scoped_schema(self):
        description = self.registry.get("query_leave_database").description
        for text in ("leave_balances", "leave_requests", "employees(", "manager_name", "approved_by_name",
                     "2026", "SELECT", "||", "PRAGMA", "own", "Only this employee's rows exist"):
            self.assertIn(text, description)
        columns = self.query("SELECT * FROM employees").content["columns"]
        self.assertIn(f"employees({', '.join(columns)})", description)
        columns = self.query("SELECT * FROM leave_requests").content["columns"]
        self.assertIn(f"leave_requests({', '.join(columns)})", description)
        columns = self.query("SELECT * FROM leave_balances").content["columns"]
        self.assertIn(f"leave_balances({', '.join(columns)})", description)


class NoticePlannerTests(ToolTestCase):
    def planner(self, **arguments):
        return self.call("notice_planner", arguments)

    def test_content_is_the_plan(self):
        result = self.planner(working_days=10, start_date="2027-02-01")
        self.assertTrue(result.ok)
        self.assertEqual(result.content, plan(10, "2027-02-01", today=TODAY))
        self.assertEqual(result.summary, "30 calendar days of notice, still in time")
        self.assertEqual([s["ref"] for s in result.sources], ["§3.4", "§3.5"])
        self.assertEqual(result.sources[0], POLICY.get("3.4").as_source())

    def test_it_uses_the_date_in_the_context(self):
        early = ToolContext(None, date(2026, 1, 5))
        arguments = {"working_days": 3, "start_date": "2026-12-01"}
        self.assertEqual(self.call("notice_planner", arguments, early).content["status"], "on_time")
        self.assertEqual(self.call("notice_planner", arguments).content["status"], "late")

    def test_statuses(self):
        cases = {
            None: ("no_date", "no start date given"),
            "": ("no_date", "no start date given"),
            "2026-11-29": ("past_start", "start date is not in the future"),
            "2026-12-02": ("late", "notice window has closed"),
            "2026-12-28": ("on_time", "still in time"),
        }
        for start, (status, words) in cases.items():
            with self.subTest(start=start):
                result = self.planner(working_days=5, start_date=start)
                self.assertEqual(result.content["status"], status)
                self.assertEqual(result.summary, f"14 calendar days of notice, {words}")

    def test_sources_follow_the_checks(self):
        long_block = self.planner(working_days=16, start_date="2027-02-06")  # a Saturday
        self.assertEqual([s["ref"] for s in long_block.sources], ["§3.4", "§3.3", "§3.5", "§2"])
        self.assertEqual(len({s["id"] for s in long_block.sources}), len(long_block.sources))

    def test_half_days(self):
        self.assertTrue(self.planner(working_days=0.5).ok)

    def test_invalid_requests(self):
        cases = (
            {"working_days": 0}, {"working_days": -1}, {"working_days": 61}, {"working_days": 0.3},
            {"working_days": 10**400}, {"working_days": 3, "start_date": "20 December"},
            {"working_days": 3, "start_date": "2026-02-30"}, {"working_days": 3, "start_date": "1999-01-01"},
        )
        for arguments in cases:
            with self.subTest(arguments=str(arguments)[:60]):
                self.assert_failed(self.call("notice_planner", arguments))
        for raw in ('{"working_days": NaN}', '{"working_days": Infinity}', '{"working_days": 1e999}'):
            self.assert_failed(self.call("notice_planner", raw))


if __name__ == "__main__":
    unittest.main()
