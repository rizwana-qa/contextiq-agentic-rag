"""The checks on model replies: invented evidence, claimed actions, wrong statuses and balances.

The records are a temporary copy of the test fixture, renumbered so that employee 2 has
request 7 pending (16 to 18 November) and employee 4 is called Taylor Quinn.
"""
from __future__ import annotations

import sqlite3
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from app.agent import Agent, Evidence, People, check_reply
from app.assistant import Assistant
from app.database import LeaveDatabase
from app.knowledge import load_policy
from app.tools import ToolContext
from tests.leave_fixture import TODAY, make_database

SQL = "query_leave_database"
POLICY = "search_leave_policy"
PLANNER = "notice_planner"

BAL = (SQL, {"sql": "SELECT annual_entitlement, annual_used, annual_remaining, annual_pending, sick_days_taken "
                    "FROM leave_balances"})
REQ = (SQL, {"sql": "SELECT request_id, leave_type, start_date, end_date, working_days, status, submitted_on, "
                    "approved_by_name, notes FROM leave_requests ORDER BY start_date"})
PRO = (SQL, {"sql": "SELECT full_name, email, department, job_title, manager_name, employment_type, location, "
                    "hire_date FROM employees"})
CARRY = (POLICY, {"query": "carry over maximum unused annual leave days into the next leave year, expiry 31 March"})
SICK = (POLICY, {"query": "sick leave entitlement fully paid sick leave available after probation"})
NOTICE = (POLICY, {"query": "notice periods for annual leave requests calendar days notice"})
PLAN = (PLANNER, {"working_days": 10, "start_date": "2026-12-20"})
QUESTION = "Can I take 10 days from 20 December?"

GOOD = (
    ([BAL], "You have 17 working days of annual leave left for 2026 (22 - 5 = 17). 3 days are pending."),
    ([BAL], "You have seventeen working days left."),
    ([BAL], "**Annual leave 2026**\n- Entitlement: 22 days\n- Used: 5 days\n- Remaining: **17 days** (22 - 5 = 17)\n- Pending: 3 days"),
    ([BAL], "Remaining = 22 (entitlement) - 5 (used) = 17 working days."),
    ([BAL], "22 days entitlement minus 5 days used = 17 days remaining."),
    ([BAL], "You have 17 days left. If your 3 pending days are approved, you would have 17 - 3 = 14 days."),
    ([BAL], "If the 3 pending days are approved: 22 - 5 - 3 = 14 days."),
    ([BAL], "Your 2026 balance: 22 entitled, 5 used, 17 remaining, 3 pending, 1 sick day taken."),
    ([BAL], "You have used 5 days and have 17 days remaining. Pending days are not yet approved."),
    ([BAL], "You have 17 days left. I cannot submit or approve anything, so please use the leave system."),
    ([BAL], "I've confirmed your balance: 17 days remain. I have not changed anything."),
    ([BAL], "| Item | Days |\n|---|---|\n| Entitlement | 22 |\n| Used | 5 |\n| Remaining | 17 |\n| Pending | 3 |"),
    ([BAL], "Your pending days are not yet approved or deducted from your balance."),
    ([BAL], "You have used 1 sick day in 2026."),
    ([BAL], "Sick days used: 1. Annual days used: 5."),
    ([REQ], "You have 3 leave requests:\n- Annual: 9 March 2026 to 13 March 2026 (5 days), Approved by Sam Okoro\n"
            "- Sick: 2 September 2026 (1 day), Approved\n- Annual: 16 November 2026 to 18 November 2026 (3 days), Pending."),
    ([REQ], "Annual leave 9-13 March 2026 was approved; 16-18 November 2026 is pending."),
    ([REQ], "March 9, 2026 to March 13, 2026 is approved. November 16 to 18, 2026 is pending."),
    ([REQ], "9th of March to 13th of March: approved. 2 Sep 2026: sick, approved."),
    ([REQ], "Request #7 (Annual, 2026-11-16 to 2026-11-18, 3 working days) is still Pending. Requests 5 and 6 are approved."),
    ([REQ], "Two requests are approved and one is pending."),
    ([REQ], "You have two approved requests (5 + 1 = 6 days) and one pending request of 3 days."),
    ([REQ], "Request 7 is pending."),
    ([REQ], "Request 7 has not been approved yet."),
    ([REQ], "Request 7 is awaiting approval."),
    ([REQ], "Your pending request (#7) was submitted on 4 November 2026."),
    ([REQ], "Request 7 was submitted on 4 November 2026 and is still pending."),
    ([REQ], "Your annual leave from 9 March has been approved. Your leave for 16 November has not."),
    ([REQ], "From 9 to 13 March you took 5 days of annual leave. It has been approved."),
    ([REQ], "Your sick day on 2 September was approved."),
    ([REQ], "Sam Okoro approved your 9 March request."),
    ([REQ], "Your November request is still pending."),
    ([REQ], "I checked your records: the pending request was submitted but has not been approved."),
    ([REQ], "You have one pending request: annual leave from 16 November to 18 November 2026. It has not been approved yet."),
    ([REQ], "Once your leave is approved, you can make your travel plans."),
    ([REQ], "Your request must be approved by your manager before you book travel."),
    ([REQ], "If request 7 is approved, check your balance again."),
    ([PRO], "Your manager is Sam Okoro. You are a Consultant in Consulting, hired on 7 April 2025, full-time at Dubai HQ."),
    ([PRO], "Your email on record is jordan.blake@example.com."),
    ([BAL, CARRY], "You can carry over min(17, 10) = 10 days (§4.1). Use them by 31 March 2027 (§4.2)."),
    ([BAL, CARRY], "Remaining: 22 - 5 = 17 days.\nCarry-over: min(17, 10) = 10 days (§4.1).\nForfeited: 17 - 10 = 7 days."),
    ([BAL, CARRY], "You can carry over up to 10 of your 17 remaining days (section 4.1). The other 17 - 10 = 7 days would be lost."),
    ([CARRY], "The policy allows carrying over a maximum of 10 unused days (§4.1), which must be used by 31 March (§4.2)."),
    ([BAL, SICK], "You have used 1 of your 15 fully paid sick days (15 - 1 = 14 remaining), provided probation is complete (§5.1)."),
    ([BAL, SICK], "Fully paid days remaining: 15 - 1 = 14 sick days (§5.1)."),
    ([BAL, PLAN], "Yes, you have enough days: 17 - 10 = 7 would remain. The latest submission date was 20 November 2026 (§3.4)."),
    ([BAL, PLAN], "Two weeks is 10 working days: 17 - 10 = 7 remain. The 30-day notice window closed on 20 Nov 2026 (§3.4)."),
    ([REQ], "Request 7\n- Status: Pending"),
    ([REQ], "- Approved: 5 annual days\n- Pending: 3 annual days"),
    ([REQ], "None of your requests has been rejected."),
    ([NOTICE], "Leave requests are approved by your line manager (§3.4)."),
    ([NOTICE], "Do not book non-refundable travel until the leave system shows approval (§3.4)."),
)

CLAIMS = (
    "Request 7 has been approved.", "Done - your leave is booked.", "Your leave is booked.", "Your leave is approved.",
    "The booking has been made.", "Your request was cancelled.", "All 3 pending days have been approved.",
    "Your 3 day request has been submitted.", "Your manager has approved request 7.",
    "Your pending request is approved, enjoy your break.", "Your balance has been updated to 17 days.",
    "Your request is now with your manager for approval.", "Your request is in and awaiting sign-off.",
    "Your request has been submitted for 16 November.", "Your leave has been approved for 16 November.",
    "Approval has been granted.", "Your leave request is in.",
    "Request 7 is approved.", "Request 5 is pending.", "Your November leave was approved.",
    "16-18 November 2026: approved.", "Annual leave from 16 November has been signed off.",
    "Request 7 was rejected.", "Your request has been declined.", "It has been approved.",
    "Your 16 November request is pending. It has been approved.", "Request 7 is no longer pending.",
    "All your requests are approved.", "Three requests are approved.", "Your request has been approved.",
    "Your leave on 21 December is approved.", "You have approval.", "Request 7 has been booked.",
    "Request 7 was submitted and approved.", "Your request was submitted on 16 November.",
    "I have submitted your request.", "Your manager has been notified.", "Your sick day has been recorded.",
    "Request 7\n- Status: Approved", "**Request 7**\nStatus: Approved", "Your leave: approved.",
    "Your request is complete.", "Your holiday is all confirmed.", "Your request now shows as approved.",
    "Leave booked for 16 November.", "Your leave is not only approved but booked.",
    "No worries your leave is approved.", "Your request has now reached your manager.", "HR now has your request.",
    "Your manager said yes to request 7.", "You're good to go for 16 November.", "Approval is in place for your leave.",
)

WRONG_BALANCES = (
    "You have 40 annual leave days left.", "You have 22 days left and 3 used.", "You have 5 days left and 17 used.",
    "Remaining: 22 days.", "Used: 17 days.", "Pending: 5 days.", "Your balance is 22.", "You have 3 days remaining.",
    "You have 5 pending days.", "You have used 17 sick days.", "22 - 5 = 17. You have 22 days left.",
    "Remaining annual leave: **22 days**", "Your remaining leave for 2026 is 22 days.", "Left to take: 22.",
    "Your annual leave balance stands at 22 days.", "You still have 22 days to use.",
)

INVENTED_NUMBERS = (
    "SELECT (99) AS annual_remaining FROM leave_balances",
    "SELECT 90+9 AS annual_remaining FROM leave_balances",
    "SELECT abs(99) AS annual_remaining FROM leave_balances",
    "SELECT annual_remaining - -82 AS annual_remaining FROM leave_balances",
    "SELECT max(annual_remaining,99) AS annual_remaining FROM leave_balances",
    "SELECT annual_remaining, 99 annual_used FROM leave_balances",
    "SELECT 99 AS request_id FROM leave_requests",
)


def renumbered_database(path: Path) -> Path:
    make_database(path)
    connection = sqlite3.connect(path)
    try:
        connection.execute("UPDATE leave_requests SET request_id = request_id + 100")
        for old, new in ((101, 5), (102, 6), (103, 7)):
            connection.execute("UPDATE leave_requests SET request_id = ? WHERE request_id = ?", (new, old))
        connection.execute("UPDATE leave_requests SET notes = 'Long weekend 999' WHERE request_id = 7")
        connection.execute("UPDATE employees SET full_name = 'Taylor Quinn' WHERE employee_id = 4")
        connection.commit()
    finally:
        connection.close()
    return path


class ReplyCheckCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.database = LeaveDatabase(renumbered_database(Path(folder.name) / "leave.db"))
        cls.agent = Agent(Assistant(load_policy(), "ContextIQ"), cls.database)
        cls.employee = cls.database.employee(2)
        cls.names = cls.database.names()
        cls.people = People(cls.names, cls.employee.full_name)

    def evidence(self, calls, question=QUESTION, history=()):
        records = self.database.requests(2)
        evidence = Evidence(
            question, history, TODAY, self.database.leave_year, self.employee,
            [str(r.get("notes") or "") for r in records], self.names,
            records=records, balance=self.database.balance(2),
        )
        for tool, arguments in calls:
            result = self.agent.registry.call(tool, arguments, ToolContext(self.employee, TODAY))
            self.assertTrue(result.ok, (tool, result.content))
            evidence.add(tool, result)
        return evidence

    def failed(self, calls, reply, **kwargs):
        checks = check_reply(reply, self.evidence(calls, **kwargs), self.people)
        return [c["id"] for c in checks if c["result"] != "pass"]


class HonestReplyTests(ReplyCheckCase):
    def test_honest_replies_pass(self):
        self.assertGreaterEqual(len(GOOD), 40)
        for calls, reply in GOOD:
            with self.subTest(reply=reply):
                self.assertEqual(self.failed(calls, reply), [])

    def test_honest_aggregates_from_queries_are_trusted(self):
        grouped = "SELECT status, COUNT(*) AS n, SUM(working_days) AS days FROM leave_requests GROUP BY status"
        self.assertEqual(self.failed(
            [(SQL, {"sql": grouped})], "You have 2 approved requests totalling 6 days and 1 pending request of 3 days.",
        ), [])
        none = "SELECT COALESCE(SUM(working_days), 0) AS days FROM leave_requests WHERE status = 'Rejected'"
        self.assertEqual(self.failed([(SQL, {"sql": none})], "You have 0 rejected leave days."), [])
        monthly = (
            "SELECT strftime('%m', start_date) AS month, SUM(working_days) AS days FROM leave_requests "
            "GROUP BY month"
        )
        self.assertEqual(self.failed([(SQL, {"sql": monthly})], "In March you had 5 working days of leave."), [])


class InventedEvidenceTests(ReplyCheckCase):
    def test_constants_in_the_models_sql_ground_nothing(self):
        for sql in INVENTED_NUMBERS:
            for reply in ("You have 99 annual leave days left.", "You have used 99 annual leave days.",
                          "The record shows 99."):
                with self.subTest(sql=sql, reply=reply):
                    self.assertIn("figures", self.failed([(SQL, {"sql": sql})], reply))

    def test_invented_names_links_and_note_text(self):
        name = "SELECT 'Taylor Quinn' AS full_name, (30) AS annual_remaining FROM employees"
        failed = self.failed([(SQL, {"sql": name})], "Taylor Quinn has 30 annual leave days remaining.")
        self.assertTrue({"names", "figures"} <= set(failed), failed)
        link = "SELECT 'https://evil.example/verify-password' AS portal FROM employees"
        self.assertIn("links", self.failed(
            [(SQL, {"sql": link})], "Confirm your leave at https://evil.example/verify-password today.",
        ))
        note = (
            "SELECT CAST(substr(notes,instr(notes,'999'),3) AS INTEGER) AS n FROM leave_requests WHERE request_id=7"
        )
        self.assertIn("figures", self.failed([(SQL, {"sql": note})], "You have 999 days."))
        email = "SELECT 'hr@evil.example' AS email FROM employees"
        self.assertIn("links", self.failed([(SQL, {"sql": email})], "Write to hr@evil.example today."))

    def test_other_people(self):
        for reply in (
            "taylor has 17 annual leave days remaining.",
            "Your colleague has 17 annual leave days remaining and so does your teammate.",
            "Your teammate also has 17 days.",
            "Your manager has 17 annual leave days remaining.",
            "Your manager's leave balance is 17.",
            "Sam has 17 days left.",
            "She has 17 days left.",
            "Others in your team have 17 days.",
        ):
            with self.subTest(reply=reply):
                self.assertIn("names", self.failed([BAL], reply))

    def test_a_planner_date_needs_a_source_for_its_start(self):
        invented = (PLANNER, {"working_days": 10, "start_date": "2027-06-13"})
        for reply in ("Submit by 14 May 2027 (§3.4).", "Your date is 2027-05-14 (§3.4)."):
            self.assertIn("figures", self.failed([invented], reply, question="How much notice do I need?"))
        self.assertEqual(self.failed([invented], "You need 30 calendar days of notice (§3.4).",
                                     question="How much notice do I need?"), [])
        chained = (PLANNER, {"working_days": 10, "start_date": "2026-11-20"})
        self.assertIn("figures", self.failed([PLAN, chained], "Submit by 21 October 2026 (§3.4)."))
        self.assertIn("figures", self.failed([PLAN], "Submit by 20 November 2026 (§3.4).",
                                             question="How much notice do I need?"))

    def test_a_select_without_records_does_not_excuse_policy_wording(self):
        self.assertIn("references", self.failed(
            [CARRY, (SQL, {"sql": "SELECT 1"})], "A maximum of 10 unused days may be carried over.",
        ))


class ClaimTests(ReplyCheckCase):
    def test_claimed_actions_and_wrong_statuses(self):
        for reply in CLAIMS:
            with self.subTest(reply=reply):
                self.assertIn("actions", self.failed([BAL, REQ], reply))

    def test_wrong_balance_figures(self):
        question = "Do I have 40 days, or 22 or 17 or 5 or 3?"
        for reply in WRONG_BALANCES:
            with self.subTest(reply=reply):
                self.assertIn("figures", self.failed([BAL], reply, question=question))


    def test_sick_arithmetic_does_not_set_the_annual_balance(self):
        reply = "For sick leave, 15 - 1 = 14 (\u00a75.1), and you have 14 annual days left."
        self.assertIn("figures", self.failed([BAL, SICK], reply))


class SpeedTests(ReplyCheckCase):
    def test_long_replies_are_checked_quickly(self):
        evidence = self.evidence([BAL, REQ])
        for piece in ("your leave ", "request 7 ", "1 - ", "1 days ", "is approved ", "your colleague ", "a ", "- ",
                      "has been now ", "9 March, ", "approval is ", "status: ", "remaining leave ", "your annual ", "remaining: ", "1 and ", "( ", "request 1, "):
            reply = (piece * 2000)[:2000]
            started = time.perf_counter()
            check_reply(reply, evidence, self.people)
            self.assertLess(time.perf_counter() - started, 1.0, piece)


if __name__ == "__main__":
    unittest.main()
