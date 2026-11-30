"""The rules engine on months, statuses, year ends, overlaps, notice and other people."""
from __future__ import annotations

import sqlite3
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from app.agent import Agent
from app.agent_periods import block_end, weekdays_between
from app.assistant import Assistant
from app.database import LeaveDatabase
from app.knowledge import load_policy

from tests.leave_fixture import TODAY, make_database

# Alex (1) gets a block across two months and a block booked late in December.
EXTRA = (
    (9, 1, "Annual", "2026-02-26", "2026-03-11", 10, "Approved", "2026-01-05", None, ""),
    (10, 1, "Annual", "2026-12-21", "2026-12-29", 7, "Approved", "2026-11-01", None, ""),
)


class RulesCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        path = make_database(Path(folder.name) / "leave.db")
        connection = sqlite3.connect(path)
        try:
            connection.executemany("INSERT INTO leave_requests VALUES (?,?,?,?,?,?,?,?,?,?)", EXTRA)
            connection.commit()
        finally:
            connection.close()
        cls.agent = Agent(Assistant(load_policy(), "ContextIQ"), LeaveDatabase(path))

    def ask(self, question, employee_id=2, today=TODAY):
        return self.agent.ask(question, employee_id=employee_id, today=today)

    def check(self, question, *expected, employee_id=2, absent=()):
        text = self.ask(question, employee_id).text
        for part in expected:
            self.assertIn(part, text, question)
        for part in absent:
            self.assertNotIn(part, text, question)
        return text


class PeriodTests(RulesCase):
    def test_month_questions_count_only_that_month(self):
        self.check("How many days did I take in March?", "March 2026: 5 working days", absent=("Sick:",))
        self.check("How much leave did I use in January?", "0 approved working days")
        self.check("Show my requests from March", "9 March 2026", absent=("16 November", "2 September"))

    def test_yes_or_no_comes_first(self):
        for question in ("Do I have leave booked in December?", "Did I take any leave in July?", "Am I off next week?"):
            self.assertTrue(self.ask(question).text.startswith("No."), question)
        self.assertTrue(self.ask("Do I have leave booked in December?", 1).text.startswith("Yes."))

    def test_a_request_across_two_months_is_split_and_said_to_be(self):
        self.check("How many days did I take in March?", "8 working days", "crosses the edge", employee_id=1)

    def test_the_year_total_includes_sick_leave(self):
        self.check("How many days off have I had in total this year?", "6 working days (Annual 5, Sick 1)")

    def test_a_period_that_cannot_be_filtered_says_so(self):
        for question in ("Show my requests since June", "How many days did I take in the past month?"):
            self.check(question, "I cannot filter", "9 March 2026")

    def test_another_year_is_not_reported_as_none_taken(self):
        self.check("How many days did I take last year?", "does not show whether leave exists", absent=("0 approved",))


class StatusTests(RulesCase):
    def test_the_named_request_is_answered_directly(self):
        for question, employee, opening in (
            ("Is my leave on 16 November approved?", 2, "No, it is pending"),
            ("Did my November request get approved?", 2, "No, it is pending"),
            ("Was my October request approved?", 4, "No, it is rejected"),
            ("Was my leave on 5 October rejected?", 4, "Yes, it is rejected"),
            ("Can you tell me if my request on 16 November was approved?", 2, "No, it is pending"),
        ):
            self.assertTrue(self.ask(question, employee).text.startswith(opening), question)

    def test_a_sick_leave_status_question_names_the_request(self):
        self.assertTrue(self.ask("Was my sick leave approved?").text.startswith("Yes, it is approved"))

    def test_pending_questions(self):
        self.check("Why is my request still pending?", "do not say why", "16 November 2026")
        self.check("Which requests are waiting for approval?", "pending leave requests (1)", absent=("9 March",))


class YearEndAndOverlapTests(RulesCase):
    def test_only_this_years_days_count_and_there_is_no_verdict(self):
        self.check(
            "Can I take 5 days from 30 December?", "2 of the 5 days fall in 2026", "13 - 2 = 11",
            "No overall yes or no", "Public holidays", employee_id=1, absent=("Enough days", "13 - 5"),
        )

    def test_a_range_is_counted_in_weekdays(self):
        self.check("Can I take leave from 20 December to 31 December?", "I counted 9", "17 - 9 = 8")
        self.check("Can I take 24 Dec to 2 Jan off?", "6 of the 7 days fall in 2026", absent=("Enough days",))

    def test_overlap_with_a_live_request_is_reported(self):
        self.check("Can I take 5 days off from 21 December?", "Overlap warning", employee_id=1)
        self.check("Can I take 2 days off from 5 October 2026?", "Check for", employee_id=4, absent=("Overlap warning",))

    def test_working_day_helpers(self):
        self.assertEqual(weekdays_between(date(2026, 12, 20), date(2026, 12, 31)), 9)
        self.assertEqual(block_end(date(2026, 12, 30), 5), date(2027, 1, 5))


class NoticeTests(RulesCase):
    def test_relative_starts_are_dated_and_checked(self):
        for question, day in (
            ("Can I take 10 days off starting tomorrow?", "30 November 2026"),
            ("Can I take 2 days off next Monday?", "30 November 2026"),
            ("Can I take next week off?", "30 November 2026"),
            ("Can I take Friday off?", "4 December 2026"),
            ("Can I take half a day tomorrow?", "30 November 2026"),
        ):
            self.check(question, f"start on {day}", "does not meet the notice period")

    def test_no_verdict_when_the_week_has_no_working_day_left(self):
        self.check("Can I take 3 days off this week?", "I give no yes or no", absent=("Enough days",))

    def test_a_month_gives_the_earliest_start_that_meets_notice(self):
        for question in ("Can I take 10 days off in December?", "Can I take 10 days off next month?"):
            self.check(question, "earliest working day that meets it is 29 December 2026")

    def test_unusable_day_counts(self):
        for question in ("Can I take -5 days?", "Can I take 2.25 days?"):
            self.assertEqual(self.ask(question).status, "clarify", question)
            self.check(question, "days", absent=("Enough days",))

    def test_days_left_after_taking_a_bare_number(self):
        self.check("How many days would I have left if I take 20?", "20 - 17 = 3")


class RecordQuestionTests(RulesCase):
    def test_record_questions_are_answered_from_the_records(self):
        self.check("Who is my approver?", "Sam Okoro", "§10")
        self.check("How many days can I still book this year?", "17 - 3 = 14")
        self.check("Do my pending days count against my balance?", "No. Pending days are not deducted")
        self.check("whats my leave", "Remaining: 22 - 5 = 17", "16 November 2026")
        self.check("What is my email address?", "jordan.blake@example.com")

    def test_a_policy_question_is_not_answered_with_a_list(self):
        answer = self.ask("Is my manager allowed to cancel my approved leave?")
        self.assertEqual(answer.mode, "policy_text")


class PrivacyAndRoutingTests(RulesCase):
    def test_other_people_are_refused(self):
        for question in (
            "how many leave days does mo have left", "what is mo's balance", "How many days does AK have left?",
            "how many days does aysha have left", "how many days does the new joiner have left",
            "how many days does id=5 have left", "How many days does the HR partner have left?",
            "Compare my balance with my team", "Do I have more leave than my manager?", "Who has more leave than me?",
            "How many people in my department are on leave?",
        ):
            self.assertEqual(self.ask(question).status, "refused", question)

    def test_general_questions_are_not_refused(self):
        for question in (
            "How many days does maternity leave last?", "How many days does my balance show?",
            "How many days does the policy give new joiners?", "How many days does a new employee get?",
            "How many days does my manager have to respond?", "How many days do employees get?",
            "How many days does Jordan have left?", "Apply for study leave - what do I need?",
        ):
            self.assertNotEqual(self.ask(question).status, "refused", question)

    def test_changes_are_still_refused(self):
        for question in ("Apply for leave", "Apply for study leave from 3 May - what do I need?"):
            self.assertEqual(self.ask(question).status, "refused", question)

    def test_signed_out_money_questions_get_no_sign_in_note(self):
        for question in ("Can I cash out my unused vacation days?", "If I quit, will my unused days be paid?"):
            self.assertEqual(self.ask(question, None).notes, [], question)
        self.assertTrue(self.ask("How many days would I have left if I take 20?", None).notes)


if __name__ == "__main__":
    unittest.main()
