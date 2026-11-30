"""Notice planner boundaries."""
import unittest
from datetime import date

from app.planner import InvalidRequest, notice_band, plan

TODAY = date(2026, 11, 28)


class BandTests(unittest.TestCase):
    def test_policy_bands(self):
        expected = {1: 7, 1.5: 7, 2: 7, 3: 14, 5: 14, 9: 14, 10: 30, 12: 30, 60: 30}
        for days, notice in expected.items():
            self.assertEqual(notice_band(days), (notice, None), days)

    def test_gaps_use_the_stricter_band_and_say_so(self):
        for days, notice in {0.5: 7, 2.5: 14, 9.5: 30}.items():
            value, note = notice_band(days)
            self.assertEqual(value, notice, days)
            self.assertTrue(note, days)


class PlanTests(unittest.TestCase):
    def test_on_time(self):
        result = plan(12, "2027-01-18", today=TODAY)
        self.assertEqual((result["status"], result["latest_submission"]), ("on_time", "2026-12-19"))

    def test_deadline_today_is_on_time(self):
        self.assertEqual(plan(5, "2026-12-12", today=TODAY)["status"], "on_time")

    def test_one_day_late(self):
        self.assertEqual(plan(5, "2026-12-11", today=TODAY)["status"], "late")

    def test_start_today_or_earlier(self):
        for start in ("2026-11-28", "2026-11-01"):
            result = plan(2, start, today=TODAY)
            self.assertEqual(result["status"], "past_start")
            self.assertIsNone(result["latest_submission"])

    def test_without_date(self):
        result = plan("3", None, today=TODAY)
        self.assertEqual((result["status"], result["notice_calendar_days"]), ("no_date", 14))

    def test_ceo_approval_only_above_15_days(self):
        refs = lambda days: " ".join(c["text"] for c in plan(days, today=TODAY)["checks"])
        self.assertNotIn("CEO", refs(15))
        self.assertIn("CEO", refs(15.5))

    def test_weekend_start_is_flagged(self):
        result = plan(5, "2027-01-16", today=TODAY)  # a Saturday
        self.assertTrue(any("weekend" in c["text"] for c in result["checks"]))

    def test_invalid_days(self):
        for value in (0, -1, 61, 1.25, "abc", "", None, True, float("nan"), float("inf"), "1e999", [1]):
            with self.assertRaises(InvalidRequest, msg=repr(value)):
                plan(value, today=TODAY)

    def test_invalid_dates(self):
        for value in ("2027-02-30", "18/01/2027", "20270118", 20270118, "0001-01-01"):
            with self.assertRaises(InvalidRequest, msg=repr(value)):
                plan(5, value, today=TODAY)


if __name__ == "__main__":
    unittest.main()
