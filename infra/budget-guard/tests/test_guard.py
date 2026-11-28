"""Boundary tests for guard.decide: budget alert JSON -> Decision."""

import json
import unittest

from guard import Action, GuardConfig, decide

CONFIG = GuardConfig(budget_name="agents-monthly")


def alert(cost, budget=40.0, name="agents-monthly", **extra):
    return json.dumps({"budgetDisplayName": name, "costAmount": cost,
                       "budgetAmount": budget, "currencyCode": "USD", **extra})


class DecideTest(unittest.TestCase):
    def test_below_budget_does_nothing(self):
        self.assertEqual(decide(alert(39.99), CONFIG).action, Action.NONE)

    def test_exactly_budget_stops_vm(self):
        self.assertEqual(decide(alert(40.0), CONFIG).action, Action.STOP_VM)

    def test_between_stop_and_unlink_stops_vm(self):
        self.assertEqual(decide(alert(59.99), CONFIG).action, Action.STOP_VM)

    def test_at_150_percent_unlinks_billing(self):
        self.assertEqual(decide(alert(60.0), CONFIG).action, Action.UNLINK_BILLING)

    def test_above_150_percent_unlinks_billing(self):
        self.assertEqual(decide(alert(500.0), CONFIG).action, Action.UNLINK_BILLING)

    def test_forecast_only_alert_does_nothing(self):
        message = alert(10.0, forecastThresholdExceeded=1.0)
        self.assertEqual(decide(message, CONFIG).action, Action.NONE)

    def test_other_budget_does_nothing(self):
        decision = decide(alert(500.0, name="budget-guard-selftest"), CONFIG)
        self.assertEqual(decision.action, Action.NONE)
        self.assertIn("budget-guard-selftest", decision.reason)

    def test_reason_reports_spend_ratio(self):
        self.assertIn("100%", decide(alert(40.0), CONFIG).reason)

    def test_accepts_bytes(self):
        self.assertEqual(decide(alert(40.0).encode(), CONFIG).action, Action.STOP_VM)


class MalformedTest(unittest.TestCase):
    def assert_malformed(self, message):
        decision = decide(message, CONFIG)
        self.assertEqual(decision.action, Action.NONE)
        self.assertIn("malformed", decision.reason)

    def test_not_json(self):
        self.assert_malformed("not json")

    def test_not_an_object(self):
        self.assert_malformed("[1, 2]")

    def test_missing_cost(self):
        self.assert_malformed(json.dumps({"budgetDisplayName": "agents-monthly", "budgetAmount": 40}))

    def test_non_numeric_cost(self):
        self.assert_malformed(alert("lots"))

    def test_boolean_cost(self):
        self.assert_malformed(alert(True))

    def test_zero_budget(self):
        self.assert_malformed(alert(10.0, budget=0))

    def test_missing_name(self):
        self.assert_malformed(json.dumps({"costAmount": 50, "budgetAmount": 40}))

    def test_invalid_utf8(self):
        self.assert_malformed(b"\xff\xfe")


class GuardConfigTest(unittest.TestCase):
    def test_rejects_unlink_below_stop(self):
        with self.assertRaises(ValueError):
            GuardConfig(budget_name="b", stop_at=1.5, unlink_at=1.0)

    def test_rejects_non_positive_stop(self):
        with self.assertRaises(ValueError):
            GuardConfig(budget_name="b", stop_at=0)

    def test_rejects_empty_budget_name(self):
        with self.assertRaises(ValueError):
            GuardConfig(budget_name="")


if __name__ == "__main__":
    unittest.main()
