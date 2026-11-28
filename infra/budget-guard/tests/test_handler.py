"""Boundary tests for handler: settings from env, and acting on a decision."""

import json
import unittest

from guard import Action, GuardConfig
from handler import Settings, handle

ENV = {"PROJECT": "agents-wlindley", "ZONE": "us-west1-c",
       "INSTANCE": "agents-vm", "BUDGET_NAME": "agents-monthly"}
CONFIG = GuardConfig(budget_name="agents-monthly")


class FakeActions:
    """Hand-written fake of the GCP boundary: records calls, touches nothing."""

    def __init__(self):
        self.calls = []

    def stop_vm(self):
        self.calls.append("stop_vm")

    def unlink_billing(self):
        self.calls.append("unlink_billing")


def alert(cost, name="agents-monthly"):
    return json.dumps({"budgetDisplayName": name, "costAmount": cost, "budgetAmount": 40.0})


class HandleTest(unittest.TestCase):
    def run_handle(self, message):
        actions = FakeActions()
        with self.assertLogs("budget_guard", level="INFO") as logs:
            decision = handle(message, CONFIG, actions)
        return decision, actions.calls, "\n".join(logs.output)

    def test_below_budget_calls_nothing(self):
        decision, calls, _ = self.run_handle(alert(10.0))
        self.assertEqual((decision.action, calls), (Action.NONE, []))

    def test_at_budget_stops_vm(self):
        _, calls, _ = self.run_handle(alert(40.0))
        self.assertEqual(calls, ["stop_vm"])

    def test_hard_cap_unlinks_billing(self):
        _, calls, _ = self.run_handle(alert(60.0))
        self.assertEqual(calls, ["unlink_billing"])

    def test_other_budget_calls_nothing(self):
        _, calls, _ = self.run_handle(alert(500.0, name="budget-guard-selftest"))
        self.assertEqual(calls, [])

    def test_logs_action_and_reason(self):
        _, _, log = self.run_handle(alert(40.0))
        self.assertIn("stop_vm", log)
        self.assertIn("100%", log)

    def test_malformed_is_logged_as_warning(self):
        _, calls, log = self.run_handle("not json")
        self.assertEqual(calls, [])
        self.assertIn("WARNING", log)


class SettingsTest(unittest.TestCase):
    def test_reads_env(self):
        settings = Settings.from_env(ENV)
        self.assertEqual((settings.project, settings.zone, settings.instance),
                         ("agents-wlindley", "us-west1-c", "agents-vm"))
        self.assertEqual(settings.guard, CONFIG)

    def test_missing_variable_names_it(self):
        env = {k: v for k, v in ENV.items() if k != "ZONE"}
        with self.assertRaisesRegex(ValueError, "ZONE"):
            Settings.from_env(env)

    def test_empty_variable_names_it(self):
        with self.assertRaisesRegex(ValueError, "INSTANCE"):
            Settings.from_env({**ENV, "INSTANCE": ""})


if __name__ == "__main__":
    unittest.main()
