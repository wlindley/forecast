"""Cloud Functions (gen2) entry point for budget-guard, triggered by Pub/Sub.

User docs:
    Deployed with --entry-point=budget_guard (see README.md). Configured by
    the env vars PROJECT, ZONE, INSTANCE, BUDGET_NAME.

Maintainer docs:
    Deliberately thin: decode the Pub/Sub envelope and delegate to
    handler.handle. A message without data decodes to b"", which `decide`
    reports as malformed instead of raising.
"""
import base64
import logging
import os

import functions_framework

from gcp_actions import GcpActions
from handler import Settings, handle

logging.basicConfig(level=logging.INFO)


@functions_framework.cloud_event
def budget_guard(cloud_event):
    settings = Settings.from_env(os.environ)
    data = base64.b64decode(cloud_event.data.get("message", {}).get("data", ""))
    actions = GcpActions(settings.project, settings.zone, settings.instance)
    handle(data, settings.guard, actions)
