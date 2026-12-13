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
