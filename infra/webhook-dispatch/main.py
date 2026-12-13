import os

import functions_framework

from github_dispatch import DispatchConfig, GitHubDispatcher
from handler import MAX_BODY_BYTES, Settings, handle


@functions_framework.http
def webhook_dispatch(request):
    if (request.content_length or 0) > MAX_BODY_BYTES:
        return "payload too large", 413, {"Content-Type": "text/plain; charset=utf-8"}
    settings = Settings.from_env(os.environ)
    dispatcher = GitHubDispatcher(DispatchConfig(
        settings.app_id, settings.installation_id, settings.webhook.repo,
        settings.workflow, settings.ref, settings.private_key_pem,
    ))
    status, text = handle(
        request.method,
        request.headers.get("X-GitHub-Event", ""),
        request.headers.get("X-Hub-Signature-256", ""),
        request.get_data(cache=False),
        settings.webhook,
        dispatcher,
    )
    return text, status, {"Content-Type": "text/plain; charset=utf-8"}
