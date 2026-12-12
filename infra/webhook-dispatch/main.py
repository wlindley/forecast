"""Cloud Functions (gen2) HTTP entry point for GitHub App PR/shepherd webhooks.

User docs:
    Deployed with --entry-point=webhook_dispatch (see README.md). Configured via
    env vars REPO, OWNER, WORKFLOW, REF, APP_ID, INSTALLATION_ID, optional
    AGENT_LOGINS, and Secret Manager env vars WEBHOOK_SECRET, APP_PRIVATE_KEY.

Maintainer docs:
    Deliberately thin: checks declared Content-Length before buffering the body,
    wires GitHubDispatcher, and delegates to handler.handle. Returns Flask's
    (body, status, headers) tuple order.
"""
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
