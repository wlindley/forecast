from __future__ import annotations

from dataclasses import dataclass

_SYNC_VM_SNIPPET = (
    "REPO_DIR=/tmp/forecast\n"
    'if [ -d "$REPO_DIR/.git" ]; then\n'
    '  git -C "$REPO_DIR" pull --ff-only origin main\n'
    "else\n"
    '  git clone https://github.com/wlindley/forecast.git "$REPO_DIR"\n'
    "fi\n"
)


def _vm_ssh_block(remote_cmd: str, *, need_bucket: bool = False) -> str:
    bucket_line = (
        'BUCKET=$(sudo awk -F= \'$1=="FORECAST_BACKUP_BUCKET"{print $2; exit}\' /etc/forecast-data/config.env)\n'
        if need_bucket
        else ""
    )
    return (
        "```bash\n"
        "gcloud compute ssh agents-vm --zone=us-west1-c --tunnel-through-iap -- 'bash -seuo pipefail' <<'REMOTE'\n"
        f"{_SYNC_VM_SNIPPET}{bucket_line}{remote_cmd}\n"
        "REMOTE\n"
        "```"
    )


@dataclass(frozen=True)
class ManualStepAction:
    key: str
    summary: str
    steps_md: str
    verification_md: str


SETUP_VM_SUBSUMED = frozenset({"deploy-setup", "backtest-setup", "forecast-data-setup"})

_SETUP_VM_ACTION = ManualStepAction(
    key="setup-vm",
    summary="apply `infra/setup-vm.sh` on `agents-vm`",
    steps_md=f"**Apply host VM setup (`infra/setup-vm.sh`) on `agents-vm`:**\n{_vm_ssh_block('sudo bash \"$REPO_DIR/infra/setup-vm.sh\" \"$BUCKET\"', need_bucket=True)}",
    verification_md="`infra/setup-vm.sh` exits `0` on `agents-vm` (host-level state is outside `forecast-agent` least-privilege visibility).",
)
_DEPLOY_SETUP_ACTION = ManualStepAction(
    key="deploy-setup",
    summary="apply `infra/deploy/setup.sh` on `agents-vm`",
    steps_md=f"**Update deploy helper (`infra/deploy/setup.sh`) on `agents-vm`:**\n{_vm_ssh_block('sudo bash \"$REPO_DIR/infra/deploy/setup.sh\"')}",
    verification_md="`infra/deploy/setup.sh` exits `0` and `/usr/local/lib/forecast-deploy` matches `origin/main` (host-level paths are outside `forecast-agent` visibility).",
)
_BACKTEST_SETUP_ACTION = ManualStepAction(
    key="backtest-setup",
    summary="apply `infra/forecast-backtest/setup.sh` on `agents-vm`",
    steps_md=f"**Update backtest host setup (`infra/forecast-backtest/setup.sh`) on `agents-vm`:**\n{_vm_ssh_block('sudo bash \"$REPO_DIR/infra/forecast-backtest/setup.sh\" \"$BUCKET\"', need_bucket=True)}",
    verification_md="`infra/forecast-backtest/setup.sh` exits `0` on `agents-vm` (host ACLs/systemd slices are outside `forecast-agent` visibility).",
)
_DATA_SETUP_ACTION = ManualStepAction(
    key="forecast-data-setup",
    summary="apply `infra/forecast-data/setup.sh` on `agents-vm`",
    steps_md=f"**Update forecast-data host setup (`infra/forecast-data/setup.sh`) on `agents-vm`:**\n{_vm_ssh_block('sudo bash \"$REPO_DIR/infra/forecast-data/setup.sh\" \"$BUCKET\"', need_bucket=True)}",
    verification_md="`infra/forecast-data/setup.sh` exits `0` and `forecast-data-web.service` stays active (host-level state is outside `forecast-agent` visibility).",
)
_BUDGET_GUARD_ACTION = ManualStepAction(
    key="budget-guard",
    summary="deploy updated `infra/budget-guard/` service",
    steps_md="**Redeploy `infra/budget-guard/`** to GCP Cloud Run / Cloud Functions from `main`.",
    verification_md="Updated `infra/budget-guard/` revision is serving traffic in GCP (outside `forecast-agent` visibility).",
)
_WEBHOOK_DISPATCH_ACTION = ManualStepAction(
    key="webhook-dispatch",
    summary="deploy updated `infra/webhook-dispatch/` service",
    steps_md="**Redeploy `infra/webhook-dispatch/`** to GCP Cloud Run from `main`.",
    verification_md="Updated `infra/webhook-dispatch/` revision is serving traffic in GCP (outside `forecast-agent` visibility).",
)
_RULESET_ACTION = ManualStepAction(
    key="github-ruleset",
    summary="apply updated `infra/github/ruleset-main.json`",
    steps_md="**Apply `infra/github/ruleset-main.json`** to the `wlindley/forecast` `protect-main` ruleset via GitHub UI or `gh api`.",
    verification_md="Live GitHub `protect-main` ruleset matches `infra/github/ruleset-main.json` on `origin/main`.",
)
_STATUS_PAGE_SETUP_ACTION = ManualStepAction(
    key="status-page-setup",
    summary="apply updated `infra/status-page/` setup script",
    steps_md="**Run the updated `infra/status-page/` setup script** from `main` (`enable-pages.sh` or `install-agents-vm-snapshots.sh`).",
    verification_md="Target GitHub Pages / workflow configuration reflects `origin/main`.",
)

_EXACT_PATH_ACTIONS: dict[str, ManualStepAction] = {
    "infra/setup-vm.sh": _SETUP_VM_ACTION,
    "infra/forecast-data/setup.sh": _DATA_SETUP_ACTION,
    "infra/forecast-data/lib.sh": _DATA_SETUP_ACTION,
    "infra/github/ruleset-main.json": _RULESET_ACTION,
    "infra/status-page/enable-pages.sh": _STATUS_PAGE_SETUP_ACTION,
    "infra/status-page/install-agents-vm-snapshots.sh": _STATUS_PAGE_SETUP_ACTION,
}
_PREFIX_PATH_ACTIONS: tuple[tuple[str, ManualStepAction], ...] = (
    ("infra/agents-vm/", _SETUP_VM_ACTION),
    ("infra/deploy/", _DEPLOY_SETUP_ACTION),
    ("infra/forecast-backtest/", _BACKTEST_SETUP_ACTION),
    ("infra/budget-guard/", _BUDGET_GUARD_ACTION),
    ("infra/webhook-dispatch/", _WEBHOOK_DISPATCH_ACTION),
)


def match_manual_step_action(path: str) -> ManualStepAction | None:
    norm = path.strip().lstrip("./")
    if not norm or "/tests/" in f"/{norm}" or norm.endswith(".md"):
        return None
    if norm in _EXACT_PATH_ACTIONS:
        return _EXACT_PATH_ACTIONS[norm]
    for prefix, action in _PREFIX_PATH_ACTIONS:
        if norm.startswith(prefix):
            return action
    return None
