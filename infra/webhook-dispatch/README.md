# infra/webhook-dispatch: instant PR-review & shepherd wakeup

A Cloud Run function (Cloud Functions gen2) that receives GitHub App webhooks
for PR reviews (including bare owner approvals), inline review comments, pushes
to `main`, and failed `unit-tests` check runs on PR branches, verifies
`X-Hub-Signature-256` and event-scoped trusted senders (`wlindley`, plus
`AGENT_LOGINS` for `push`/`check_run`), and triggers `workflow_dispatch` on
`issue-agent.yml` at `ref: main` (design:
[`docs/design/issue-1.md`](../../docs/design/issue-1.md) §14,
[`docs/design/issue-82.md`](../../docs/design/issue-82.md) §7.1).

## One-time setup & deploy (you, from your laptop, repo root)

### 1. GitHub App (`forecast-agent`)
1. Open App settings → **Permissions & events** → under **Repository permissions**,
   set **Actions: Read and write** and **Checks: Read-only** (unlocks the
   **Check run** event checkbox; keep **Workflows**, **Administration**, and
   **Secrets** at **No access**), then accept the updated permissions on the
   repo installation.
2. Under **Credentials → Key pairs**, generate a **second private key** `.pem`
   for Cloud Run (leaves `agents-vm`'s key untouched; independently revocable).

### 2. GCP secrets and least-privilege service account
```bash
PROJECT=agents-wlindley; REGION=us-west1
gcloud services enable secretmanager.googleapis.com --project=$PROJECT
gcloud iam service-accounts create webhook-dispatch --project=$PROJECT \
  --display-name="GitHub App webhook -> Actions workflow_dispatch"
SA=webhook-dispatch@$PROJECT.iam.gserviceaccount.com

WEBHOOK_SECRET=$(openssl rand -hex 32)
printf '%s' "$WEBHOOK_SECRET" | gcloud secrets create github-webhook-secret \
  --project=$PROJECT --replication-policy=automatic --data-file=-
gcloud secrets create github-app-private-key \
  --project=$PROJECT --replication-policy=automatic --data-file=<PATH_TO_SECOND_PEM>
rm -f <PATH_TO_SECOND_PEM>

for SECRET in github-webhook-secret github-app-private-key; do
  gcloud secrets add-iam-policy-binding $SECRET --project=$PROJECT \
    --member=serviceAccount:$SA --role=roles/secretmanager.secretAccessor
done
```

### 3. Deploy Cloud Run function
Pull `main` first so `infra/webhook-dispatch/` is present locally:
```bash
git checkout main && git pull
gcloud functions deploy webhook-dispatch --gen2 --project=$PROJECT --region=$REGION \
  --runtime=python312 --source=infra/webhook-dispatch --entry-point=webhook_dispatch \
  --trigger-http --allow-unauthenticated --service-account=$SA \
  --max-instances=1 --memory=256Mi --timeout=30s \
  --set-env-vars='REPO=wlindley/forecast,OWNER=wlindley,WORKFLOW=issue-agent.yml,REF=main,APP_ID=6053044,INSTALLATION_ID=188885366,AGENT_LOGINS=forecast-agent[bot]' \
  --set-secrets=WEBHOOK_SECRET=github-webhook-secret:latest,APP_PRIVATE_KEY=github-app-private-key:latest
gcloud functions describe webhook-dispatch --gen2 --project=$PROJECT --region=$REGION \
  --format='value(serviceConfig.uri)'
```

### 4. Enable the webhook on `forecast-agent`
1. In App settings → **Webhook**, check **Active**, set **Webhook URL** to the
   URI printed above, and set **Secret** to `echo "$WEBHOOK_SECRET"`.
2. Under **Permissions & events → Subscribe to events**, check **only**
   **Pull request review**, **Pull request review comment**, **Push**, and
   **Check run**, then save.
3. Under **Advanced → Recent Deliveries**, confirm the `ping` delivery returned
   `200 pong`, then clear `WEBHOOK_SECRET` from your shell (`unset WEBHOOK_SECRET`).

## Verify & troubleshoot
```bash
gcloud functions logs read webhook-dispatch --gen2 --project=agents-wlindley --region=us-west1 --limit=20
```
- `200 pong`: webhook secret and endpoint are wired.
- `200 ignored: ...`: valid signature, intentionally skipped (e.g. bare non-approval review, non-`main` push, passing check run).
- `202 dispatched`: `workflow_dispatch` succeeded.
- `502 dispatch failed`: check App **Actions: Read and write** permission and
  installation approval, or rotate `github-app-private-key`.

## Maintainer notes
- **DAG** `main.py → {handler.py → webhook.py, github_dispatch.py} → validation.py`:
  - `validation.py`: self-contained stdlib input validators shared across config classes.
  - `webhook.py`: pure HMAC-SHA256 verification and event-scoped review/push/check-run filter.
  - `github_dispatch.py`: App JWT (`cryptography` imported lazily) + REST calls.
  - `handler.py`: HTTP method/size guards, `Settings.from_env`, `Dispatcher` Protocol.
  - `main.py`: thin `functions_framework.http` entry point.
- **Tests (stdlib-only, also run by `.github/workflows/tests.yml`):**
  `python3 -m unittest discover -v -s infra/webhook-dispatch/tests -t infra/webhook-dispatch`
- **Cost & security:** `--allow-unauthenticated` is gated by constant-time HMAC
  before JSON parsing; `webhook-dispatch` SA has zero project-level roles;
  `--max-instances=1 --memory=256Mi` plus `budget-guard` cap worst-case spend.
