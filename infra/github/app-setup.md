# GitHub App setup (`forecast-agent`)

One-time setup for the agent's GitHub identity (design: [`docs/design/issue-1.md`](../../docs/design/issue-1.md) §13).

## 1. Create the GitHub App (web UI)
Go to **GitHub → Settings → Developer settings → GitHub Apps → New GitHub App**:
- **GitHub App name:** `forecast-agent` (if taken globally, pick a unique slug like `wlindley-forecast-agent` — note the exact slug, because its bot login will be `<slug>[bot]`).
- **Homepage URL:** `https://github.com/wlindley/forecast`
- **Webhook:** enabled and pointed at the Cloud Run `webhook-dispatch` endpoint for PR review and shepherd wakeups (see [`infra/webhook-dispatch/README.md`](../webhook-dispatch/README.md)).
- **Repository permissions:**
  - **Actions:** Read and write (used by `webhook-dispatch` for `workflow_dispatch` on `issue-agent.yml`)
  - **Checks:** Read-only (required to unlock the **Check run** webhook subscription under **Subscribe to events**)
  - **Contents:** Read and write
  - **Issues:** Read and write
  - **Pull requests:** Read and write
  - **Metadata:** Read-only (selected automatically)
  - Leave **Workflows**, **Administration**, and **Secrets** at **No access**.
- **Where can this GitHub App be installed?:** **Only on this account**.
- Click **Create GitHub App**.
- Note the **App ID** shown at the top of the settings page.

## 2. Generate a private key
- On the App's settings page, open **Credentials → Key pairs** → **Generate a private key**.
- A `.pem` file downloads to your laptop. Keep it private; never commit it.

## 3. Install the App on `wlindley/forecast` only
- In the left sidebar of the App's settings page, click **Install App** → **Install** next to your account.
- Choose **Only select repositories** → select `wlindley/forecast` → **Install**.
- Note the **Installation ID**: it's the number at the end of the URL (`https://github.com/settings/installations/<INSTALLATION_ID>`).

## 4. Place the private key on `agents-vm`
From your laptop (replace `<PATH_TO_PEM>`):
```bash
PROJECT=agents-wlindley; ZONE=us-west1-c
gcloud compute scp <PATH_TO_PEM> agents-vm:/tmp/app.pem --project=$PROJECT --zone=$ZONE --tunnel-through-iap
gcloud compute ssh agents-vm --project=$PROJECT --zone=$ZONE --tunnel-through-iap -- \
  'sudo install -d -o forecast-agent -g forecast-agent -m 700 ~forecast-agent/.config/forecast-agent &&
   sudo install -o forecast-agent -g forecast-agent -m 600 /tmp/app.pem ~forecast-agent/.config/forecast-agent/app.pem &&
   rm -f /tmp/app.pem'
```
Delete the local `.pem` download from your laptop once verified.

## 5. Record the non-secret IDs
Non-secret App metadata (`app_id`, `installation_id`, and bot login) is committed in `tools/issue_agent/app.json`. If you ever recreate the App, update `tools/issue_agent/app.json` and the `APP_ID`/`INSTALLATION_ID` env vars on `infra/webhook-dispatch/`.
