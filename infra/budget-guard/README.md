# infra/budget-guard: automatic GCP spend cap

A Cloud Run function (Cloud Functions gen2) that reads `agents-monthly`
budget alerts from the Pub/Sub topic `budget-alerts` and acts on actual spend
(design: [`docs/design/issue-1.md`](../../docs/design/issue-1.md) §11):

| Actual spend vs budget | Action |
|---|---|
| below 100% | nothing (emails only) |
| 100% or more | **stop `agents-vm`** (reversible) |
| 150% or more | **unlink billing from the project** (hard cap) |

Forecast alerts and alerts for any other budget never trigger an action.

## Deploy (you, from your laptop, from the repo root, after this PR merges)
Needs the budget and topic from design §11.3, which you've already created.
```bash
PROJECT=agents-wlindley; REGION=us-west1; ZONE=us-west1-c
gcloud services enable run.googleapis.com cloudfunctions.googleapis.com cloudbuild.googleapis.com \
  eventarc.googleapis.com artifactregistry.googleapis.com --project=$PROJECT
gcloud iam service-accounts create budget-guard --project=$PROJECT \
  --display-name="Budget guard (stop VM, unlink billing)"
GUARD=budget-guard@$PROJECT.iam.gserviceaccount.com
for ROLE in roles/compute.instanceAdmin.v1 roles/billing.projectManager; do
  gcloud projects add-iam-policy-binding $PROJECT --member=serviceAccount:$GUARD --role=$ROLE
done
gcloud functions deploy budget-guard --gen2 --project=$PROJECT --region=$REGION \
  --runtime=python312 --source=infra/budget-guard --entry-point=budget_guard \
  --trigger-topic=budget-alerts --service-account=$GUARD --trigger-service-account=$GUARD \
  --max-instances=1 --memory=256Mi \
  --set-env-vars=PROJECT=$PROJECT,ZONE=$ZONE,INSTANCE=agents-vm,BUDGET_NAME=agents-monthly
gcloud functions add-invoker-policy-binding budget-guard --project=$PROJECT --region=$REGION \
  --member=serviceAccount:$GUARD
```

## Self-test (safe: uses a fake budget name, so nothing is stopped)
```bash
gcloud pubsub topics publish budget-alerts --project=$PROJECT \
  --message='{"budgetDisplayName":"budget-guard-selftest","costAmount":100,"budgetAmount":40,"currencyCode":"USD"}'
sleep 30
gcloud functions logs read budget-guard --gen2 --project=$PROJECT --region=$REGION --limit=5
# expect: none: ignored: budget 'budget-guard-selftest' is not 'agents-monthly'
```

## If it fires
- **VM stopped:** `gcloud compute instances start agents-vm --zone=$ZONE --project=$PROJECT`
  once you've found the cause. The guard stops it again on the next alert
  (~every 30 min) while spend is still over 100% for the month.
- **Billing unlinked:** `gcloud billing projects link $PROJECT --billing-account=<ID>`,
  then start the VM. If resources were deleted, rebuild with design §7.

## Maintainer notes
- Modules (DAG `main → {handler → guard, gcp_actions}`):
  - `guard.py`: pure `decide(message, GuardConfig) -> Decision`. Never raises
    on bad input, because a raising function makes Pub/Sub redeliver.
  - `handler.py`: `Settings.from_env`, `handle()` logs the decision and calls
    the `CloudActions` boundary.
  - `gcp_actions.py`: the real Compute/Billing calls. `main.py` is the thin
    Pub/Sub entry point.
- Tests: `python3 -m unittest discover -s infra/budget-guard/tests -t infra/budget-guard`
  (also run by CI). `gcp_actions.py` and `main.py` need GCP libraries, so CI
  only compiles them. The self-test above checks them for real.
- Billing data arrives hours late, so the caps are approximate. That's why
  the hard cap sits at 150%.
- If the deploy fails with a Cloud Build permission error, the project's
  default compute service account lacks build rights: grant it
  `roles/cloudbuild.builds.builder` and deploy again.
