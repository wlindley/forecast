"""Production CloudActions: the real GCP calls (external boundary, not unit-tested).

User docs:
    GcpActions(project, zone, instance).stop_vm()         # stop the agents VM
    GcpActions(project, zone, instance).unlink_billing()  # detach billing (hard cap)

Maintainer docs:
    Clients and their google-cloud packages are imported lazily inside each
    action method: `google-cloud-compute` loads ~200+ MiB of protobuf
    descriptors at import time, which otherwise OOMed 256 MiB containers on
    cold start even for ignored/NONE alerts. Stopping an already-stopped VM
    is a no-op in the Compute API, so repeated alerts are safe. Unlinking
    means setting an empty billing account; it needs
    roles/billing.projectManager on the project. After unlinking, this
    function itself stops running (no billing).
"""
from __future__ import annotations

_STOP_TIMEOUT_S = 300


class GcpActions:
    def __init__(self, project: str, zone: str, instance: str):
        self._project = project
        self._zone = zone
        self._instance = instance

    def stop_vm(self) -> None:
        from google.cloud import compute_v1

        operation = compute_v1.InstancesClient().stop(
            project=self._project, zone=self._zone, instance=self._instance)
        operation.result(timeout=_STOP_TIMEOUT_S)

    def unlink_billing(self) -> None:
        from google.cloud import billing_v1

        billing_v1.CloudBillingClient().update_project_billing_info(
            name=f"projects/{self._project}",
            project_billing_info=billing_v1.ProjectBillingInfo(billing_account_name=""))
