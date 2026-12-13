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
