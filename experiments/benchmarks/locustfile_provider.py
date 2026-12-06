"""Optional Locust load-test file for the SAGA Provider ``POST /access`` endpoint.

Usage (requires CA, MongoDB, Provider running and bench credentials provisioned via env vars):
    set SAGA_LOCUST_I_AID=...
    set SAGA_LOCUST_T_AID=...
    set SAGA_LOCUST_CERT=...
    set SAGA_LOCUST_KEY=...
    locust -f experiments/benchmarks/locustfile_provider.py --headless -u 20 -r 5 -t 20s --host https://127.0.0.1:5000
"""

from __future__ import annotations

import os
from locust import HttpUser, between, task


class SagaProviderAccessUser(HttpUser):
    """Locust user issuing mTLS POST /access requests against the SAGA Provider."""

    wait_time = between(0.0, 0.01)

    def on_start(self) -> None:
        self.i_aid = os.environ["SAGA_LOCUST_I_AID"]
        self.t_aid = os.environ["SAGA_LOCUST_T_AID"]
        self.ca_cert = os.environ.get("SAGA_LOCUST_CA_CERT", "saga/ca/ca.crt")
        self.client_cert = (
            os.environ["SAGA_LOCUST_CERT"],
            os.environ["SAGA_LOCUST_KEY"],
        )

    @task
    def request_otk_access(self) -> None:
        with self.client.post(
            "/access",
            json={"i_aid": self.i_aid, "t_aid": self.t_aid},
            verify=self.ca_cert,
            cert=self.client_cert,
            catch_response=True,
        ) as resp:
            if resp.status_code == 200 and resp.json().get("one_time_keys"):
                resp.success()
            else:
                resp.failure(f"HTTP {resp.status_code}")

