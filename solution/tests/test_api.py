import io
import json
import tarfile
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from solution.export import ADAPTER_FILES
from solution.scheduler import Scheduler, choose_job
from solution.server import create_app
from solution.tests.test_contracts import payload


class ApiTest(unittest.TestCase):
    def setUp(self):
        self.scheduler = Scheduler.__new__(Scheduler)
        self.scheduler.lock = threading.RLock()
        self.scheduler.jobs = {}
        self.scheduler.ready = True
        self.scheduler.devices = ["cpu"]
        self.scheduler.started_at = time.time()
        self.scheduler.preemptions = 0
        self.client = TestClient(create_app(self.scheduler))
        self.encoding = patch("solution.data.encode_examples", return_value=[{"answer_tokens": 1}] * 3)
        self.encoding.start()
        self.addCleanup(self.encoding.stop)

    def post(self, **overrides):
        response = self.client.post("/v1/jobs", json=payload(**overrides))
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_http_security_contract_and_tar(self):
        a, b = self.post(), self.post()
        self.assertNotEqual(a["job_id"], b["job_id"])
        self.assertNotEqual(a["job_id"], "duplicate-client-id")
        self.assertEqual(set(a), {"job_id", "token", "tier", "deadline"})
        url = "/v1/jobs/" + a["job_id"]
        auth = {"Authorization": "Bearer " + a["token"]}
        for token in [None, "", "broken", "Bearer", "Bearer wrong", "Bearer " + b["token"]]:
            headers = {} if token is None else {"Authorization": token}
            for suffix in ["", "/adapter"]:
                self.assertEqual(self.client.get(url + suffix, headers=headers).status_code, 404)
        self.assertEqual(self.client.get("/v1/jobs/unknown", headers=auth).status_code, 404)
        self.assertEqual(self.client.get(url + "/adapter", headers=auth).status_code, 409)
        response = self.client.get(url, headers=auth)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(set(response.json()), {"status", "done_steps", "total_steps", "loss", "done_at"})
        self.assertEqual(response.json()["total_steps"], 4)
        with tempfile.TemporaryDirectory() as directory:
            for name in ADAPTER_FILES:
                (Path(directory) / name).write_bytes(b"example")
            job = self.scheduler.jobs[a["job_id"]]
            job.status, job.adapter_dir = "done", directory
            response = self.client.get(url + "/adapter", headers=auth)
            self.assertEqual(response.status_code, 200)
            with tarfile.open(fileobj=io.BytesIO(response.content)) as tf:
                self.assertEqual(tuple(tf.getnames()), ADAPTER_FILES)
        self.assertEqual(self.client.get("/v1/stats").status_code, 200)
        self.scheduler.ready = False
        self.assertEqual(self.client.get("/v1/stats").status_code, 503)

    def test_invalid_json_and_payload_are_400(self):
        for body in [payload(tier="premium"), payload(examples=[{"instruction": "x"}]), {}, [], None]:
            self.assertEqual(self.client.post("/v1/jobs", json=body).status_code, 400)
        self.assertEqual(self.client.post("/v1/jobs", content="{", headers={"Content-Type": "application/json"}).status_code, 400)

    def test_fast_priority_and_worker_affinity(self):
        a = self.post()
        b = self.post(tier="fast")
        batch, fast = self.scheduler.jobs[a["job_id"]], self.scheduler.jobs[b["job_id"]]
        batch.owner, batch.status = 0, "running"
        self.assertIs(choose_job(self.scheduler.jobs.values(), 0), fast)
        fast.owner = 1
        self.assertIs(choose_job(self.scheduler.jobs.values(), 0), batch)
        self.assertIs(choose_job(self.scheduler.jobs.values(), 1), fast)


if __name__ == "__main__":
    unittest.main()
