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
        self.encoding = patch("solution.data.encode_examples", return_value=[{"answer_tokens": 1,
                              "input_ids":[1,2],"attention_mask":[1,1],"labels":[-100,2]}] * 3)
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

    def test_concurrent_encoding_is_serialized_for_mutable_fast_tokenizer(self):
        from concurrent.futures import ThreadPoolExecutor
        state={'active':0,'peak':0}
        lock=threading.Lock()
        def encoding(*args,**kwargs):
            with lock:
                state['active']+=1; state['peak']=max(state['peak'],state['active'])
            time.sleep(.015)
            with lock: state['active']-=1
            return [{'input_ids':[1,2],'attention_mask':[1,1],'labels':[-100,2],'answer_tokens':1}]*3
        with patch('solution.data.encode_examples',side_effect=encoding):
            with ThreadPoolExecutor(max_workers=8) as pool:
                replies=list(pool.map(lambda _:self.client.post('/v1/jobs',json=payload()),range(16)))
        self.assertTrue(all(response.status_code==200 for response in replies))
        self.assertEqual(state['peak'],1)
        self.assertEqual(len({response.json()['job_id'] for response in replies}),16)

    def test_memory_export_after_enospc_is_done_and_repeatably_downloadable(self):
        import errno
        import torch
        from solution.artifacts import ArtifactStore
        from solution.export import render_snapshot
        with tempfile.TemporaryDirectory() as directory:
            store=ArtifactStore(directory,memory_limit=2**20)
            store._available=lambda:16*2**30
            self.scheduler.artifacts=store
            try:
                reply=self.post(); job=self.scheduler.jobs[reply['job_id']]
                data=render_snapshot({'r':4},{'A':torch.zeros(4,4)})
                with patch.object(store,'_write',side_effect=OSError(errno.ENOSPC,'full')):
                    self.assertTrue(store.put(job.job_id,data))
                job.status,job.artifact_key='done',job.job_id
                url='/v1/jobs/'+job.job_id+'/adapter'
                headers={'Authorization':'Bearer '+reply['token']}
                for _ in range(2):
                    response=self.client.get(url,headers=headers)
                    self.assertEqual(response.status_code,200)
                    self.assertEqual(response.content,data)
                self.assertEqual(self.client.get(url).status_code,404)
                self.assertEqual(self.scheduler.status_of(job)['status'],'done')
            finally: store.close()

    def test_capacity_fault_keeps_completed_result_and_recovers_after_disk_frees(self):
        import queue
        from solution.artifacts import ArtifactStore
        with tempfile.TemporaryDirectory() as directory:
            store=ArtifactStore(directory,memory_limit=0,hard_limit=0,compression=False,disk_reserve=0)
            self.scheduler.artifacts=store
            reply=self.post(); job=self.scheduler.jobs[reply['job_id']]
            self.scheduler.shared=True
            self.scheduler.closed=False
            self.scheduler.storage_fault=None
            self.scheduler.storage_retry_at=0.
            self.scheduler.stopping=threading.Event()
            self.scheduler.events=queue.Queue()
            self.scheduler.processes=[]
            self.scheduler.busy=[True]
            self.scheduler.last_job=[None]
            self.scheduler.commands=[queue.Queue()]
            data=b'complete adapter payload'
            try:
                with patch.object(store,'_write',side_effect=OSError(28,'full')):
                    self.scheduler.events.put(dict(kind='artifact',worker=0,job_id=job.job_id,data=data))
                    thread=threading.Thread(target=self.scheduler._loop)
                    thread.start()
                    until=time.monotonic()+2
                    while job.status!='done' and time.monotonic()<until: time.sleep(.01)
                    self.assertEqual(job.status,'done')
                    self.assertFalse(self.scheduler.ready)
                    self.assertEqual(self.client.get('/v1/stats').status_code,503)
                    url='/v1/jobs/'+job.job_id+'/adapter'
                    self.assertEqual(self.client.get(url,headers={'Authorization':'Bearer '+reply['token']}).content,data)
                    self.assertTrue(thread.is_alive())
                self.scheduler.storage_retry_at=0
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=4) as pool:
                    downloads=list(pool.map(lambda _:self.client.get(url,headers={
                        'Authorization':'Bearer '+reply['token']}),range(24)))
                self.assertTrue(all(r.status_code==200 and r.content==data for r in downloads))
                until=time.monotonic()+2
                while not self.scheduler.ready and time.monotonic()<until: time.sleep(.01)
                self.assertTrue(self.scheduler.ready)
                self.assertIsNone(job.artifact_data)
                self.assertEqual(store.get(job.job_id).read_bytes(),data)
            finally:
                self.scheduler.stopping.set(); thread.join(timeout=2); store.close()


if __name__ == "__main__":
    unittest.main()
