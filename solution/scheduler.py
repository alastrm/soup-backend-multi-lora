"""Global fast-first queue with worker affinity for paused adapter state."""
from __future__ import annotations

import logging
import multiprocessing as mp
import queue
import secrets
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass

LOG = logging.getLogger(__name__)


@dataclass
class Job:
    job_id: str
    token: str
    spec: dict
    rows: list
    sequence: int
    deadline: float
    total_steps: int
    owner: int | None = None
    status: str = "queued"
    done_steps: int = 0
    loss: float | None = None
    done_at: float | None = None
    adapter_dir: str | None = None
    in_flight: bool = False


def choose_job(jobs, worker):
    eligible = (j for j in jobs if j.status in {"queued", "running"} and not j.in_flight
                and j.owner in (None, worker))
    return min(eligible, key=lambda j: (j.spec["tier"] != "fast", j.sequence), default=None)


class Scheduler:
    def __init__(self, model_path, devices, pad_id, artifact_dir):
        from solution.training import worker_main
        self.devices = devices
        self.lock = threading.RLock()
        self.jobs = {}
        self.ready = False
        self.closed = False
        self.started_at = time.time()
        self.preemptions = 0
        self.stopping = threading.Event()
        ctx = mp.get_context("spawn")
        self.events = ctx.Queue()
        self.commands = [ctx.Queue() for _ in devices]
        self.processes = [ctx.Process(target=worker_main, args=(
            i, device, model_path, pad_id, str(artifact_dir), self.commands[i], self.events),
            name=f"trainer-{i}", daemon=True) for i, device in enumerate(devices)]
        self.busy = [False] * len(devices)
        self.last_job = [None] * len(devices)
        self.thread = None

    def start(self):
        try:
            for process in self.processes:
                process.start()
            warmed = set()
            until = time.monotonic() + 270
            while len(warmed) != len(self.processes):
                if time.monotonic() > until:
                    raise TimeoutError("GPU workers did not warm up in time")
                try:
                    event = self.events.get(timeout=0.5)
                except queue.Empty:
                    if any(p.exitcode is not None for p in self.processes):
                        raise RuntimeError("training worker exited during startup")
                    continue
                if event["kind"] == "startup_error":
                    raise RuntimeError(event["error"])
                if event["kind"] == "ready":
                    warmed.add(event["worker"])
            self.ready = True
            self.thread = threading.Thread(target=self._loop, name="scheduler", daemon=True)
            self.thread.start()
        except BaseException:
            self.close()
            raise

    def submit(self, spec, rows):
        with self.lock:
            jid = uuid.uuid4().hex
            # No baseline times are sent over the wire. The stand independently
            # scores max(60, 3*T_reference); this response gives the minimum SLA.
            deadline = time.time() + (60 if spec.tier == "fast" else 360)
            job = Job(jid, secrets.token_urlsafe(32), spec.model_dump(exclude={"examples", "job_id"}),
                      rows, len(self.jobs), deadline, spec.total_steps)
            self.jobs[jid] = job
            return {"job_id": jid, "token": job.token, "tier": spec.tier, "deadline": deadline}

    def authorize(self, job_id, authorization):
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None or not isinstance(authorization, str):
                return None
            scheme, separator, token = authorization.partition(" ")
            if scheme.lower() != "bearer" or not separator or not secrets.compare_digest(token.encode(), job.token.encode()):
                return None
            return job

    def status_of(self, job):
        with self.lock:
            return {"status": job.status, "done_steps": job.done_steps, "total_steps": job.total_steps,
                    "loss": job.loss, "done_at": job.done_at}

    def stats(self):
        with self.lock:
            return {"ready": self.ready, "devices": self.devices, "jobs": dict(Counter(j.status for j in self.jobs.values())),
                    "preemptions": self.preemptions, "uptime_s": time.time() - self.started_at, "offline": True}

    def _dispatch(self):
        for worker in range(len(self.devices)):
            if self.busy[worker]:
                continue
            job = choose_job(self.jobs.values(), worker)
            if job is None:
                continue
            previous = self.jobs.get(self.last_job[worker])
            if previous and previous.job_id != job.job_id and previous.status == "running":
                self.preemptions += 1
            payload = {"spec": job.spec, "rows": job.rows} if job.owner is None else None
            job.owner, job.in_flight, job.status = worker, True, "running"
            # The worker owns its encoded rows now; completed jobs consume no dataset RAM.
            if payload is not None:
                job.rows = []
            self.commands[worker].put((job.job_id, payload))
            self.busy[worker] = True
            self.last_job[worker] = job.job_id

    def _loop(self):
        while not self.stopping.is_set():
            with self.lock:
                self._dispatch()
            try:
                event = self.events.get(timeout=0.01)
            except queue.Empty:
                if any(p.exitcode is not None for p in self.processes):
                    LOG.critical("training worker died; readiness revoked")
                    self.ready = False
                    return
                continue
            with self.lock:
                worker = event["worker"]
                job = self.jobs[event["job_id"]]
                self.busy[worker] = job.in_flight = False
                if event["kind"] == "job_error":
                    job.status = "failed"
                    job.done_at = time.time()
                    LOG.error("job %s failed:\n%s", job.job_id, event["error"])
                else:
                    job.done_steps, job.loss = event["done_steps"], event["loss"]
                    if event["finished"]:
                        job.adapter_dir = event["adapter_dir"]
                        job.status, job.done_at = "done", time.time()

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.ready = False
        self.stopping.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
        for command in self.commands:
            command.put(None)
        for process in self.processes:
            if process.pid is None:
                continue
            process.join(timeout=3)
            if process.is_alive():
                process.terminate()
                process.join(timeout=3)
        for command in self.commands:
            command.close()
        self.events.close()
