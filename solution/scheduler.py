"""Global fast-first queue with worker affinity for paused adapter state."""
from __future__ import annotations

import logging
import math
import os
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
    exporting: bool = False
    artifact_key: str | None = None
    work_tokens: float = 1.
    length_hint: float = 128.
    artifact_data: bytes | None = None
    compute_cost: float = 1.
    reservation: int | None = None


def choose_job(jobs, worker):
    eligible = (j for j in jobs if j.status in {"queued", "running"} and not j.in_flight
                and j.owner in (None, worker))
    return min(eligible, key=lambda j: (j.spec["tier"] != "fast", j.sequence), default=None)


class Scheduler:
    def __init__(self, model_path, devices, pad_id, artifact_dir):
        self.shared = os.getenv('SOUP_ENGINE','shared') != 'serial'
        if self.shared:
            from solution.shared import worker_main
        else:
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
        self.events = ctx.Queue(maxsize=max(4,4*len(devices)))
        self.commands = [ctx.Queue() for _ in devices]
        self.processes = [ctx.Process(target=worker_main, args=(
            i, device, model_path, pad_id, str(artifact_dir), self.commands[i], self.events),
            name=f"trainer-{i}", daemon=True) for i, device in enumerate(devices)]
        self.busy = [False] * len(devices)
        self.last_job = [None] * len(devices)
        self.thread = None
        self.worker_metrics = {}
        self.storage_fault = None
        self.storage_retry_at = 0.
        from solution.artifacts import ArtifactStore
        self.artifacts = ArtifactStore(artifact_dir)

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
                    self.worker_metrics[event['worker']]=event.get('metrics',{})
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
            job.work_tokens = sum(len(r['input_ids']) for r in rows)*spec.train.epochs
            job.length_hint = sum(len(r['input_ids']) for r in rows)/len(rows)
            # Relative work model: frozen GEMMs + attention's L^2 term + LoRA
            # rank/target work. It uses request data only, no reference timings.
            target_width={'q_proj':3,'k_proj':2,'v_proj':2,'o_proj':3,
                          'gate_proj':4,'up_proj':4,'down_proj':4}
            fraction=sum(target_width[t] for t in spec.lora.targets)/22.
            job.compute_cost=job.work_tokens*(1+.14*spec.lora.r/64*fraction)+(
                sum(len(r['input_ids'])**2 for r in rows)*spec.train.epochs/4096)+job.total_steps*64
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
            metrics = getattr(self,'worker_metrics',{})
            totals = {key: sum(v.get(key,0) for v in metrics.values())
                      for key in ('shared_micro_batches','micro_batches','real_tokens','padded_tokens','oom_retries','overflow_retries')}
            return {"ready": self.ready, "devices": self.devices, "jobs": dict(Counter(j.status for j in self.jobs.values())),
                    "preemptions": self.preemptions, "uptime_s": time.time() - self.started_at, "offline": True,
                    **totals,'max_shared_jobs':max((v.get('max_shared_jobs',0) for v in metrics.values()),default=0),
                    'workers':metrics,'artifacts':self.artifacts.stats() if hasattr(self,'artifacts') else {},
                    'startup_seconds':getattr(self,'startup_seconds',None)}

    def _recover_storage(self):
        if self.storage_fault:
            if time.monotonic()<self.storage_retry_at: return
            self.storage_retry_at=time.monotonic()+1.
            from solution.artifacts import StorageCapacityError
            with self.lock:
                pending=[job for job in self.jobs.values() if job.artifact_data is not None]
            for job in pending:
                try:
                    if not self.artifacts.put(job.job_id,job.artifact_data): return
                except StorageCapacityError: return
                with self.lock:
                    job.artifact_key=job.job_id
                    job.artifact_data=None
            with self.lock:
                self.storage_fault=None
                self.ready=True

    def _dispatch(self):
        if self.storage_fault: return
        if self.shared:
            return self._dispatch_shared()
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

    def _dispatch_shared(self):
        if os.getenv('SOUP_SCHEDULER','stable')=='cost': return self._dispatch_cost()
        remaining=lambda j: j.work_tokens*max(0,1-j.done_steps/j.total_steps)
        fast_load=lambda worker: sum(remaining(j) for j in self.jobs.values()
             if j.owner==worker and j.status in {'queued','running'} and not j.exporting and j.spec['tier']=='fast')
        # Revisit the least fast-loaded GPU first, not always device zero.
        order=sorted(range(len(self.devices)),key=lambda w:(self.busy[w],fast_load(w)))
        for worker in order:
            if self.busy[worker]: continue
            eligible = sorted((j for j in self.jobs.values() if j.status in {'queued','running'}
                and not j.in_flight and not j.exporting and j.owner in (None,worker)),
                key=lambda j:(j.spec['tier']!='fast',remaining(j),j.sequence))
            # A new fast job may reserve the other GPU if its fast backlog is
            # smaller. Its wait is then only that worker's current micro-batch.
            preferred=min(range(len(self.devices)),key=lambda w:(fast_load(w),self.busy[w]))
            if preferred!=worker and fast_load(worker)>fast_load(preferred):
                eligible=[j for j in eligible if j.owner is not None or j.spec['tier']!='fast']
            if not eligible: continue
            free_workers = sum(not b for b in self.busy)
            count = min(int(os.getenv('SOUP_CANDIDATE_JOBS','8')),max(1,math.ceil(len(eligible)/max(1,free_workers))))
            group = eligible[:count]
            command = []
            for j in group:
                payload = {'spec':j.spec,'rows':j.rows} if j.owner is None else None
                command.append((j.job_id,payload))
                j.owner,j.in_flight,j.status = worker,True,'running'
                if payload is not None: j.rows = []
            previous = self.jobs.get(self.last_job[worker])
            if previous and previous.status=='running' and any(j.spec['tier']=='fast' for j in group) and previous.spec['tier']=='batch':
                self.preemptions += 1
            self.last_job[worker] = group[0].job_id
            self.commands[worker].put(command)
            self.busy[worker] = True

    def _dispatch_cost(self):
        """Online load reservations, long batch work first, fast preemption unchanged."""
        remaining=lambda j:j.compute_cost*max(0,1-j.done_steps/j.total_steps)
        active=[j for j in self.jobs.values() if j.status in {'queued','running'} and not j.exporting]
        load=[sum(remaining(j) for j in active if j.owner==w) for w in range(len(self.devices))]
        fast_load=[sum(remaining(j) for j in active if j.owner==w and j.spec['tier']=='fast') for w in range(len(self.devices))]
        waiting=sorted((j for j in active if j.owner is None),
            key=lambda j:(j.spec['tier']!='fast',remaining(j) if j.spec['tier']=='fast' else -remaining(j),j.sequence))
        for j in waiting:
            worker=min(range(len(self.devices)),key=lambda w:(fast_load[w] if j.spec['tier']=='fast' else load[w],
                load[w],self.busy[w]))
            j.reservation=worker; load[worker]+=remaining(j)
            if j.spec['tier']=='fast': fast_load[worker]+=remaining(j)
        now=time.time()
        for worker in sorted(range(len(self.devices)),key=lambda w:(self.busy[w],load[w])):
            if self.busy[worker]: continue
            def priority(j):
                urgent=j.deadline-now<60
                return (j.spec['tier']!='fast',not urgent,
                    j.deadline if urgent else remaining(j) if j.spec['tier']=='fast' else -remaining(j),j.sequence)
            eligible=sorted((j for j in active if not j.in_flight and
                (j.owner==worker or j.owner is None and j.reservation==worker)),key=priority)
            group=eligible[:int(os.getenv('SOUP_CANDIDATE_JOBS','8'))]
            if not group: continue
            command=[]
            for j in group:
                payload={'spec':j.spec,'rows':j.rows} if j.owner is None else None
                command.append((j.job_id,payload))
                j.owner,j.in_flight,j.status=worker,True,'running'
                if payload is not None: j.rows=[]
            previous=self.jobs.get(self.last_job[worker])
            if previous and previous.status=='running' and previous.spec['tier']=='batch' and group[0].spec['tier']=='fast':
                self.preemptions+=1
            self.last_job[worker]=group[0].job_id
            self.commands[worker].put(command); self.busy[worker]=True

    def _loop(self):
        while not self.stopping.is_set():
            self._recover_storage()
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
            if event['kind']=='artifact':
                # Never hold the HTTP/status lock across disk IO or backpressure.
                from solution.artifacts import StorageCapacityError
                try:
                    stored=self.artifacts.put(event['job_id'],event['data'])
                except StorageCapacityError as exc:
                    # Fail visibly rather than deadlocking the event loop. The
                    # already-produced result is kept in the bounded IPC reserve;
                    # all completed jobs remain downloadable. Stop new work.
                    with self.lock:
                        self.storage_fault=str(exc)
                        self.storage_retry_at=time.monotonic()+1.
                        self.ready=False
                        self.jobs[event['job_id']].artifact_data=event['data']
                    LOG.critical('Storage capacity exhausted: %s',exc)
                    stored=True
                if stored:
                    with self.lock:
                        job = self.jobs[event['job_id']]
                        if job.artifact_data is None: job.artifact_key = job.job_id
                        job.exporting = job.in_flight = False
                        job.status,job.done_at = 'done',time.time()
                continue
            with self.lock:
                worker = event["worker"]
                if event['kind'] in {'export_done','export_error'}:
                    job = self.jobs[event['job_id']]
                    job.exporting = job.in_flight = False
                    job.done_at = time.time()
                    if event['kind']=='export_done':
                        job.adapter_dir,job.status = event['adapter_dir'],'done'
                    else:
                        job.status = 'failed'
                        LOG.error('export failed: %s',event['error'])
                    continue
                if event['kind'] in {'batch','batch_error'}:
                    self.busy[worker] = False
                    for job in self.jobs.values():
                        if job.owner==worker and not job.exporting: job.in_flight = False
                    if event['kind']=='batch_error':
                        LOG.error('shared batch failed: %s',event['error'])
                        for name in event['jobs']: self.jobs[name].status = 'failed'
                        continue
                    self.worker_metrics[worker] = {**event['metrics'],'token_budget':event['token_budget'],
                                                   'shared_jobs':event['shared_jobs']}
                    for r in event['results']:
                        job = self.jobs[r['job_id']]
                        job.done_steps,job.loss = r['done_steps'],r['loss']
                        if r['finished']: job.exporting = job.in_flight = True
                    continue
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
        # Unblock a writer waiting for disk/RAM capacity before joining it.
        with self.artifacts.condition:
            self.artifacts.closed = True
            self.artifacts.condition.notify_all()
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
        self.artifacts.close()
