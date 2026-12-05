from __future__ import annotations

import asyncio
import logging
import os
import time
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, FileResponse

from solution.contracts import JobSpec
from solution.export import archive_adapter
from solution.artifacts import safe_temp_root


def select_devices():
    import torch
    value = os.getenv("SOUP_DEVICES", "auto").strip().lower()
    if value == "auto":
        return [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]
    devices = [x.strip() for x in value.split(",")]
    if devices == ["cpu"]:
        return devices
    if not devices or len(set(devices)) != len(devices):
        raise ValueError("SOUP_DEVICES must name distinct CUDA devices, or cpu")
    for device in devices:
        if not device.startswith("cuda:") or not device[5:].isdigit() or int(device[5:]) >= torch.cuda.device_count():
            raise ValueError(f"unavailable device: {device}")
    return devices


@asynccontextmanager
async def lifespan(app):
    startup=time.monotonic()
    from solution.bootstrap import prepare_model
    model_path = await asyncio.to_thread(prepare_model)
    # These libraries first see HF offline mode after the download completes.
    from transformers import AutoTokenizer
    from solution.scheduler import Scheduler
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    from solution.data import encode_examples
    encode_examples([{'instruction':'Say hello.','output':'Hello.'}],tokenizer,64)
    scheduler = Scheduler(model_path, select_devices(), tokenizer.pad_token_id or 0,
                          safe_temp_root(os.getenv('SOUP_ARTIFACT_DIR')))
    app.state.tokenizer, app.state.scheduler = tokenizer, scheduler
    try:
        await asyncio.to_thread(scheduler.start)
        scheduler.startup_seconds=time.time()-float(os.getenv('SOUP_STARTED_AT',str(time.time()-(time.monotonic()-startup))))
        logging.getLogger(__name__).info('service startup complete in %.3fs',scheduler.startup_seconds)
        yield
    finally:
        await asyncio.to_thread(scheduler.close)


def create_app(service=None, tokenizer=None):
    app = FastAPI(lifespan=lifespan if service is None else None, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.encoding_lock=threading.Lock()
    if service is not None:
        app.state.scheduler, app.state.tokenizer = service, tokenizer

    @app.exception_handler(RequestValidationError)
    async def invalid_payload(request, exc):
        return JSONResponse(status_code=400, content={"detail": "invalid job payload"})

    @app.get("/v1/stats")
    def stats(request: Request):
        scheduler = request.app.state.scheduler
        if not scheduler.ready:
            raise HTTPException(status_code=503, detail=getattr(scheduler,'storage_fault',None) or 'warming up')
        return scheduler.stats()

    @app.post("/v1/jobs")
    def submit(spec: JobSpec, request: Request):
        from solution.data import encode_examples
        scheduler = request.app.state.scheduler
        if not scheduler.ready:
            raise HTTPException(status_code=503, detail=getattr(scheduler,'storage_fault',None) or 'warming up')
        try:
            # Fast tokenizer truncation/padding settings are mutable. Protect
            # the whole formatting/masking transaction across concurrent calls.
            with request.app.state.encoding_lock:
                rows = encode_examples([x.model_dump(exclude_none=True) for x in spec.examples],
                                       request.app.state.tokenizer, spec.train.max_len)
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        with scheduler.lock:
            if not scheduler.ready:
                raise HTTPException(status_code=503, detail=getattr(scheduler,'storage_fault',None) or 'warming up')
            return scheduler.submit(spec, rows)

    def authorized(request, job_id, authorization):
        job = request.app.state.scheduler.authorize(job_id, authorization)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return job

    @app.get("/v1/jobs/{job_id}")
    def status(job_id: str, request: Request, authorization: str | None = Header(default=None)):
        return request.app.state.scheduler.status_of(authorized(request, job_id, authorization))

    @app.get("/v1/jobs/{job_id}/adapter")
    def adapter(job_id: str, request: Request, authorization: str | None = Header(default=None)):
        job = authorized(request, job_id, authorization)
        scheduler=request.app.state.scheduler
        # Recovery can move emergency data to the store while a GET is being
        # served. Capture one coherent location and retain its bytes reference.
        with scheduler.lock:
            data,key,directory=job.artifact_data,job.artifact_key,job.adapter_dir
            if job.status != "done" or (directory is None and key is None and data is None):
                raise HTTPException(status_code=409, detail="adapter not ready")
        if data is not None:
            return Response(data,media_type='application/x-tar')
        if key is not None:
            item = scheduler.artifacts.get(key)
            if isinstance(item,bytes):
                return Response(item,media_type='application/x-tar',
                                headers={'Content-Disposition':'attachment; filename="adapter.tar"'})
            return FileResponse(item,media_type='application/x-tar',filename='adapter.tar')
        archive = Path(directory) / 'adapter.tar'
        if archive.exists():
            return FileResponse(archive, media_type='application/x-tar', filename='adapter.tar')
        return Response(archive_adapter(directory), media_type="application/x-tar",
                        headers={"Content-Disposition": 'attachment; filename="adapter.tar"'})

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info", access_log=False)
