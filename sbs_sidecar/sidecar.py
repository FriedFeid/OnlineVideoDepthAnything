"""SBS sidecar: FastAPI job service wrapping the oVDA depth -> splat -> SBS pipeline.

Runs on 192.168.0.48 next to Strata (cuda:1 only, single concurrent depth job).
Auth: X-Sbs-Token header; token from SBS_SIDECAR_TOKEN env or SBS_TOKEN_FILE (0600).
"""
import os
import queue
import threading
import uuid

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse

import pipeline

TOKEN = os.environ.get("SBS_SIDECAR_TOKEN", "")
if not TOKEN:
    _tf = os.environ.get("SBS_TOKEN_FILE", "")
    if _tf and os.path.exists(_tf):
        with open(_tf) as f:
            TOKEN = f.read().strip()

app = FastAPI(title="sbs-sidecar")

JOBS = {}
_LOCK = threading.Lock()
_WQ = queue.Queue()


def check_token(x_sbs_token: str = Header(default="")):
    if not TOKEN or x_sbs_token != TOKEN:
        raise HTTPException(status_code=401, detail="bad token")


def worker_loop():
    while True:
        job_id = _WQ.get()
        job = JOBS.get(job_id)
        if job is None:
            _WQ.task_done()
            continue
        try:
            job["state"] = "running"

            def progress(stage, done, total, job=job):
                with _LOCK:
                    job["stage"] = stage
                    job["frames_done"] = done
                    job["frames_total"] = total
                    job["pct"] = round(100.0 * done / total, 1) if total else 0.0

            pipeline.run_job(job["dir"], job["params"], progress)
            job["state"] = "done"
            job["stage"] = "done"
            job["pct"] = 100.0
        except Exception as e:  # noqa: BLE001
            job["state"] = "error"
            job["error"] = f"{type(e).__name__}: {e}"
            import traceback
            traceback.print_exc()
        finally:
            _WQ.task_done()


@app.on_event("startup")
def _startup():
    t = threading.Thread(target=worker_loop, daemon=True)
    t.start()


@app.get("/health")
def health():
    with _LOCK:
        running = sum(1 for j in JOBS.values() if j["state"] == "running")
    return {"ok": True, "device": pipeline.DEVICE, "queued": _WQ.qsize(),
            "running": running}


@app.post("/convert")
async def convert(file: UploadFile = File(...), input_size: int = Form(518),
                  max_disp: float = Form(20), invert: int = Form(0),
                  _t: str = Depends(check_token)):
    job_id = uuid.uuid4().hex[:12]
    jobdir = os.path.join(pipeline.JOB_ROOT, job_id)
    os.makedirs(jobdir, exist_ok=True)
    dest = os.path.join(jobdir, "input.mp4")
    with open(dest, "wb") as f:
        while True:
            chunk = await file.read(1 << 22)
            if not chunk:
                break
            f.write(chunk)
    with _LOCK:
        JOBS[job_id] = {"state": "queued", "stage": "queued", "pct": 0.0,
                        "frames_done": 0, "frames_total": 0, "error": None,
                        "dir": jobdir,
                        "params": {"input_size": input_size, "max_disp": max_disp,
                                   "invert": invert}}
    _WQ.put(job_id)
    return {"job_id": job_id}


@app.get("/job/{job_id}")
def job_status(job_id: str, _t: str = Depends(check_token)):
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="no such job")
    with _LOCK:
        return {k: job[k] for k in
                ("state", "stage", "pct", "frames_done", "frames_total", "error")}


@app.get("/job/{job_id}/result")
def job_result(job_id: str, _t: str = Depends(check_token)):
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="no such job")
    if job["state"] != "done":
        raise HTTPException(status_code=409, detail=f"state={job['state']}")
    return FileResponse(os.path.join(job["dir"], "result.mp4"),
                        media_type="video/mp4", filename="sbs3d.mp4")


@app.post("/preview")
def preview(file: UploadFile = File(...), depths: str = Form(""),
            invert: int = Form(0), input_size: int = Form(518),
            quality: int = Form(78), _t: str = Depends(check_token)):
    """SBS preview of ONE frame across many stereo depths — the room's
    live depth-test. `depths` = comma-separated semantic values (the
    1920-width-reference unit the slider uses; at most 24), each scaled
    against the frame's own width inside pipeline.preview_frame.

    Sync (threadpool): one frame of GPU work, safe beside a queued
    conversion job — the model is inference-read-only and each caller
    carries its own stream cache; preview tensors are a single frame, far
    inside the VRAM headroom Strata's reservation leaves. Failures surface
    as 500 with a detail message rather than a bare body-less 500.
    """
    import base64
    import tempfile
    data = file.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="empty frame")
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        f.write(data)
        tmp = f.name
    try:
        sems = [float(x) for x in depths.split(",") if x.strip()][:24]
        if not sems:
            raise HTTPException(status_code=400, detail="depths required")
        images, W, H = pipeline.preview_frame(
            tmp, sems, bool(invert), input_size=input_size,
            quality=quality)
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001 — surface, don't 500 bare
        raise HTTPException(status_code=500,
                            detail=f"{type(e).__name__}: {e}") from e
    finally:
        os.unlink(tmp)
    return {"width": W, "height": H,
            "images": [{"depth": px,
                        "jpeg": base64.b64encode(b).decode()}
                       for px, b in images]}
