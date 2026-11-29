import logging
import os
import secrets
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import psutil
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from app.config import API_KEY, MAX_AUDIO_SECONDS, ensure_directories
from app.job_manager import get_job, get_job_output_path, submit_conversion
from app.model_manager import delete_model, get_import_job, list_models, start_import_from_url
from app.rvc_engine import rvc_engine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("rvc.api")


class _HealthAccessFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        return "/api/health" not in msg


logging.getLogger("uvicorn.access").addFilter(_HealthAccessFilter())

STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_directories()
    threading.Thread(target=_background_warmup, daemon=True).start()
    yield


def _background_warmup():
    try:
        rvc_engine.warmup()
    except Exception as exc:
        logger.warning("Background warmup failed (will retry on first conversion): %s", exc)


app = FastAPI(title="RVC CPU Server", version="1.0.0", lifespan=lifespan)


def verify_api_key(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    api_key: Optional[str] = Query(default=None),
):
    if not API_KEY:
        return
    provided = x_api_key or api_key or ""
    if not secrets.compare_digest(provided, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


class ImportModelRequest(BaseModel):
    url: str
    name: Optional[str] = None


@app.get("/", response_class=HTMLResponse)
async def index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="UI not found")
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health():
    vm = psutil.virtual_memory()
    proc_rss = psutil.Process(os.getpid()).memory_info().rss
    return {
        "status": "ok",
        "device": "cpu",
        "cpu_count": os.cpu_count(),
        "cpu_percent": round(psutil.cpu_percent(interval=None), 1),
        "ram_used_mb": round(vm.used / (1024 * 1024)),
        "ram_total_mb": round(vm.total / (1024 * 1024)),
        "ram_percent": round(vm.percent, 1),
        "process_rss_mb": round(proc_rss / (1024 * 1024)),
        "hubert_loaded": rvc_engine.hubert_model is not None,
        "rmvpe_loaded": rvc_engine.rmvpe_model is not None,
        "loaded_model": rvc_engine.current_model_name,
        "max_audio_seconds": MAX_AUDIO_SECONDS,
        "auth_required": bool(API_KEY),
    }


@app.get("/api/models", dependencies=[Depends(verify_api_key)])
async def api_list_models():
    return {"models": list_models()}


@app.post("/api/models/import", dependencies=[Depends(verify_api_key)])
async def api_import_model(req: ImportModelRequest):
    try:
        job = start_import_from_url(req.url.strip(), req.name)
        return job
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/models/import/{job_id}", dependencies=[Depends(verify_api_key)])
async def api_import_status(job_id: str):
    job = get_import_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Import job not found")
    return job


@app.delete("/api/models/{name}", dependencies=[Depends(verify_api_key)])
async def api_delete_model(name: str):
    try:
        delete_model(name)
        return {"deleted": name}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/convert", dependencies=[Depends(verify_api_key)])
async def api_convert(
    audio: UploadFile = File(...),
    model_name: str = Form(...),
    pitch: int = Form(0),
    f0_method: Literal["rmvpe", "pm", "harvest", "dio"] = Form("rmvpe"),
    index_rate: float = Form(0.75),
    protect: float = Form(0.33),
    rms_mix_rate: float = Form(0.25),
):
    content = await audio.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")
    if len(content) > 25 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Audio file too large (max 25 MB).")

    pitch = max(-24, min(24, pitch))
    index_rate = max(0.0, min(1.0, index_rate))
    protect = max(0.0, min(0.5, protect))
    rms_mix_rate = max(0.0, min(1.0, rms_mix_rate))

    try:
        job = submit_conversion(
            input_bytes=content,
            original_filename=audio.filename or "audio.wav",
            model_name=model_name,
            pitch=pitch,
            f0_method=f0_method,
            index_rate=index_rate,
            protect=protect,
            rms_mix_rate=rms_mix_rate,
        )
        return job
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/jobs/{job_id}", dependencies=[Depends(verify_api_key)])
async def api_job_status(job_id: str):
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/api/jobs/{job_id}/audio", dependencies=[Depends(verify_api_key)])
async def api_job_audio(job_id: str):
    out_path = get_job_output_path(job_id)
    if not out_path:
        raise HTTPException(status_code=404, detail="Output audio not ready or expired")
    return FileResponse(
        path=str(out_path),
        media_type="audio/wav",
        filename=f"rvc_{job_id}.wav",
    )
