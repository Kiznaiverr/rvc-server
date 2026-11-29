import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from app.config import MAX_AUDIO_SECONDS, ensure_directories
from app.job_manager import get_job, get_job_output_path, submit_conversion
from app.model_manager import delete_model, get_import_job, list_models, start_import_from_url
from app.rvc_engine import rvc_engine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("rvc.api")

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
    return {
        "status": "ok",
        "device": "cpu",
        "cpu_count": os.cpu_count(),
        "hubert_loaded": rvc_engine.hubert_model is not None,
        "rmvpe_loaded": rvc_engine.rmvpe_model is not None,
        "loaded_model": rvc_engine.current_model_name,
        "max_audio_seconds": MAX_AUDIO_SECONDS,
    }


@app.get("/api/models")
async def api_list_models():
    return {"models": list_models()}


@app.post("/api/models/import")
async def api_import_model(req: ImportModelRequest):
    try:
        job = start_import_from_url(req.url.strip(), req.name)
        return job
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/models/import/{job_id}")
async def api_import_status(job_id: str):
    job = get_import_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Import job not found")
    return job


@app.delete("/api/models/{name}")
async def api_delete_model(name: str):
    try:
        delete_model(name)
        return {"deleted": name}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/convert")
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


@app.get("/api/jobs/{job_id}")
async def api_job_status(job_id: str):
    job = get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.get("/api/jobs/{job_id}/audio")
async def api_job_audio(job_id: str):
    out_path = get_job_output_path(job_id)
    if not out_path:
        raise HTTPException(status_code=404, detail="Output audio not ready or expired")
    return FileResponse(
        path=str(out_path),
        media_type="audio/wav",
        filename=f"rvc_{job_id}.wav",
    )
