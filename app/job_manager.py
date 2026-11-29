import logging
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Optional

from app.config import JOBS_DIR, JOB_TTL_SECONDS
from app.model_manager import get_model_dir
from app.rvc_engine import rvc_engine

logger = logging.getLogger("rvc.jobs")

_convert_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rvc-infer")
_jobs: Dict[str, dict] = {}
_jobs_lock = threading.Lock()


def _update_job(job_id: str, **kwargs):
    with _jobs_lock:
        if job_id in _jobs:
            _jobs[job_id].update(kwargs)


def cleanup_expired_jobs():
    now = time.time()
    expired_ids = []
    with _jobs_lock:
        for job_id, job in list(_jobs.items()):
            if now - job["created_at"] > JOB_TTL_SECONDS:
                expired_ids.append(job_id)
                _jobs.pop(job_id, None)

    for job_id in expired_ids:
        shutil.rmtree(JOBS_DIR / job_id, ignore_errors=True)

    if JOBS_DIR.exists():
        for folder in JOBS_DIR.iterdir():
            if folder.is_dir() and (now - folder.stat().st_mtime > JOB_TTL_SECONDS):
                shutil.rmtree(folder, ignore_errors=True)


def _run_conversion(
    job_id: str,
    input_path: Path,
    output_path: Path,
    model_name: str,
    pitch: int,
    f0_method: str,
    index_rate: float,
    protect: float,
    rms_mix_rate: float,
):
    started = time.time()
    try:
        _update_job(job_id, status="processing", message="Running RVC inference on CPU...")
        model_dir = get_model_dir(model_name)
        result = rvc_engine.convert(
            input_path=input_path,
            output_path=output_path,
            model_name=model_name,
            model_dir=model_dir,
            pitch=pitch,
            f0_method=f0_method,
            index_rate=index_rate,
            protect=protect,
            rms_mix_rate=rms_mix_rate,
        )
        elapsed = round(time.time() - started, 2)
        _update_job(
            job_id,
            status="done",
            elapsed_sec=elapsed,
            message=f"Done in {elapsed}s",
            meta=result,
        )
    except Exception as exc:
        logger.exception("Conversion job %s failed", job_id)
        elapsed = round(time.time() - started, 2)
        _update_job(
            job_id,
            status="error",
            elapsed_sec=elapsed,
            error=str(exc),
            message=f"Failed: {exc}",
        )
    finally:
        cleanup_expired_jobs()


def submit_conversion(
    input_bytes: bytes,
    original_filename: str,
    model_name: str,
    pitch: int = 0,
    f0_method: str = "rmvpe",
    index_rate: float = 0.75,
    protect: float = 0.33,
    rms_mix_rate: float = 0.25,
) -> dict:
    # Validate model exists before queuing
    get_model_dir(model_name)

    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    ext = Path(original_filename or "input.wav").suffix or ".wav"
    input_path = job_dir / f"input{ext}"
    output_path = job_dir / "output.wav"
    input_path.write_bytes(input_bytes)

    job = {
        "job_id": job_id,
        "status": "queued",
        "model_name": model_name,
        "pitch": pitch,
        "f0_method": f0_method,
        "index_rate": index_rate,
        "protect": protect,
        "rms_mix_rate": rms_mix_rate,
        "elapsed_sec": None,
        "message": "Queued...",
        "error": None,
        "meta": None,
        "created_at": time.time(),
    }
    with _jobs_lock:
        _jobs[job_id] = job

    _convert_executor.submit(
        _run_conversion,
        job_id,
        input_path,
        output_path,
        model_name,
        pitch,
        f0_method,
        index_rate,
        protect,
        rms_mix_rate,
    )
    return dict(job)


def get_job(job_id: str) -> Optional[dict]:
    with _jobs_lock:
        job = _jobs.get(job_id)
        return dict(job) if job else None


def get_job_output_path(job_id: str) -> Optional[Path]:
    job = get_job(job_id)
    if not job or job["status"] != "done":
        return None
    out_path = JOBS_DIR / job_id / "output.wav"
    return out_path if out_path.exists() else None
