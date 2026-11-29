import json
import logging
import re
import shutil
import threading
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import unquote, urlparse

import httpx

from app.config import MODELS_DIR
from app.rvc_engine import rvc_engine

logger = logging.getLogger("rvc.models")

_import_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="model-import")
_import_jobs: Dict[str, dict] = {}
_import_lock = threading.Lock()


def sanitize_model_name(raw_name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", raw_name.strip()).strip("-_")
    return cleaned or f"model-{uuid.uuid4().hex[:6]}"


def _infer_name_from_url(url: str, content_disposition: Optional[str] = None) -> str:
    if content_disposition:
        match = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";\r\n]+)"?', content_disposition, re.I)
        if match:
            filename = unquote(match.group(1))
            stem = Path(filename).stem
            if stem:
                return sanitize_model_name(stem)
    parsed = urlparse(url)
    stem = Path(unquote(parsed.path)).stem
    return sanitize_model_name(stem)


def list_models() -> List[dict]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    models = []
    for entry in sorted(MODELS_DIR.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir():
            continue
        pth_files = list(entry.glob("*.pth"))
        if not pth_files:
            continue
        index_files = list(entry.glob("*.index"))
        meta_file = entry / "meta.json"
        meta = {}
        if meta_file.exists():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        pth_size_mb = round(pth_files[0].stat().st_size / (1024 * 1024), 2)
        index_size_mb = round(index_files[0].stat().st_size / (1024 * 1024), 2) if index_files else 0.0
        models.append(
            {
                "name": entry.name,
                "has_index": len(index_files) > 0,
                "pth_file": pth_files[0].name,
                "index_file": index_files[0].name if index_files else None,
                "pth_size_mb": pth_size_mb,
                "index_size_mb": index_size_mb,
                "source_url": meta.get("source_url"),
                "created_at": meta.get("created_at"),
                "loaded": rvc_engine.current_model_name == entry.name,
            }
        )
    return models


def get_model_dir(name: str) -> Path:
    safe_name = sanitize_model_name(name)
    model_dir = MODELS_DIR / safe_name
    if not model_dir.exists() or not list(model_dir.glob("*.pth")):
        raise FileNotFoundError(f"Model '{name}' not found.")
    return model_dir


def delete_model(name: str) -> None:
    safe_name = sanitize_model_name(name)
    model_dir = MODELS_DIR / safe_name
    if not model_dir.exists():
        raise FileNotFoundError(f"Model '{name}' not found.")
    rvc_engine.unload_if_matches(safe_name)
    shutil.rmtree(model_dir)


def _update_import_job(job_id: str, **kwargs):
    with _import_lock:
        if job_id in _import_jobs:
            _import_jobs[job_id].update(kwargs)


def _run_import_job(job_id: str, url: str, requested_name: Optional[str]):
    tmp_dir = MODELS_DIR / f"_tmp_{job_id}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    target_dir: Optional[Path] = None

    try:
        _update_import_job(job_id, status="downloading", progress=0, message="Connecting to URL...")

        with httpx.Client(follow_redirects=True, timeout=600.0) as client:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("Content-Length", "0") or 0)
                cd = resp.headers.get("Content-Disposition")
                model_name = sanitize_model_name(requested_name) if requested_name else _infer_name_from_url(url, cd)

                is_pth = url.split("?")[0].lower().endswith(".pth") or (cd and ".pth" in cd.lower() and ".zip" not in cd.lower())
                download_path = tmp_dir / ("model.pth" if is_pth else "archive.zip")

                downloaded = 0
                with open(download_path, "wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 512):
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total > 0:
                            pct = min(95, int(downloaded * 90 / total))
                            _update_import_job(
                                job_id,
                                progress=pct,
                                message=f"Downloading ({downloaded / (1024*1024):.1f} / {total / (1024*1024):.1f} MB)...",
                            )
                        else:
                            _update_import_job(
                                job_id,
                                message=f"Downloading ({downloaded / (1024*1024):.1f} MB)...",
                            )

        target_dir = MODELS_DIR / model_name
        if target_dir.exists():
            rvc_engine.unload_if_matches(model_name)
            shutil.rmtree(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        if download_path.name == "model.pth":
            _update_import_job(job_id, status="extracting", progress=95, message="Saving model...")
            shutil.move(str(download_path), str(target_dir / f"{model_name}.pth"))
        else:
            _update_import_job(job_id, status="extracting", progress=92, message="Extracting zip archive...")
            with zipfile.ZipFile(download_path, "r") as zf:
                pth_candidates = []
                index_candidates = []
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    norm = info.filename.replace("\\", "/")
                    if "__MACOSX" in norm or norm.startswith("/"):
                        continue
                    lower = norm.lower()
                    if lower.endswith(".pth"):
                        pth_candidates.append(info)
                    elif lower.endswith(".index"):
                        index_candidates.append(info)

                if not pth_candidates:
                    raise ValueError("No .pth model file found inside the zip archive.")

                # Prefer non-training checkpoint (avoid G_*.pth / D_*.pth if a clean inference .pth exists)
                infer_pths = [
                    i for i in pth_candidates
                    if not Path(i.filename).name.startswith(("G_", "D_"))
                ]
                chosen_pth = infer_pths[0] if infer_pths else pth_candidates[0]

                with zf.open(chosen_pth) as src, open(target_dir / Path(chosen_pth.filename).name, "wb") as dst:
                    shutil.copyfileobj(src, dst)

                if index_candidates:
                    added_idx = [i for i in index_candidates if "added" in Path(i.filename).name.lower()]
                    chosen_idx = added_idx[0] if added_idx else index_candidates[0]
                    with zf.open(chosen_idx) as src, open(target_dir / Path(chosen_idx.filename).name, "wb") as dst:
                        shutil.copyfileobj(src, dst)

        meta = {
            "name": model_name,
            "source_url": url,
            "created_at": int(time.time()),
        }
        (target_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        _update_import_job(
            job_id,
            status="ready",
            progress=100,
            model_name=model_name,
            message=f"Model '{model_name}' imported successfully.",
        )
    except Exception as exc:
        logger.exception("Import job %s failed", job_id)
        if target_dir and target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        _update_import_job(job_id, status="error", error=str(exc), message=f"Import failed: {exc}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def start_import_from_url(url: str, name: Optional[str] = None) -> dict:
    if not url.startswith(("http://", "https://")):
        raise ValueError("URL must start with http:// or https://")

    job_id = uuid.uuid4().hex[:12]
    job = {
        "job_id": job_id,
        "status": "queued",
        "progress": 0,
        "model_name": sanitize_model_name(name) if name else None,
        "message": "Queued for download...",
        "error": None,
        "created_at": int(time.time()),
    }
    with _import_lock:
        _import_jobs[job_id] = job
    _import_executor.submit(_run_import_job, job_id, url, name)
    return dict(job)


def get_import_job(job_id: str) -> Optional[dict]:
    with _import_lock:
        job = _import_jobs.get(job_id)
        return dict(job) if job else None
