import os
from pathlib import Path

BASE_DATA_DIR = Path(os.getenv("DATA_DIR", "/data"))
MODELS_DIR = Path(os.getenv("MODELS_DIR", str(BASE_DATA_DIR / "models")))
ASSETS_DIR = Path(os.getenv("ASSETS_DIR", str(BASE_DATA_DIR / "assets")))
JOBS_DIR = Path(os.getenv("JOBS_DIR", str(BASE_DATA_DIR / "jobs")))

HUBERT_DIR = ASSETS_DIR / "hubert"
RMVPE_PATH = ASSETS_DIR / "rmvpe" / "rmvpe.pt"

HUBERT_REPO_ID = os.getenv("HUBERT_REPO_ID", "lengyue233/content-vec-best")
RMVPE_URL = os.getenv(
    "RMVPE_URL",
    "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt",
)

MAX_AUDIO_SECONDS = int(os.getenv("MAX_AUDIO_SECONDS", "30"))
JOB_TTL_SECONDS = int(os.getenv("JOB_TTL_SECONDS", "3600"))
CPU_THREADS = int(os.getenv("CPU_THREADS", "0"))
API_KEY = os.getenv("API_KEY", "").strip()


def ensure_directories() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    HUBERT_DIR.mkdir(parents=True, exist_ok=True)
    RMVPE_PATH.parent.mkdir(parents=True, exist_ok=True)
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
