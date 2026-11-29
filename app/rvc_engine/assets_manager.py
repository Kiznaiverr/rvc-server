import logging
from pathlib import Path
import httpx
from huggingface_hub import snapshot_download

from app.config import HUBERT_DIR, HUBERT_REPO_ID, RMVPE_PATH, RMVPE_URL

logger = logging.getLogger("rvc.assets")


def ensure_hubert_assets() -> Path:
    model_file = HUBERT_DIR / "model.safetensors"
    bin_file = HUBERT_DIR / "pytorch_model.bin"
    config_file = HUBERT_DIR / "config.json"

    if config_file.exists() and (model_file.exists() or bin_file.exists()):
        return HUBERT_DIR

    logger.info("Downloading ContentVec (HuBERT) from %s ...", HUBERT_REPO_ID)
    HUBERT_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=HUBERT_REPO_ID,
        local_dir=str(HUBERT_DIR),
        allow_patterns=["config.json", "*.safetensors", "*.bin", "preprocessor_config.json"],
    )
    logger.info("ContentVec assets ready at %s", HUBERT_DIR)
    return HUBERT_DIR


def ensure_rmvpe_asset() -> Path:
    if RMVPE_PATH.exists() and RMVPE_PATH.stat().st_size > 1_000_000:
        return RMVPE_PATH

    logger.info("Downloading RMVPE weights from %s ...", RMVPE_URL)
    RMVPE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = RMVPE_PATH.with_suffix(".pt.tmp")
    with httpx.Client(follow_redirects=True, timeout=300.0) as client:
        with client.stream("GET", RMVPE_URL) as response:
            response.raise_for_status()
            with open(tmp_path, "wb") as f:
                for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                    f.write(chunk)
    tmp_path.replace(RMVPE_PATH)
    logger.info("RMVPE weights ready at %s", RMVPE_PATH)
    return RMVPE_PATH
