import gc
import logging
import os
import threading
from pathlib import Path
from typing import Optional
import faiss
import soundfile as sf
import torch
import torch.nn as nn
from transformers import HubertModel

from app.config import CPU_THREADS, MAX_AUDIO_SECONDS
from app.rvc_engine.assets_manager import ensure_hubert_assets, ensure_rmvpe_asset
from app.rvc_engine.pipeline import VCPipeline, load_audio_ffmpeg
from app.rvc_engine.rmvpe import RMVPE
from app.rvc_engine.synthesizers import (
    SynthesizerTrnMs256NSFsid,
    SynthesizerTrnMs256NSFsid_nono,
    SynthesizerTrnMs768NSFsid,
    SynthesizerTrnMs768NSFsid_nono,
)

logger = logging.getLogger("rvc.engine")


class HubertModelWithFinalProj(HubertModel):
    def __init__(self, config):
        super().__init__(config)
        self.final_proj = nn.Linear(config.hidden_size, config.classifier_proj_size)


class RVCEngine:
    def __init__(self):
        self._lock = threading.Lock()
        self.device = "cpu"
        if CPU_THREADS > 0:
            torch.set_num_threads(CPU_THREADS)
        else:
            cores = os.cpu_count() or 2
            torch.set_num_threads(cores)

        self.hubert_model: Optional[HubertModelWithFinalProj] = None
        self.rmvpe_model: Optional[RMVPE] = None

        self.current_model_name: Optional[str] = None
        self.net_g = None
        self.tgt_sr: int = 40000
        self.if_f0: int = 1
        self.version: str = "v2"
        self.index: Optional[faiss.Index] = None
        self.big_npy: Optional[np.ndarray] = None  # type: ignore

    def _ensure_hubert(self):
        if self.hubert_model is None:
            hubert_dir = ensure_hubert_assets()
            logger.info("Loading ContentVec (HuBERT) into RAM...")
            model = HubertModelWithFinalProj.from_pretrained(str(hubert_dir))
            model.eval()
            self.hubert_model = model.to(self.device)
            logger.info("ContentVec loaded.")

    def _ensure_rmvpe(self):
        if self.rmvpe_model is None:
            rmvpe_path = ensure_rmvpe_asset()
            logger.info("Loading RMVPE into RAM...")
            self.rmvpe_model = RMVPE(str(rmvpe_path), is_half=False, device=self.device)
            logger.info("RMVPE loaded.")

    def _unload_voice_model(self):
        if self.net_g is not None:
            del self.net_g
            self.net_g = None
        if self.index is not None:
            del self.index
            self.index = None
        if self.big_npy is not None:
            del self.big_npy
            self.big_npy = None
        self.current_model_name = None
        gc.collect()

    def unload_if_matches(self, model_name: str):
        with self._lock:
            if self.current_model_name == model_name:
                self._unload_voice_model()

    def _load_voice_model(self, model_name: str, model_dir: Path):
        if self.current_model_name == model_name and self.net_g is not None:
            return

        self._unload_voice_model()

        pth_files = sorted(model_dir.glob("*.pth"))
        if not pth_files:
            raise FileNotFoundError(f"No .pth file found in {model_dir}")
        pth_path = pth_files[0]

        logger.info("Loading RVC model '%s' from %s ...", model_name, pth_path)
        cpt = torch.load(str(pth_path), map_location="cpu", weights_only=False)

        tgt_sr = cpt["config"][-1]
        cpt["config"][-3] = cpt["weight"]["emb_g.weight"].shape[0]
        if_f0 = cpt.get("f0", 1)
        version = cpt.get("version", "v1")

        if version == "v1":
            net_g = SynthesizerTrnMs256NSFsid(*cpt["config"]) if if_f0 == 1 else SynthesizerTrnMs256NSFsid_nono(*cpt["config"])
        elif version == "v2":
            net_g = SynthesizerTrnMs768NSFsid(*cpt["config"]) if if_f0 == 1 else SynthesizerTrnMs768NSFsid_nono(*cpt["config"])
        else:
            raise ValueError(f"Unsupported RVC version: {version}")

        if hasattr(net_g, "enc_q"):
            del net_g.enc_q

        net_g.load_state_dict(cpt["weight"], strict=False)
        net_g.eval()
        net_g.to(self.device)
        net_g.remove_weight_norm()

        index_files = sorted(model_dir.glob("*.index"))
        index = None
        big_npy = None
        if index_files:
            index_path = index_files[0]
            try:
                index = faiss.read_index(str(index_path))
                big_npy = index.reconstruct_n(0, index.ntotal)
                logger.info("Loaded FAISS index %s (%d vectors)", index_path.name, index.ntotal)
            except Exception as exc:
                logger.warning("Failed to load index %s: %s", index_path, exc)
                index = None
                big_npy = None

        self.net_g = net_g
        self.tgt_sr = tgt_sr
        self.if_f0 = if_f0
        self.version = version
        self.index = index
        self.big_npy = big_npy
        self.current_model_name = model_name
        del cpt
        gc.collect()
        logger.info("Model '%s' ready (sr=%d, version=%s, f0=%d).", model_name, tgt_sr, version, if_f0)

    def warmup(self):
        with self._lock:
            self._ensure_hubert()

    def convert(
        self,
        input_path: Path,
        output_path: Path,
        model_name: str,
        model_dir: Path,
        pitch: int = 0,
        f0_method: str = "rmvpe",
        index_rate: float = 0.75,
        protect: float = 0.33,
        rms_mix_rate: float = 0.25,
    ) -> dict:
        with self._lock:
            self._ensure_hubert()
            if f0_method == "rmvpe":
                self._ensure_rmvpe()
            self._load_voice_model(model_name, model_dir)

            audio = load_audio_ffmpeg(str(input_path), sr=16000)
            duration_sec = len(audio) / 16000.0
            if duration_sec == 0:
                raise ValueError("Input audio is empty or unreadable.")
            if duration_sec > MAX_AUDIO_SECONDS:
                raise ValueError(
                    f"Audio duration ({duration_sec:.1f}s) exceeds max allowed ({MAX_AUDIO_SECONDS}s)."
                )

            audio_max = abs(audio).max() / 0.95
            if audio_max > 1:
                audio /= audio_max

            pipeline = VCPipeline(tgt_sr=self.tgt_sr, device=self.device)
            audio_opt = pipeline.run(
                hubert_model=self.hubert_model,
                net_g=self.net_g,
                sid=0,
                audio=audio,
                f0_up_key=pitch,
                f0_method=f0_method,
                index=self.index,
                big_npy=self.big_npy,
                index_rate=index_rate if self.index is not None else 0.0,
                if_f0=self.if_f0,
                tgt_sr=self.tgt_sr,
                rms_mix_rate=rms_mix_rate,
                version=self.version,
                protect=protect,
                rmvpe_model=self.rmvpe_model,
            )

            output_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(output_path), audio_opt, self.tgt_sr, subtype="PCM_16")

            return {
                "input_duration_sec": round(duration_sec, 2),
                "output_sample_rate": self.tgt_sr,
                "version": self.version,
                "has_index": self.index is not None,
            }


rvc_engine = RVCEngine()
