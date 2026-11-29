import subprocess
from typing import Optional
import faiss
import numpy as np
import parselmouth
import pyworld
import torch
import torch.nn.functional as F
from scipy import signal

bh, ah = signal.butter(N=5, Wn=48, btype="high", fs=16000)


def load_audio_ffmpeg(file_path: str, sr: int = 16000) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-threads",
        "0",
        "-i",
        file_path,
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="ignore")
        raise RuntimeError(f"FFmpeg failed to decode audio: {err[-400:]}")
    audio = np.frombuffer(proc.stdout, np.float32).flatten()
    return audio


def change_rms(data1: np.ndarray, sr1: int, data2: np.ndarray, sr2: int, rate: float) -> np.ndarray:
    rms1 = librosa_rms(data1, frame_length=sr1 // 2 * 2, hop_length=sr1 // 2)
    rms2 = librosa_rms(data2, frame_length=sr2 // 2 * 2, hop_length=sr2 // 2)
    rms1 = F.interpolate(
        torch.from_numpy(rms1).float().unsqueeze(0),
        size=data2.shape[0],
        mode="linear",
        align_corners=False,
    ).squeeze()
    rms2 = F.interpolate(
        torch.from_numpy(rms2).float().unsqueeze(0),
        size=data2.shape[0],
        mode="linear",
        align_corners=False,
    ).squeeze()
    rms2 = torch.maximum(rms2, torch.zeros_like(rms2) + 1e-6)
    out = data2 * (torch.pow(rms1, 1 - rate) * torch.pow(rms2, rate - 1)).numpy()
    return out


def librosa_rms(y: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
    import librosa

    return librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)


class VCPipeline:
    def __init__(self, tgt_sr: int, device: str = "cpu"):
        self.x_pad = 1
        self.x_query = 6
        self.x_center = 38
        self.x_max = 41
        self.sr = 16000
        self.window = 160
        self.t_pad = self.sr * self.x_pad
        self.t_pad_tgt = tgt_sr * self.x_pad
        self.t_pad2 = self.t_pad * 2
        self.t_query = self.sr * self.x_query
        self.t_center = self.sr * self.x_center
        self.t_max = self.sr * self.x_max
        self.device = torch.device(device)

    def get_f0(
        self,
        x: np.ndarray,
        p_len: int,
        f0_up_key: int,
        f0_method: str,
        rmvpe_model=None,
    ):
        f0_min = 50
        f0_max = 1100
        f0_mel_min = 1127 * np.log(1 + f0_min / 700)
        f0_mel_max = 1127 * np.log(1 + f0_max / 700)

        if f0_method == "pm":
            time_step = self.window / self.sr * 1000
            f0 = (
                parselmouth.Sound(x, self.sr)
                .to_pitch_ac(
                    time_step=time_step / 1000,
                    voicing_threshold=0.6,
                    pitch_floor=f0_min,
                    pitch_ceiling=f0_max,
                )
                .selected_array["frequency"]
            )
            pad_size = (p_len - len(f0) + 1) // 2
            if pad_size > 0 or p_len - len(f0) - pad_size > 0:
                f0 = np.pad(f0, [[pad_size, p_len - len(f0) - pad_size]], mode="constant")
        elif f0_method == "harvest":
            f0, t = pyworld.harvest(
                x.astype(np.double),
                fs=self.sr,
                f0_ceil=f0_max,
                f0_floor=f0_min,
                frame_period=10,
            )
            f0 = pyworld.stonemask(x.astype(np.double), f0, t, self.sr)
            f0 = signal.medfilt(f0, 3)
        elif f0_method == "dio":
            f0, t = pyworld.dio(
                x.astype(np.double),
                fs=self.sr,
                f0_ceil=f0_max,
                f0_floor=f0_min,
                frame_period=10,
            )
            f0 = pyworld.stonemask(x.astype(np.double), f0, t, self.sr)
        elif f0_method == "rmvpe":
            if rmvpe_model is None:
                raise RuntimeError("RMVPE model is not loaded")
            f0 = rmvpe_model.infer_from_audio(x, thred=0.03)
        else:
            raise ValueError(f"Unsupported f0_method: {f0_method}")

        f0 *= pow(2, f0_up_key / 12)
        f0bak = f0.copy()
        f0_mel = 1127 * np.log(1 + f0 / 700)
        f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - f0_mel_min) * 254 / (f0_mel_max - f0_mel_min) + 1
        f0_mel[f0_mel <= 1] = 1
        f0_mel[f0_mel > 255] = 255
        f0_coarse = np.rint(f0_mel).astype(np.int32)
        return f0_coarse[:p_len], f0bak[:p_len]

    def _vc_segment(
        self,
        hubert_model,
        net_g,
        sid: int,
        audio: np.ndarray,
        pitch: Optional[torch.Tensor],
        pitchf: Optional[torch.Tensor],
        index: Optional[faiss.Index],
        big_npy: Optional[np.ndarray],
        index_rate: float,
        version: str,
        protect: float,
    ) -> np.ndarray:
        feats = torch.from_numpy(audio).float()
        if feats.dim() == 2:
            feats = feats.mean(-1)
        feats = feats.view(1, -1).to(self.device)

        with torch.no_grad():
            outputs = hubert_model(feats, output_hidden_states=True)
            if version == "v1":
                feats = hubert_model.final_proj(outputs.hidden_states[9])
            else:
                feats = outputs.last_hidden_state

        if protect < 0.5 and pitch is not None and pitchf is not None:
            feats0 = feats.clone()

        if index is not None and big_npy is not None and index_rate > 0:
            npy = feats[0].cpu().numpy().astype("float32")
            score, ix = index.search(npy, k=8)
            weight = np.square(1 / (score + 1e-8))
            weight /= weight.sum(axis=1, keepdims=True)
            npy = np.sum(big_npy[ix] * np.expand_dims(weight, axis=2), axis=1)
            feats = torch.from_numpy(npy).unsqueeze(0).to(self.device) * index_rate + feats * (1 - index_rate)

        feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)

        if protect < 0.5 and pitch is not None and pitchf is not None:
            feats0 = F.interpolate(feats0.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)

        p_len = audio.shape[0] // self.window
        if feats.shape[1] < p_len:
            p_len = feats.shape[1]
            if pitch is not None and pitchf is not None:
                pitch = pitch[:, :p_len]
                pitchf = pitchf[:, :p_len]

        if protect < 0.5 and pitch is not None and pitchf is not None:
            pitchff = pitchf.clone()
            pitchff[pitchf > 0] = 1
            pitchff[pitchf < 1] = protect
            pitchff = pitchff.unsqueeze(-1)
            feats = feats * pitchff + feats0 * (1 - pitchff)
            feats = feats.to(feats0.dtype)

        p_len_tensor = torch.tensor([p_len], device=self.device, dtype=torch.long)
        sid_tensor = torch.tensor([sid], device=self.device, dtype=torch.long)

        with torch.no_grad():
            if pitch is not None and pitchf is not None:
                audio1 = (
                    net_g.infer(feats, p_len_tensor, pitch, pitchf, sid_tensor)[0][0, 0]
                    .data.cpu()
                    .float()
                    .numpy()
                )
            else:
                audio1 = (
                    net_g.infer(feats, p_len_tensor, sid=sid_tensor)[0][0, 0]
                    .data.cpu()
                    .float()
                    .numpy()
                )
        return audio1

    def run(
        self,
        hubert_model,
        net_g,
        sid: int,
        audio: np.ndarray,
        f0_up_key: int,
        f0_method: str,
        index: Optional[faiss.Index],
        big_npy: Optional[np.ndarray],
        index_rate: float,
        if_f0: int,
        tgt_sr: int,
        rms_mix_rate: float,
        version: str,
        protect: float,
        rmvpe_model=None,
    ) -> np.ndarray:
        audio = signal.filtfilt(bh, ah, audio)
        audio_pad = np.pad(audio, (self.window // 2, self.window // 2), mode="reflect")

        opt_ts = []
        if audio_pad.shape[0] > self.t_max:
            audio_sum = np.zeros_like(audio)
            for i in range(self.window):
                audio_sum += audio_pad[i : i - self.window]
            for t in range(self.t_center, audio.shape[0], self.t_center):
                opt_ts.append(
                    t
                    - self.t_query
                    + np.where(
                        np.abs(audio_sum[t - self.t_query : t + self.t_query])
                        == np.abs(audio_sum[t - self.t_query : t + self.t_query]).min()
                    )[0][0]
                )

        s = 0
        audio_opt = []
        t = None
        audio_pad = np.pad(audio, (self.t_pad, self.t_pad), mode="reflect")
        p_len = audio_pad.shape[0] // self.window

        pitch, pitchf = None, None
        if if_f0 == 1:
            pitch_np, pitchf_np = self.get_f0(audio_pad, p_len, f0_up_key, f0_method, rmvpe_model=rmvpe_model)
            pitch_np = pitch_np[:p_len]
            pitchf_np = pitchf_np[:p_len]
            pitch = torch.tensor(pitch_np, device=self.device, dtype=torch.long).unsqueeze(0)
            pitchf = torch.tensor(pitchf_np, device=self.device, dtype=torch.float32).unsqueeze(0)

        for t in opt_ts:
            t = t // self.window * self.window
            seg_audio = audio_pad[s : t + self.t_pad2 + self.window]
            seg_pitch = pitch[:, s // self.window : (t + self.t_pad2) // self.window] if pitch is not None else None
            seg_pitchf = pitchf[:, s // self.window : (t + self.t_pad2) // self.window] if pitchf is not None else None
            out_seg = self._vc_segment(
                hubert_model, net_g, sid, seg_audio, seg_pitch, seg_pitchf, index, big_npy, index_rate, version, protect
            )
            audio_opt.append(out_seg[self.t_pad_tgt : -self.t_pad_tgt])
            s = t

        seg_audio = audio_pad[t:] if t is not None else audio_pad
        seg_pitch = pitch[:, t // self.window :] if (t is not None and pitch is not None) else pitch
        seg_pitchf = pitchf[:, t // self.window :] if (t is not None and pitchf is not None) else pitchf
        out_seg = self._vc_segment(
            hubert_model, net_g, sid, seg_audio, seg_pitch, seg_pitchf, index, big_npy, index_rate, version, protect
        )
        audio_opt.append(out_seg[self.t_pad_tgt : -self.t_pad_tgt])

        audio_out = np.concatenate(audio_opt)
        if rms_mix_rate < 1:
            audio_out = change_rms(audio, 16000, audio_out, tgt_sr, rms_mix_rate)

        audio_max = np.abs(audio_out).max() / 0.99
        if audio_max > 1:
            audio_out /= audio_max
        return (audio_out * 32767).astype(np.int16)
