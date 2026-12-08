"""
Core KO2VI CPU Realtime Engine (V3 — Zero-PyTorch / Zero-Transformers):
- ASR:
    + whisper_ko  : SungBeom/whisper-small-ko CT2 INT8 (~252 MB, fine-tuned AI Hub Korean, chính xác nhất)
    + sensevoice  : SenseVoiceSmall INT8 (sherpa-onnx, ~239 MB, siêu nhanh cho laptop yếu)
- VAD: Silero VAD ONNX qua sherpa-onnx (0.64 MB, không cần PyTorch!)
- MT :
    + nllb13b_v3  : NLLB-1.3B Pruned-19k chưng cất từ Hunyuan-MT-7B (CT2 INT8, ~1.14 GB, chất lượng cao nhất)
    + nllb600m_v2 : NLLB-600M Pruned-19k (CT2 INT8, ~381 MB, siêu nhẹ RAM)
"""
import glob
import os
import re
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import ctranslate2
import numpy as np
import sentencepiece as spm
import sherpa_onnx

from glossary_gaming import (
    GAMING_INITIAL_PROMPT,
    apply_post_mt,
    apply_pre_mt,
    is_non_speech,
)

TAG_RE = re.compile(r"<\|[^|]+\|>")
LANG_CODE_RE = re.compile(r"^[a-z]{3}_[A-Z][a-z]{3}$")
SPECIAL_TOKENS = {"<s>", "</s>", "<pad>", "<unk>", "<mask>"}

PRESET_SPECS: Dict[str, dict] = {
    "v3_pro": {
        "label": "🏆 V3-Pro: Whisper-KO + NLLB-1.3B v3 (Chính xác nhất — PC / Laptop cắm sạc)",
        "asr_backend": "whisper_ko",
        "mt_key": "nllb13b_v3",
    },
    "v3_balanced": {
        "label": "⚡ V3-Balanced: SenseVoice + NLLB-1.3B v3 (Nhanh + Dịch mượt — R5 5000U)",
        "asr_backend": "sensevoice",
        "mt_key": "nllb13b_v3",
    },
    "v2_lite": {
        "label": "🪶 V2-Lite: SenseVoice + NLLB-600M v2 (Siêu nhẹ RAM < 1.5 GB)",
        "asr_backend": "sensevoice",
        "mt_key": "nllb600m_v2",
    },
}


def get_app_dir() -> str:
    """Trả về thư mục gốc chứa app (tương thích cả chạy Python thường lẫn PyInstaller .exe)."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def all_model_paths() -> Dict[str, str]:
    base = os.path.join(get_app_dir(), "models")
    return {
        "nllb600m_v2": os.path.join(base, "nllb600m-ko2vi-gaming-ct2-int8"),
        "nllb13b_v3": os.path.join(base, "nllb13b-v3-gaming-ct2-int8"),
        "sensevoice": os.path.join(base, "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"),
        "whisper_ko": os.path.join(base, "whisper-small-ko-ct2-int8"),
        "vad": os.path.join(base, "silero_vad.onnx"),
    }


def default_model_paths() -> Tuple[str, str, str]:
    p = all_model_paths()
    return p["nllb600m_v2"], p["sensevoice"], p["vad"]


def resample_to_16k(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    """Resample thuần NumPy (không cần scipy) tối ưu cho 48kHz / 44.1kHz -> 16kHz."""
    x = np.asarray(audio, dtype=np.float32)
    if orig_sr == 16000 or len(x) == 0:
        return x
    ratio = orig_sr / 16000.0
    if ratio > 1.05:
        k_size = max(3, int(round(ratio * 2)) | 1)
        t = np.arange(k_size, dtype=np.float32) - (k_size - 1) / 2.0
        cutoff = 0.45 / ratio
        kernel = np.sinc(2.0 * cutoff * t) * np.hanning(k_size)
        kernel = (kernel / np.sum(kernel)).astype(np.float32)
        x = np.convolve(x, kernel, mode="same")
    if orig_sr == 48000:
        return np.ascontiguousarray(x[::3], dtype=np.float32)
    n_out = max(1, int(round(len(x) * 16000.0 / orig_sr)))
    xp = np.linspace(0.0, 1.0, len(x), endpoint=False)
    xq = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(xq, xp, x).astype(np.float32)


class SmoothAutoGain:
    """
    AGC mượt theo thời gian (EMA chậm ~2-3 giây) tránh pumping/giật sóng ở từng khung 64ms
    gây lặp âm hoặc đánh lừa Silero VAD.
    """

    def __init__(self, target_rms: float = 0.08, max_gain: float = 4.0, alpha: float = 0.03):
        self.target_rms = target_rms
        self.max_gain = max_gain
        self.alpha = alpha
        self.gain = 1.0

    def process(self, audio: np.ndarray) -> np.ndarray:
        x = np.asarray(audio, dtype=np.float32)
        if len(x) == 0:
            return x
        rms = float(np.sqrt(np.mean(x * x)) + 1e-8)
        if rms > 0.004:  # Chỉ cập nhật gain khi thực sự có âm thanh (không bám theo im lặng)
            desired = min(self.max_gain, max(1.0, self.target_rms / rms))
            self.gain = (1.0 - self.alpha) * self.gain + self.alpha * desired
        if self.gain <= 1.02:
            return x
        return np.clip(x * self.gain, -1.0, 1.0).astype(np.float32)


def normalize_utterance(audio: np.ndarray, target_rms: float = 0.09, max_gain: float = 5.0) -> np.ndarray:
    """Chuẩn hóa âm lượng đồng đều trên TOÀN BỘ 1 câu sau khi VAD đã cắt xong (không làm méo VAD)."""
    x = np.asarray(audio, dtype=np.float32)
    if len(x) == 0:
        return x
    rms = float(np.sqrt(np.mean(x * x)) + 1e-8)
    if rms < 0.002 or rms >= target_rms:
        return x
    gain = min(max_gain, target_rms / rms)
    return np.clip(x * gain, -1.0, 1.0).astype(np.float32)


@dataclass
class TranslationResult:
    ko_raw: str
    ko_clean: str
    vi: str
    event: str
    asr_ms: float
    mt_ms: float


class SenseVoiceASR:
    def __init__(self, model_dir: str, num_threads: int = 4):
        onnx_files = glob.glob(os.path.join(model_dir, "*.onnx"))
        if not onnx_files:
            raise FileNotFoundError(f"Không tìm thấy file .onnx trong {model_dir}")
        tokens = os.path.join(model_dir, "tokens.txt")
        self.rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=onnx_files[0],
            tokens=tokens,
            language="ko",
            use_itn=True,
            num_threads=num_threads,
        )

    def transcribe(self, audio_16k: np.ndarray) -> Tuple[str, str, float]:
        t0 = time.perf_counter()
        st = self.rec.create_stream()
        st.accept_waveform(16000, np.asarray(audio_16k, dtype=np.float32))
        self.rec.decode_stream(st)
        raw_t = (st.result.text or "").strip()
        ev = getattr(st.result, "event", "") or ",".join(TAG_RE.findall(raw_t))
        clean_t = TAG_RE.sub("", raw_t).strip()
        return clean_t, ev, (time.perf_counter() - t0) * 1000.0


class FasterWhisperASR:
    """SungBeom/whisper-small-ko CT2 INT8 (~252 MB) — chính xác vượt trội cho tiếng Hàn vlog/game."""

    def __init__(self, model_dir_or_size: str = "small", num_threads: int = 4, beam_size: int = 1):
        from faster_whisper import WhisperModel

        self.beam_size = beam_size
        local_only = os.path.isdir(model_dir_or_size)
        self.mdl = WhisperModel(
            model_dir_or_size,
            device="cpu",
            compute_type="int8",
            cpu_threads=num_threads,
            local_files_only=local_only,
        )

    def transcribe(self, audio_16k: np.ndarray) -> Tuple[str, str, float]:
        t0 = time.perf_counter()
        segs, _ = self.mdl.transcribe(
            np.asarray(audio_16k, dtype=np.float32),
            language="ko",
            task="transcribe",
            beam_size=self.beam_size,
            temperature=0.0,
            condition_on_previous_text=False,
            without_timestamps=True,
            vad_filter=False,
            no_repeat_ngram_size=4,
            initial_prompt=GAMING_INITIAL_PROMPT,
        )
        seg_list = list(segs)
        ns = float(np.mean([s.no_speech_prob for s in seg_list])) if seg_list else 1.0
        if ns > 0.78:
            return "", "<|NoSpeech|>", (time.perf_counter() - t0) * 1000.0
        text = " ".join(s.text.strip() for s in seg_list).strip()
        return text, "<|Speech|>", (time.perf_counter() - t0) * 1000.0


class NllbCT2Translator:
    """NLLB Pruned-19k (600M hoặc 1.3B) CTranslate2 INT8 dùng trực tiếp SentencePiece (không cần transformers)."""

    def __init__(self, ct2_dir: str, num_threads: int = 4, beam_size: int = 1):
        if not os.path.exists(os.path.join(ct2_dir, "model.bin")):
            raise FileNotFoundError(f"Không tìm thấy model.bin trong {ct2_dir}")
        sp_file = os.path.join(ct2_dir, "sentencepiece.bpe.model")
        if not os.path.exists(sp_file):
            raise FileNotFoundError(f"Không tìm thấy sentencepiece.bpe.model trong {ct2_dir}")

        self.beam_size = beam_size
        self.tr = ctranslate2.Translator(
            ct2_dir, device="cpu", intra_threads=num_threads, inter_threads=1
        )
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(sp_file)

    def translate(self, ko_text: str) -> Tuple[str, float]:
        t = (ko_text or "").strip()
        if not t:
            return "", 0.0
        t0 = time.perf_counter()
        pieces = self.sp.encode(t, out_type=str)[:158]
        src_toks = ["kor_Hang"] + pieces + ["</s>"]
        res = self.tr.translate_batch(
            [src_toks],
            target_prefix=[["vie_Latn"]],
            beam_size=self.beam_size,
            max_decoding_length=180,
            no_repeat_ngram_size=4,
        )
        hyp = res[0].hypotheses[0]
        clean_pieces = [
            tok for tok in hyp
            if tok not in SPECIAL_TOKENS and not LANG_CODE_RE.match(tok)
        ]
        vi = self.sp.decode(clean_pieces).strip()
        return vi, (time.perf_counter() - t0) * 1000.0


class SileroOnnxVAD:
    """Silero VAD thuần ONNX qua sherpa-onnx (0.64 MB, không cần PyTorch)."""

    def __init__(
        self,
        vad_model_path: str,
        threshold: float = 0.28,
        min_silence_s: float = 0.45,
        min_speech_s: float = 0.20,
        max_speech_s: float = 8.0,
    ):
        if not os.path.exists(vad_model_path):
            raise FileNotFoundError(f"Không tìm thấy {vad_model_path}")
        cfg = sherpa_onnx.VadModelConfig()
        cfg.silero_vad.model = vad_model_path
        cfg.silero_vad.threshold = float(threshold)
        cfg.silero_vad.min_silence_duration = float(min_silence_s)
        cfg.silero_vad.min_speech_duration = float(min_speech_s)
        cfg.silero_vad.max_speech_duration = float(max_speech_s)
        cfg.silero_vad.window_size = 512
        cfg.sample_rate = 16000
        cfg.num_threads = 1
        self.vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=30.0)

    def push_512(self, frame_512: np.ndarray) -> List[np.ndarray]:
        self.vad.accept_waveform(np.asarray(frame_512, dtype=np.float32))
        out: List[np.ndarray] = []
        while not self.vad.empty():
            out.append(np.asarray(self.vad.front.samples, dtype=np.float32))
            self.vad.pop()
        return out

    def flush(self) -> List[np.ndarray]:
        self.vad.flush()
        out: List[np.ndarray] = []
        while not self.vad.empty():
            out.append(np.asarray(self.vad.front.samples, dtype=np.float32))
            self.vad.pop()
        return out


class Ko2ViRealtimeEngine:
    def __init__(
        self,
        preset: str = "v3_pro",
        mt_dir: Optional[str] = None,
        asr_backend: Optional[str] = None,
        sensevoice_dir: Optional[str] = None,
        whisper_dir: Optional[str] = None,
        vad_model_path: Optional[str] = None,
        num_threads: Optional[int] = None,
        mt_beam: int = 1,
    ):
        spec = PRESET_SPECS.get(preset, PRESET_SPECS["v3_pro"])
        paths = all_model_paths()
        self.preset = preset
        self.asr_backend = asr_backend or spec["asr_backend"]
        self.mt_dir = mt_dir or paths[spec["mt_key"]]
        self.sensevoice_dir = sensevoice_dir or paths["sensevoice"]
        self.whisper_dir = whisper_dir or paths["whisper_ko"]
        self.vad_model_path = vad_model_path or paths["vad"]
        self.num_threads = num_threads or min(4, os.cpu_count() or 4)

        if self.asr_backend == "sensevoice":
            self.asr = SenseVoiceASR(self.sensevoice_dir, num_threads=self.num_threads)
        else:
            self.asr = FasterWhisperASR(
                model_dir_or_size=self.whisper_dir, num_threads=self.num_threads, beam_size=1
            )
        self.mt = NllbCT2Translator(
            self.mt_dir, num_threads=self.num_threads, beam_size=mt_beam
        )

    def set_beam(self, beam: int):
        self.mt.beam_size = max(1, int(beam))

    def process_chunk(self, audio_16k: np.ndarray) -> TranslationResult:
        # Chuẩn hóa âm lượng đồng đều trên toàn câu sau VAD (không gây pumping 64ms!)
        norm_audio = normalize_utterance(audio_16k)
        ko_raw, event, asr_ms = self.asr.transcribe(norm_audio)
        if is_non_speech(event, ko_raw):
            return TranslationResult(ko_raw, "", "", event, asr_ms, 0.0)
        ko_clean = apply_pre_mt(ko_raw)
        if not ko_clean or is_non_speech(event, ko_clean):
            return TranslationResult(ko_raw, "", "", event, asr_ms, 0.0)
        vi_raw, mt_ms = self.mt.translate(ko_clean)
        vi = apply_post_mt(vi_raw)
        return TranslationResult(ko_raw, ko_clean, vi, event, asr_ms, mt_ms)


def split_vad_sov(
    audio_16k: np.ndarray,
    vad_model_path: Optional[str] = None,
    threshold: float = 0.28,
    min_silence_ms: int = 450,
    min_speech_ms: int = 200,
    max_speech_s: float = 8.0,
) -> List[Tuple[float, float, np.ndarray]]:
    """Tách đoạn thoại bằng Silero VAD ONNX + gom đoạn ngắn chống cắt cụt câu SOV tiếng Hàn."""
    vp = vad_model_path or all_model_paths()["vad"]
    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = vp
    cfg.silero_vad.threshold = threshold
    cfg.silero_vad.min_silence_duration = min_silence_ms / 1000.0
    cfg.silero_vad.min_speech_duration = min_speech_ms / 1000.0
    cfg.silero_vad.max_speech_duration = max_speech_s
    cfg.silero_vad.window_size = 512
    cfg.sample_rate = 16000
    cfg.num_threads = 1
    vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=60.0)

    x = np.asarray(audio_16k, dtype=np.float32)
    raw_spans: List[dict] = []
    for i in range(0, len(x), 512):
        frame = x[i : i + 512]
        if len(frame) < 512:
            frame = np.pad(frame, (0, 512 - len(frame)))
        vad.accept_waveform(frame)
        while not vad.empty():
            s = vad.front
            raw_spans.append({"start": int(s.start), "end": int(s.start) + len(s.samples)})
            vad.pop()
    vad.flush()
    while not vad.empty():
        s = vad.front
        raw_spans.append({"start": int(s.start), "end": int(s.start) + len(s.samples)})
        vad.pop()

    if not raw_spans:
        return []
    merged = [dict(raw_spans[0])]
    for cur in raw_spans[1:]:
        prev = merged[-1]
        gap = (cur["start"] - prev["end"]) / 16000.0
        p_dur = (prev["end"] - prev["start"]) / 16000.0
        c_dur = (cur["end"] - cur["start"]) / 16000.0
        n_dur = (cur["end"] - prev["start"]) / 16000.0
        if gap <= 0.75 and (p_dur < 2.0 or c_dur < 2.0) and n_dur <= 10.5:
            prev["end"] = cur["end"]
        else:
            merged.append(dict(cur))
    return [
        (
            max(0, t["start"]) / 16000.0,
            min(len(x), t["end"]) / 16000.0,
            x[max(0, t["start"]) : min(len(x), t["end"])],
        )
        for t in merged
    ]
