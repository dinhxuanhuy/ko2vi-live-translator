"""
Core PP1 CPU Realtime Engine — Zero-PyTorch / Zero-Transformers (siêu nhẹ cho đóng gói .exe):
- ASR: SenseVoiceSmall INT8 (sherpa-onnx, non-autoregressive, RTF CPU ~0.05-0.07)
- VAD: Silero VAD ONNX qua sherpa-onnx (0.64 MB, không cần PyTorch!)
- MT : NLLB-600M Pruned-19k + Fine-tuned Gaming (CTranslate2 INT8 + SentencePiece, không cần transformers!)
"""
import glob
import os
import re
import sys
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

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


def get_app_dir() -> str:
    """Trả về thư mục gốc chứa app (tương thích cả chạy Python thường lẫn PyInstaller .exe)."""
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def default_model_paths() -> Tuple[str, str, str]:
    base = os.path.join(get_app_dir(), "models")
    mt_dir = os.path.join(base, "nllb600m-ko2vi-gaming-ct2-int8")
    sv_dir = os.path.join(base, "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17")
    vad_path = os.path.join(base, "silero_vad.onnx")
    return mt_dir, sv_dir, vad_path


def resample_to_16k(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    """Resample thuần NumPy (không cần scipy) tối ưu cho 48kHz / 44.1kHz -> 16kHz."""
    x = np.asarray(audio, dtype=np.float32)
    if orig_sr == 16000 or len(x) == 0:
        return x
    # Lọc thông thấp nhẹ chống aliasing trước khi decimate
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
    """Tùy chọn nâng cao (cần cài thêm faster-whisper nếu dùng CPU 8+ nhân)."""

    def __init__(self, model_size: str = "small", num_threads: int = 4, beam_size: int = 1):
        from faster_whisper import WhisperModel

        self.beam_size = beam_size
        self.mdl = WhisperModel(
            model_size, device="cpu", compute_type="int8", cpu_threads=num_threads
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
        if ns > 0.75:
            return "", "<|NoSpeech|>", (time.perf_counter() - t0) * 1000.0
        text = " ".join(s.text.strip() for s in seg_list).strip()
        return text, "<|Speech|>", (time.perf_counter() - t0) * 1000.0


class NllbCT2Translator:
    """NLLB-600M Pruned-19k CTranslate2 INT8 dùng trực tiếp SentencePiece (không cần transformers)."""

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


def soft_auto_gain(audio: np.ndarray, target_rms: float = 0.08, max_gain: float = 5.0) -> np.ndarray:
    """Khuếch đại nhẹ khi âm lượng loa Windows để nhỏ (20-40%), không khuếch đại nhiễu nền tĩnh."""
    x = np.asarray(audio, dtype=np.float32)
    if len(x) == 0:
        return x
    rms = float(np.sqrt(np.mean(x * x)) + 1e-8)
    if rms < 0.002 or rms >= target_rms:
        return x
    gain = min(max_gain, target_rms / rms)
    return np.clip(x * gain, -1.0, 1.0).astype(np.float32)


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
        mt_dir: Optional[str] = None,
        asr_backend: str = "sensevoice",
        sensevoice_dir: Optional[str] = None,
        vad_model_path: Optional[str] = None,
        whisper_size: str = "small",
        num_threads: Optional[int] = None,
        mt_beam: int = 1,
    ):
        def_mt, def_sv, def_vad = default_model_paths()
        self.mt_dir = mt_dir or def_mt
        self.sensevoice_dir = sensevoice_dir or def_sv
        self.vad_model_path = vad_model_path or def_vad
        self.num_threads = num_threads or min(4, os.cpu_count() or 4)

        if asr_backend == "sensevoice":
            self.asr = SenseVoiceASR(self.sensevoice_dir, num_threads=self.num_threads)
        else:
            self.asr = FasterWhisperASR(
                model_size=whisper_size, num_threads=self.num_threads, beam_size=1
            )
        self.mt = NllbCT2Translator(
            self.mt_dir, num_threads=self.num_threads, beam_size=mt_beam
        )

    def set_beam(self, beam: int):
        self.mt.beam_size = max(1, int(beam))

    def process_chunk(self, audio_16k: np.ndarray) -> TranslationResult:
        ko_raw, event, asr_ms = self.asr.transcribe(audio_16k)
        if is_non_speech(event, ko_raw):
            return TranslationResult(ko_raw, "", "", event, asr_ms, 0.0)
        ko_clean = apply_pre_mt(ko_raw)
        if not ko_clean:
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
    _, _, def_vad = default_model_paths()
    vp = vad_model_path or def_vad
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
