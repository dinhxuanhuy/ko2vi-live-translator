"""
Core KO2VI CPU Realtime Engine (V4 / Model V5 — Zero-PyTorch / Zero-Transformers):
- ASR:
    + conformer_kr : NVIDIA Conformer-CTC-Medium Korean INT8 (~198 MB, 5.89% CER, CTC 1-bước, siêu nhanh & chuẩn nhất)
    + sensevoice   : SenseVoiceSmall INT8 (sherpa-onnx, ~239 MB, dự phòng đa ngôn ngữ Hàn/Anh/Trung)
    + whisper_ko   : SungBeom/whisper-small-ko CT2 INT8 (~252 MB, tùy chọn CLI)
- VAD: Silero VAD ONNX qua sherpa-onnx (0.64 MB, không cần PyTorch!)
- MT :
    + nllb13b_v5_turbo : NLLB-1.3B V5-Turbo (24L/12L, Mega-Corpus 243k chống overfit, CT2 INT8 ~836 MB, nhanh gấp 1.9x!)
    + nllb13b_v5_full  : NLLB-1.3B V5-Full  (24L/24L, Mega-Corpus 243k, CT2 INT8 ~1.14 GB, kỷ lục 24.44 BLEU / 46.69 chrF!)
    + nllb600m_v2      : NLLB-600M Pruned-19k (CT2 INT8, ~381 MB, siêu nhẹ RAM cho máy yếu)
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
    "v5_turbo": {
        "label": "⚡ V5-Turbo (Khuyên dùng): Conformer-KR + NLLB-1.3B v5-Turbo (Dịch liên tục siêu mượt — PC & Laptop)",
        "asr_backend": "conformer_kr",
        "mt_key": "nllb13b_v5_turbo",
    },
    "v5_pro": {
        "label": "🏆 V5-Pro: Conformer-KR + NLLB-1.3B v5-Full (Chính xác kỷ lục — PC / Laptop cắm sạc)",
        "asr_backend": "conformer_kr",
        "mt_key": "nllb13b_v5_full",
    },
    "v5_sensevoice": {
        "label": "🚀 V5-SenseVoice: SenseVoice + NLLB-1.3B v5-Turbo (Dự phòng đa ngôn ngữ Hàn/Anh)",
        "asr_backend": "sensevoice",
        "mt_key": "nllb13b_v5_turbo",
    },
    "v2_lite": {
        "label": "🪶 V2-Lite: SenseVoice + NLLB-600M v2 (Máy yếu / RAM < 1.5 GB)",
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
        "nllb13b_v5_turbo": os.path.join(base, "nllb13b-v5-turbo-ct2-int8"),
        "nllb13b_v5_full": os.path.join(base, "nllb13b-v5-full-ct2-int8"),
        "nllb13b_v3": os.path.join(base, "nllb13b-v3-gaming-ct2-int8"),
        "nllb600m_v2": os.path.join(base, "nllb600m-ko2vi-gaming-ct2-int8"),
        "conformer_kr": os.path.join(base, "conformer-ctc-medium-kr-int8"),
        "sensevoice": os.path.join(base, "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"),
        "whisper_ko": os.path.join(base, "whisper-small-ko-ct2-int8"),
        "vad": os.path.join(base, "silero_vad.onnx"),
    }


def default_model_paths() -> Tuple[str, str, str]:
    p = all_model_paths()
    return p["nllb13b_v5_turbo"], p["conformer_kr"], p["vad"]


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
        if rms > 0.004:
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


class ConformerKrASR:
    """NVIDIA RIVA Conformer-CTC-Medium Korean INT8 (198 MB, AI Hub, không pad 30s, CTC 1 bước siêu nhanh)."""

    def __init__(self, model_dir: str, num_threads: int = 4):
        import onnx_asr
        import onnxruntime as ort

        model_onnx = os.path.join(model_dir, "model.onnx")
        if not os.path.exists(model_onnx):
            raise FileNotFoundError(f"Không tìm thấy model.onnx trong {model_dir}")
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, int(num_threads))
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        self.mdl = onnx_asr.load_model(
            "nemo-conformer-ctc",
            model_dir,
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )
        # Warmup nhẹ 0.3s im lặng để khởi tạo bộ đệm ONNX
        try:
            _ = self.mdl.recognize(np.zeros(4800, dtype=np.float32), sample_rate=16000)
        except Exception:
            pass

    def transcribe(self, audio_16k: np.ndarray) -> Tuple[str, str, float]:
        t0 = time.perf_counter()
        arr = np.asarray(audio_16k, dtype=np.float32)
        if len(arr) < 1600:
            return "", "<|NoSpeech|>", 0.0
        text = str(self.mdl.recognize(arr, sample_rate=16000) or "").strip()
        return text, "<|Speech|>", (time.perf_counter() - t0) * 1000.0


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
    """SungBeom/whisper-small-ko CT2 INT8 (~252 MB) — tùy chọn CLI dự phòng."""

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
            no_speech_threshold=0.55,
            log_prob_threshold=-0.95,
            initial_prompt=GAMING_INITIAL_PROMPT,
        )
        seg_list = list(segs)
        ns = float(np.mean([s.no_speech_prob for s in seg_list])) if seg_list else 1.0
        lp = float(np.mean([s.avg_logprob for s in seg_list])) if seg_list else -2.0
        if ns > 0.55 or lp < -0.95:
            return "", "<|NoSpeech|>", (time.perf_counter() - t0) * 1000.0
        text = " ".join(s.text.strip() for s in seg_list).strip()
        return text, "<|Speech|>", (time.perf_counter() - t0) * 1000.0


class NllbCT2Translator:
    """NLLB Pruned-19k (V5-Turbo 24/12, V5-Full 24/24, 600M) CTranslate2 INT8 dùng trực tiếp SentencePiece."""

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

    def translate(self, ko_text: str, beam_override: Optional[int] = None) -> Tuple[str, float]:
        t = (ko_text or "").strip()
        if not t:
            return "", 0.0
        t0 = time.perf_counter()
        pieces = self.sp.encode(t, out_type=str)[:158]
        src_toks = ["kor_Hang"] + pieces + ["</s>"]
        b = max(1, int(beam_override)) if beam_override is not None else self.beam_size
        res = self.tr.translate_batch(
            [src_toks],
            target_prefix=[["vie_Latn"]],
            beam_size=b,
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
    """
    Silero VAD thuần ONNX qua sherpa-onnx (0.64 MB) KÈM bộ đệm cắt cứng (Hard Max Cap)
    và trích xuất đoạn nháp liên tục (Live Draft Rolling-Window) để KHÔNG BAO GIỜ phải đợi 17-25 giây!
    """

    def __init__(
        self,
        vad_model_path: str,
        threshold: float = 0.32,
        min_silence_s: float = 0.42,
        min_speech_s: float = 0.22,
        max_speech_s: float = 6.5,
        draft_interval_s: float = 0.85,
        enable_draft: bool = True,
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
        self.max_speech_samples = int(max(2.5, float(max_speech_s)) * 16000)
        self.draft_interval_samples = int(max(0.4, float(draft_interval_s)) * 16000)
        self.min_draft_samples = int(0.85 * 16000)
        self.enable_draft = bool(enable_draft)

        # Bộ đệm theo dõi câu đang nói để cắt cứng & bắn Live Draft liên tục
        self._active_frames: List[np.ndarray] = []
        self._active_samples: int = 0
        self._since_last_draft: int = 0
        self._pre_roll: List[np.ndarray] = []  # ~0.25s đệm trước khi bắt đầu nói

    def _reset_active(self):
        self._active_frames.clear()
        self._active_samples = 0
        self._since_last_draft = 0

    def push_512_events(self, frame_512: np.ndarray) -> List[Tuple[np.ndarray, bool]]:
        """
        Đẩy 1 khung 512 mẫu (32ms @ 16kHz), trả về danh sách (audio_chunk, is_draft):
        - is_draft=True  : Bản nháp cập nhật liên tục trong lúc người nói chưa ngừng
        - is_draft=False : Câu chốt chính thức (khi ngừng nói hoặc chạm mốc cắt cứng max_speech_s)
        """
        f = np.asarray(frame_512, dtype=np.float32)
        self.vad.accept_waveform(f)
        events: List[Tuple[np.ndarray, bool]] = []

        # 1. Nếu VAD đã tự chốt câu hoàn chỉnh (người nói vừa ngừng đủ min_silence_s)
        emitted_final = False
        while not self.vad.empty():
            seg = np.asarray(self.vad.front.samples, dtype=np.float32)
            self.vad.pop()
            if len(seg) >= 3200:
                # Bảo vệ cắt cứng thêm 1 lớp đề phòng sherpa-onnx trả đoạn dài bất thường trên BGM
                if len(seg) > self.max_speech_samples + 16000:
                    seg = seg[-self.max_speech_samples :]
                events.append((seg, False))
                emitted_final = True

        if emitted_final:
            self._reset_active()
            self._pre_roll.clear()
            return events

        # 2. Theo dõi trạng thái đang nói trực tiếp để bắn Live Draft & ép cắt cứng khi nói liên thanh
        speaking = False
        try:
            speaking = bool(self.vad.is_speech_detected())
        except Exception:
            speaking = False

        if speaking:
            if not self._active_frames and self._pre_roll:
                self._active_frames.extend(self._pre_roll)
                self._active_samples += sum(len(x) for x in self._pre_roll)
                self._pre_roll.clear()
            self._active_frames.append(f)
            self._active_samples += len(f)
            self._since_last_draft += len(f)

            # ÉP CẮT CỨNG khi nói liên thanh chạm max_speech_s (chấm dứt hoàn toàn lỗi đợi 17-25s!)
            if self._active_samples >= self.max_speech_samples:
                chunk = np.concatenate(self._active_frames)
                events.append((chunk, False))
                # Giữ lại 0.25s đuôi làm pre-roll cho câu kế tiếp và reset VAD sạch sẽ
                tail = self._active_frames[-8:]
                self._reset_active()
                self._pre_roll = list(tail)
                try:
                    self.vad.reset()
                except Exception:
                    pass
                return events

            # Bắn bản nháp LIVE DRAFT mỗi ~0.85s để phụ đề chạy liên tục theo lời nói
            if (
                self.enable_draft
                and self._active_samples >= self.min_draft_samples
                and self._since_last_draft >= self.draft_interval_samples
            ):
                self._since_last_draft = 0
                events.append((np.concatenate(self._active_frames), True))
        else:
            if self._active_frames:
                # Vẫn đang trong khoảng im lặng ngắn (< min_silence_s) trước khi VAD chốt câu
                self._active_frames.append(f)
                self._active_samples += len(f)
                if self._active_samples >= self.max_speech_samples + 8000:
                    chunk = np.concatenate(self._active_frames)
                    events.append((chunk, False))
                    self._reset_active()
                    try:
                        self.vad.reset()
                    except Exception:
                        pass
            else:
                self._pre_roll.append(f)
                if len(self._pre_roll) > 8:  # ~256ms
                    self._pre_roll.pop(0)

        return events

    def push_512(self, frame_512: np.ndarray) -> List[np.ndarray]:
        """Tương thích ngược — chỉ trả về các câu chốt (is_draft=False)."""
        return [seg for seg, is_draft in self.push_512_events(frame_512) if not is_draft]

    def flush(self) -> List[np.ndarray]:
        self.vad.flush()
        out: List[np.ndarray] = []
        while not self.vad.empty():
            out.append(np.asarray(self.vad.front.samples, dtype=np.float32))
            self.vad.pop()
        if not out and self._active_samples >= 4800:
            out.append(np.concatenate(self._active_frames))
        self._reset_active()
        return out


class Ko2ViRealtimeEngine:
    def __init__(
        self,
        preset: str = "v5_turbo",
        mt_dir: Optional[str] = None,
        asr_backend: Optional[str] = None,
        conformer_dir: Optional[str] = None,
        sensevoice_dir: Optional[str] = None,
        whisper_dir: Optional[str] = None,
        vad_model_path: Optional[str] = None,
        num_threads: Optional[int] = None,
        mt_beam: int = 1,
    ):
        spec = PRESET_SPECS.get(preset, PRESET_SPECS["v5_turbo"])
        paths = all_model_paths()
        self.preset = preset
        self.asr_backend = asr_backend or spec["asr_backend"]
        self.mt_dir = mt_dir or paths[spec["mt_key"]]
        self.conformer_dir = conformer_dir or paths["conformer_kr"]
        self.sensevoice_dir = sensevoice_dir or paths["sensevoice"]
        self.whisper_dir = whisper_dir or paths["whisper_ko"]
        self.vad_model_path = vad_model_path or paths["vad"]
        self.num_threads = num_threads or min(6, max(4, (os.cpu_count() or 4) // 2))

        if self.asr_backend == "conformer_kr":
            self.asr = ConformerKrASR(self.conformer_dir, num_threads=self.num_threads)
        elif self.asr_backend == "sensevoice":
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

    def process_chunk(self, audio_16k: np.ndarray, is_draft: bool = False, prev_ko: str = "") -> TranslationResult:
        norm_audio = normalize_utterance(audio_16k)
        ko_raw, event, asr_ms = self.asr.transcribe(norm_audio)
        if is_non_speech(event, ko_raw):
            return TranslationResult(ko_raw, "", "", event, asr_ms, 0.0)
        ko_clean = apply_pre_mt(ko_raw)
        if not ko_clean or is_non_speech(event, ko_clean):
            return TranslationResult(ko_raw, "", "", event, asr_ms, 0.0)
        # Chống nháy khi dịch nháp: nếu câu Hàn chưa có từ mới thì bỏ qua không dịch lại
        if is_draft and prev_ko and ko_clean == prev_ko:
            return TranslationResult(ko_raw, ko_clean, "", event, asr_ms, 0.0)
        # Bản nháp luôn dùng beam=1 cho độ trễ tối thiểu (~200-350ms trên PC!)
        vi_raw, mt_ms = self.mt.translate(ko_clean, beam_override=1 if is_draft else None)
        vi = apply_post_mt(vi_raw)
        return TranslationResult(ko_raw, ko_clean, vi, event, asr_ms, mt_ms)


def split_vad_sov(
    audio_16k: np.ndarray,
    vad_model_path: Optional[str] = None,
    threshold: float = 0.32,
    min_silence_ms: int = 420,
    min_speech_ms: int = 220,
    max_speech_s: float = 6.5,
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
        if gap <= 0.70 and (p_dur < 1.8 or c_dur < 1.8) and n_dur <= max_speech_s + 2.0:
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
