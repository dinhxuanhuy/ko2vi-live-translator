"""
Tự động tải model AI theo Preset đã chọn từ HuggingFace Hub (dinhxuanhuy/ko2vi-gaming-cpu-pp1).
Dùng hoàn toàn thư viện chuẩn Python (urllib) — 0 dependency ngoài!
"""
import os
import urllib.request
from typing import Callable, Dict, List, Optional, Tuple

from engine import PRESET_SPECS, get_app_dir

DEFAULT_HF_REPO = os.environ.get("KO2VI_HF_REPO", "dinhxuanhuy/ko2vi-gaming-cpu-pp1")

COMPONENT_FILES: Dict[str, List[str]] = {
    "vad": [
        "silero_vad.onnx",
    ],
    "conformer_kr": [
        "conformer-ctc-medium-kr-int8/config.json",
        "conformer-ctc-medium-kr-int8/model.onnx",
        "conformer-ctc-medium-kr-int8/tokens.txt",
        "conformer-ctc-medium-kr-int8/vocab.txt",
    ],
    "sensevoice": [
        "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/model.int8.onnx",
        "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/tokens.txt",
    ],
    "whisper_ko": [
        "whisper-small-ko-ct2-int8/config.json",
        "whisper-small-ko-ct2-int8/model.bin",
        "whisper-small-ko-ct2-int8/preprocessor_config.json",
        "whisper-small-ko-ct2-int8/tokenizer.json",
        "whisper-small-ko-ct2-int8/vocabulary.json",
    ],
    "nllb13b_v5_turbo": [
        "nllb13b-v5-turbo-ct2-int8/config.json",
        "nllb13b-v5-turbo-ct2-int8/model.bin",
        "nllb13b-v5-turbo-ct2-int8/sentencepiece.bpe.model",
        "nllb13b-v5-turbo-ct2-int8/shared_vocabulary.json",
        "nllb13b-v5-turbo-ct2-int8/special_tokens_map.json",
        "nllb13b-v5-turbo-ct2-int8/tokenizer_config.json",
    ],
    "nllb13b_v5_full": [
        "nllb13b-v5-full-ct2-int8/config.json",
        "nllb13b-v5-full-ct2-int8/model.bin",
        "nllb13b-v5-full-ct2-int8/sentencepiece.bpe.model",
        "nllb13b-v5-full-ct2-int8/shared_vocabulary.json",
        "nllb13b-v5-full-ct2-int8/special_tokens_map.json",
        "nllb13b-v5-full-ct2-int8/tokenizer_config.json",
    ],
    "nllb13b_v3": [
        "nllb13b-v3-gaming-ct2-int8/config.json",
        "nllb13b-v3-gaming-ct2-int8/model.bin",
        "nllb13b-v3-gaming-ct2-int8/sentencepiece.bpe.model",
        "nllb13b-v3-gaming-ct2-int8/shared_vocabulary.json",
        "nllb13b-v3-gaming-ct2-int8/special_tokens_map.json",
        "nllb13b-v3-gaming-ct2-int8/tokenizer_config.json",
    ],
    "nllb600m_v2": [
        "nllb600m-ko2vi-gaming-ct2-int8/config.json",
        "nllb600m-ko2vi-gaming-ct2-int8/model.bin",
        "nllb600m-ko2vi-gaming-ct2-int8/sentencepiece.bpe.model",
        "nllb600m-ko2vi-gaming-ct2-int8/shared_vocabulary.json",
        "nllb600m-ko2vi-gaming-ct2-int8/special_tokens_map.json",
        "nllb600m-ko2vi-gaming-ct2-int8/tokenizer_config.json",
    ],
}


def required_files_for_preset(preset: str = "v5_turbo") -> List[str]:
    spec = PRESET_SPECS.get(preset, PRESET_SPECS["v5_turbo"])
    return (
        COMPONENT_FILES["vad"]
        + COMPONENT_FILES[spec["asr_backend"]]
        + COMPONENT_FILES[spec["mt_key"]]
    )


def get_missing_model_files(preset: str = "v5_turbo") -> List[Tuple[str, str]]:
    models_root = os.path.join(get_app_dir(), "models")
    missing: List[Tuple[str, str]] = []
    for rel in required_files_for_preset(preset):
        dest = os.path.join(models_root, rel.replace("/", os.sep))
        if not os.path.exists(dest) or os.path.getsize(dest) < 50:
            missing.append((rel, rel))
    return missing


def models_ready(preset: str = "v5_turbo") -> bool:
    return len(get_missing_model_files(preset)) == 0


def download_models_from_hf(
    hf_repo: str = DEFAULT_HF_REPO,
    preset: str = "v5_turbo",
    on_progress: Optional[Callable[[str, float], None]] = None,
) -> None:
    """Tải các file model còn thiếu cho preset đã chọn từ HuggingFace Hub vào thư mục models/."""
    models_root = os.path.join(get_app_dir(), "models")
    missing = get_missing_model_files(preset)
    if not missing:
        if on_progress:
            on_progress("✅ Tất cả model AI cho chế độ này đã sẵn sàng!", 100.0)
        return

    total_files = len(missing)
    for idx, (hf_rel, local_rel) in enumerate(missing, 1):
        dest = os.path.join(models_root, local_rel.replace("/", os.sep))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        url = f"https://huggingface.co/{hf_repo}/resolve/main/{hf_rel}"
        tmp = dest + ".part"
        short_name = f"{os.path.basename(os.path.dirname(local_rel))}/{os.path.basename(local_rel)}" if "/" in local_rel else local_rel

        req = urllib.request.Request(url, headers={"User-Agent": "KO2VI-Live-Translator/4.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            total_bytes = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            with open(tmp, "wb") as f:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if on_progress:
                        if total_bytes > 0:
                            pct_file = downloaded / total_bytes
                            overall = ((idx - 1 + pct_file) / total_files) * 100.0
                            mb_done = downloaded / 1e6
                            mb_tot = total_bytes / 1e6
                            on_progress(
                                f"⬇ Đang tải [{idx}/{total_files}] {short_name}: {mb_done:.1f} / {mb_tot:.1f} MB ({pct_file*100:.0f}%)",
                                overall,
                            )
                        else:
                            on_progress(
                                f"⬇ Đang tải [{idx}/{total_files}] {short_name}: {downloaded/1e6:.1f} MB...",
                                ((idx - 1) / total_files) * 100.0,
                            )
        os.replace(tmp, dest)

    if on_progress:
        on_progress("✅ Đã tải xong toàn bộ model AI!", 100.0)
