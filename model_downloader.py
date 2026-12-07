"""
Tự động tải trọn bộ 3 model AI PP1-v2 (~592 MB) từ HuggingFace Hub ở lần mở app đầu tiên.
Dùng hoàn toàn thư viện chuẩn Python (urllib) — 0 dependency ngoài!
"""
import os
import urllib.request
from typing import Callable, List, Optional, Tuple

from engine import default_model_paths, get_app_dir

# Sẽ được tự động cập nhật sang repo HuggingFace public của bạn ngay sau khi upload!
DEFAULT_HF_REPO = os.environ.get("KO2VI_HF_REPO", "dinhxuanhuy/ko2vi-gaming-cpu-pp1")

MODEL_FILES: List[Tuple[str, str]] = [
    ("nllb600m-ko2vi-gaming-ct2-int8/config.json", "nllb600m-ko2vi-gaming-ct2-int8/config.json"),
    ("nllb600m-ko2vi-gaming-ct2-int8/model.bin", "nllb600m-ko2vi-gaming-ct2-int8/model.bin"),
    ("nllb600m-ko2vi-gaming-ct2-int8/sentencepiece.bpe.model", "nllb600m-ko2vi-gaming-ct2-int8/sentencepiece.bpe.model"),
    ("nllb600m-ko2vi-gaming-ct2-int8/shared_vocabulary.json", "nllb600m-ko2vi-gaming-ct2-int8/shared_vocabulary.json"),
    ("nllb600m-ko2vi-gaming-ct2-int8/special_tokens_map.json", "nllb600m-ko2vi-gaming-ct2-int8/special_tokens_map.json"),
    ("nllb600m-ko2vi-gaming-ct2-int8/tokenizer_config.json", "nllb600m-ko2vi-gaming-ct2-int8/tokenizer_config.json"),
    ("sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/model.int8.onnx", "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/model.int8.onnx"),
    ("sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/tokens.txt", "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/tokens.txt"),
    ("silero_vad.onnx", "silero_vad.onnx"),
]


def get_missing_model_files() -> List[Tuple[str, str]]:
    models_root = os.path.join(get_app_dir(), "models")
    missing = []
    for hf_rel, local_rel in MODEL_FILES:
        dest = os.path.join(models_root, local_rel.replace("/", os.sep))
        if not os.path.exists(dest) or os.path.getsize(dest) < 100:
            missing.append((hf_rel, local_rel))
    return missing


def models_ready() -> bool:
    mt_dir, sv_dir, vad_path = default_model_paths()
    return (
        os.path.exists(os.path.join(mt_dir, "model.bin"))
        and os.path.exists(os.path.join(mt_dir, "sentencepiece.bpe.model"))
        and os.path.exists(os.path.join(sv_dir, "model.int8.onnx"))
        and os.path.exists(os.path.join(sv_dir, "tokens.txt"))
        and os.path.exists(vad_path)
    )


def download_models_from_hf(
    hf_repo: str = DEFAULT_HF_REPO,
    on_progress: Optional[Callable[[str, float], None]] = None,
) -> None:
    """Tải các file model còn thiếu từ HuggingFace Hub vào thư mục models/ cạnh file .exe."""
    models_root = os.path.join(get_app_dir(), "models")
    missing = get_missing_model_files()
    if not missing:
        if on_progress:
            on_progress("✅ Tất cả model AI đã sẵn sàng!", 100.0)
        return

    total_files = len(missing)
    for idx, (hf_rel, local_rel) in enumerate(missing, 1):
        dest = os.path.join(models_root, local_rel.replace("/", os.sep))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        url = f"https://huggingface.co/{hf_repo}/resolve/main/{hf_rel}"
        tmp = dest + ".part"
        short_name = os.path.basename(local_rel)

        req = urllib.request.Request(url, headers={"User-Agent": "KO2VI-Live-Translator/2.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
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
        on_progress("✅ Đã tải xong toàn bộ model AI PP1-v2!", 100.0)
