# 🎮 KO2VI Live Translator V4 — Gaming CPU Edition (Model V5)

[![Release](https://img.shields.io/github/v/release/dinhxuanhuy/ko2vi-live-translator?label=Windows%20EXE)](https://github.com/dinhxuanhuy/ko2vi-live-translator/releases/latest)
[![Models on HF](https://img.shields.io/badge/HuggingFace-V5%20Models-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/dinhxuanhuy/ko2vi-gaming-cpu-pp1)
[![Pure CPU](https://img.shields.io/badge/Hardware-100%25%20Pure%20CPU-22C55E)](https://github.com/dinhxuanhuy/ko2vi-live-translator)
[![Zero PyTorch](https://img.shields.io/badge/Runtime-Zero%20PyTorch%20%2F%20Transformers-3B82F6)](https://github.com/dinhxuanhuy/ko2vi-live-translator)

Hệ thống **dịch trực tiếp liên tục (Continuous Realtime Speech-to-Text Translation) Livestream Streamer Game Hàn → Việt** chạy **100% THUẦN CPU** (không cần GPU, không cần cài Python), tối ưu cho cả PC lẫn laptop mỏng nhẹ (như **Ryzen 5 5000U / Intel i5 + 16GB RAM**).

- 👉 **Tải App Windows cài đặt 1-click (`v4.0.0`):** [KO2VI_Translator_Setup_v4.0.0.exe](https://github.com/dinhxuanhuy/ko2vi-live-translator/releases/download/v4.0.0/KO2VI_Translator_Setup_v4.0.0.exe)
- 👉 **Tải bản Portable giải nén chạy ngay:** [KO2VI_Translator_Windows_Portable.zip](https://github.com/dinhxuanhuy/ko2vi-live-translator/releases/download/v4.0.0/KO2VI_Translator_Windows_Portable.zip)
- 👉 **Kho Model AI V5 (app tự tải theo preset ở lần mở đầu tiên):** [HuggingFace Hub — `dinhxuanhuy/ko2vi-gaming-cpu-pp1`](https://huggingface.co/dinhxuanhuy/ko2vi-gaming-cpu-pp1)

---

## ✨ Điểm mới đột phá ở `V4.0.0` (Model V5)
1. **ASR thuần tiếng Hàn thế hệ mới (`Conformer-CTC-Medium-KR INT8`, 198 MB):**
   - **CER `5.89%` / WER `15.75%`** trên FLEURS — vượt cả `SenseVoiceSmall` (`21.35% WER`) lẫn `whisper-small-ko` (`19.29% WER`), không pad 30s, nhanh hơn Whisper **~11×** trên CPU và loại bỏ hoàn toàn lỗi ảo giác tiếng Trung / lặp từ.
2. **Dịch liên tục `Live Draft` (Rolling-Window mỗi ~0.85s) + Cắt cứng tối đa (`6.5s`):**
   - Trong lúc streamer đang nói, phụ đề nháp **màu xám nghiêng** cập nhật liên tục mỗi ~0.85 giây, chốt trắng đậm ngay khi ngừng hơi hoặc chạm trần `6.5s` — **chấm dứt hoàn toàn cảnh chờ 17–25 giây mới hiện phụ đề!**
3. **Model MT V5 chống overfit (`243,464` cặp Mega-Corpus đa miền):**
   - Huấn luyện từ **160,000 cặp phụ đề người thật dịch** (`OPUS-OpenSubtitles v2024` + `OPUS-TED2020`) + **59,259 cặp chưng cất từ `Hunyuan-MT-7B`** + **13,161 cặp Esports/LCK/LMHT/Vlog 100% duy nhất do `Qwen3-14B` sinh mới** + **8,171 câu hội thoại/vlog Hàn thật**.
   - Cung cấp 2 lựa chọn đầu bảng:
     - **⚡ V5-Turbo (24L Encoder / 12L Decoder, `836 MB` — Mặc định khuyên dùng):** nhanh gấp **1.89×** so với V3 (`444 ms/câu` trên 4 vCPU, ~180–250 ms trên PC), vẫn vượt V3-Balanced về chất lượng (`45.26` vs `45.12` chrF FULL FLEURS-268).
     - **🏆 V5-Pro (24L Encoder / 24L Decoder, `1.14 GB`):** lập kỷ lục mới **`24.44 BLEU / 46.69 chrF`** trên FULL FLEURS-268 (**+1.11 BLEU / +1.57 chrF** so với V3!).

---

## 🏗 1. Kiến trúc Hệ thống End-to-End (V4 / Model V5)

```mermaid
flowchart LR
    A["🪟 Cửa sổ Stream (Chrome / Edge / VLC)<br/>hoặc 🔊 Toàn bộ loa Windows"]
    --> B["proc_loopback.exe (C++ Win32)<br/>WASAPI Process Loopback 48kHz"]
    B --> C["NumPy FIR Resample 16kHz<br/>+ Smooth Auto-Gain"]
    C --> D["Silero VAD ONNX (0.64 MB)<br/>Live Draft 0.85s + Hard Cap 6.5s"]
    D --> E["Conformer-CTC-Medium-KR INT8 (198 MB)<br/>ASR thuần Hàn 5.89% CER (onnx-asr)"]
    E --> F["Gaming Phonetic Pre-fix<br/>& Lọc tạp âm"]
    F --> G["NLLB-1.3B V5-Turbo (24/12, 836 MB)<br/>hoặc V5-Full (24/24, 1.14 GB) CT2 INT8"]
    G --> H["Gaming Post-Glossary<br/>(T1 / HLE / LCK / Tiền won)"]
    H --> I["💬 Thanh Phụ Đề Nổi Trong Suốt<br/>(Nháp xám nghiêng → Chốt trắng đậm)"]
```

---

## 📊 2. Kết quả Thực nghiệm trên 4 vCPU (INT8 thuần CPU)

### 2.1. Định lượng trên tập chuẩn FLEURS (`Korean → Vietnamese`)

| Hệ thống (thuần 4 vCPU INT8) | Tập test | **BLEU ↑** | **chrF ↑** | **chrF++ ↑** | **RTF Tổng ↓** | Dung lượng MT |
|---|---|---:|---:|---:|---:|---:|
| **🏆 V5-Pro: Conformer-KR + NLLB-1.3B v5-Full (24/24, b=1)** | **FULL FLEURS-268** | **24.44** | **46.69** | **46.12** | **0.316** | 1,140 MB |
| **⚡ V5-Turbo: Conformer-KR + NLLB-1.3B v5-Turbo (24/12, b=1)** | **FULL FLEURS-268** | **23.29** | **45.26** | **44.69** | **0.213** | **836 MB** |
| **🏆 V5-Pro: Conformer-KR + v5-Full (b=1)** | FLEURS-80 | **24.11** | **46.46** | **45.89** | 0.327 | 1,140 MB |
| `[So sánh] Conformer-KR + V3-1.3B (b=1)` | FLEURS-80 | 23.45 | 45.91 | 45.27 | 0.325 | 1,140 MB |
| `[So sánh] V3-Balanced: SenseVoice + V3-1.3B (b=1)` | FULL FLEURS-268 | 23.33 | 45.12 | 44.50 | 0.288 | 1,140 MB |
| `[So sánh] V2-Lite: SenseVoice + NLLB-600M v2 (b=1)` | FLEURS-80 | 22.32 | 43.17 | 42.59 | 0.106 | 381 MB |
| `[Cũ] E2E Whisper-large-v3-turbo (b=4)` | FLEURS-80 | 9.00 | 30.39 | — | 1.753 ❌ | 820 MB |

### 2.2. Thực chiến Esports / LCK / Gaming House Vlog (So sánh V5 vs V3)

| Câu tiếng Hàn (thực tế vlog Zeus / T1 / LCK) | V3-1.3B (Cũ) | **V5-Turbo / V5-Full (Mới)** |
|---|---|---|
| `오늘 도란 씨가 새롭게 티원에 합류하게 되었는데 기분이 어떠세요?` | *ông Doran mới gia nhập nhóm Tizen* ❌ | ***Hôm nay Doran mới gia nhập T1, cảm giác thế nào?*** ✅ |
| `와 제우스 솔킬 땄어! 지금 바로 바론 치자...` | *Zeus đã giết người rồi!* ❌ | ***Wow Zeus solo kill rồi! Ngay bây giờ hãy đánh Baron đi...*** ✅ |
| `일단 캐리어는 여기다 주시면 되고 숙소 아직 못 들어가서 연습실에 짐부터 풀게요.` | *chiếc xe tải... nhà nghỉ* ❌ | ***Trước hết, cứ để vali ở đây đi, mình chưa vào ký túc xá nên sẽ dỡ đồ ra phòng tập trước.*** ✅ |
| `항상 어딜 가도 제가 쓰는 이불이랑 양말, 드라이기, 마우스패드는 꼭 챙겨요.` | *khăn quàng, quần áo giày, miếng đeo chuột* ❌ | ***Mỗi khi đi đâu cũng luôn mang theo chăn, tất, máy sấy tóc và lót chuột của mình nhé.*** ✅ |
| `오자몽에이드 한 잔이랑 아이스 아메리카노 두 잔 주세요.` | *một ly Ozamomoneid* ❌ | ***Cho tôi một ly trà cam bưởi và hai ly americano đá nhé.*** ✅ |
| `뇌절하지 말고 천천히 시야 먹고 유충부터 챙기자, 텔포 체크해줘.` | *lấy những đứa trẻ sơ sinh... kiểm tra điện thoại* ❌ | ***...nhẹ nhàng nhìn tầm nhìn và bắt Sâu Hư Không trước, kiểm tra dịch chuyển đi.*** ✅ |
| `월즈 결승 5세트 장로 드래곤 한타, 피넛 선수가 강타로 스틸했습니다!` | *Vị trưởng lão Dragon thắng...* ❌ | ***Worlds kết thúc 5 set, Elder Dragon giao tranh tổng, Peanut đã Steal bằng Trừng Phạt!*** ✅ |

---

## 📓 3. Bộ 7 Notebook Nghiên cứu & Huấn luyện End-to-End (`notebooks/`)

| STT | Notebook | Nội dung chính |
|---|---|---|
| **01** | [`01_data_cleaning_and_vocab_pruning.ipynb`](notebooks/01_data_cleaning_and_vocab_pruning.ipynb) | Lọc nhiễu dữ liệu & Vocabulary Pruning NLLB (`256,204 → 19,941` tokens, giảm `-92.2%` bảng embedding). |
| **02** | [`02_architecture_and_cpu_baseline_benchmark.ipynb`](notebooks/02_architecture_and_cpu_baseline_benchmark.ipynb) | So sánh kiến trúc E2E vs Cascade & benchmark baseline trên 4 vCPU. |
| **03** | [`03_finetune_nllb_pruned_gaming.ipynb`](notebooks/03_finetune_nllb_pruned_gaming.ipynb) | Fine-tune NLLB-600M Pruned-19k với Spacing-Jitter augmentation. |
| **04** | [`04_export_ct2_int8_benchmark_and_live_demo.ipynb`](notebooks/04_export_ct2_int8_benchmark_and_live_demo.ipynb) | Xuất CTranslate2 INT8 & giả lập streaming trên video T1. |
| **05** | [`05_v5_mega_data_prep.ipynb`](notebooks/05_v5_mega_data_prep.ipynb) | Gom **159,999** cặp phụ đề người thật dịch (`OPUS-OpenSubtitles v2024` + `TED2020`), **8,327** câu vlog Hàn thật & `Qwen3-14B-FP8`. |
| **06** | [`06_v5_esports_gen_and_train.ipynb`](notebooks/06_v5_esports_gen_and_train.ipynb) | Sinh **13,161** cặp Esports/LCK/LMHT/Vlog 100% duy nhất bằng `Qwen3-14B`, ghép **243,464 cặp Mega-Corpus** & train **V5-Turbo (24/12)** + **V5-Full (24/24)** trên RTX Pro 6000. |
| **07** | [`07_v5_export_and_zeus_benchmark.ipynb`](notebooks/07_v5_export_and_zeus_benchmark.ipynb) | Xuất CT2 INT8 cho V5-Turbo & V5-Full, benchmark FULL FLEURS-268 + video **Zeus (`GBE3qEF2OTM`)** + **T1 (`TPwaDAPK4gY`)** + 18 câu khó Esports. |

---

## 💻 4. Hướng dẫn Sử dụng App Windows (`.exe`)

1. Tải và cài **[KO2VI_Translator_Setup_v4.0.0.exe](https://github.com/dinhxuanhuy/ko2vi-live-translator/releases/download/v4.0.0/KO2VI_Translator_Setup_v4.0.0.exe)** (nếu Windows SmartScreen hiện bảng xanh → bấm **More info → Run anyway**).
2. Chọn **Chế độ Model AI**:
   - **⚡ V5-Turbo (Khuyên dùng):** Nhanh nhất, dịch liên tục `Live Draft` mượt trên cả PC lẫn laptop Ryzen 5 5000U / i5.
   - **🏆 V5-Pro:** Độ chính xác cao nhất (`24.44 BLEU / 46.69 chrF`), hợp PC / laptop cắm sạc.
   - **🚀 V5-SenseVoice:** Dự phòng khi streamer nói pha nhiều tiếng Anh/Trung.
   - **🪶 V2-Lite:** Cho máy RAM thấp (< 1.5 GB RAM).
3. Chọn **Nguồn âm thanh** (`🪟 [chrome.exe / msedge.exe / vlc.exe]` để tách sạch tiếng game & Discord!) → bấm **▶ Bắt đầu dịch Livestream (Hiện Sub nổi)**.
4. Lần mở đầu tiên app tự tải bộ model tương ứng từ HuggingFace Hub; từ lần sau mở trong ~1.5 giây và chạy hoàn toàn offline!

---

## 🛠 5. Chạy từ Source & Tự Build `.exe`

```powershell
git clone https://github.com/dinhxuanhuy/ko2vi-live-translator.git
cd ko2vi-live-translator

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Mở giao diện Desktop (tự tải model V5 từ HuggingFace ở lần đầu)
python app_gui.py

# Hoặc chạy dòng lệnh CLI (có sẵn dịch liên tục Live Draft):
python live_translator.py --preset v5_turbo --source loopback --overlay --threads 6
```

- Tùy chỉnh tên tuyển thủ / slang game: chỉnh trực tiếp [`glossary_gaming.py`](glossary_gaming.py).
- Đẩy git tag `v*` lên GitHub sẽ tự kích hoạt [`.github/workflows/build-windows-exe.yml`](.github/workflows/build-windows-exe.yml) biên dịch `proc_loopback.exe`, build `KO2VI_Translator.exe`, đóng gói `Setup.exe` và phát hành tự động lên GitHub Releases.

---

## 📜 Giấy phép & Ghi nhận
- Mô hình nền: [NVIDIA RIVA Conformer-CTC Korean (`saya6k/stt_kr_conformer_ctc_medium-onnx-int8`)](https://huggingface.co/saya6k/stt_kr_conformer_ctc_medium-onnx-int8), [facebook/nllb-200-1.3B](https://huggingface.co/facebook/nllb-200-1.3B), [tencent/Hunyuan-MT-7B](https://huggingface.co/tencent/Hunyuan-MT-7B), [Qwen/Qwen3-14B-FP8](https://huggingface.co/Qwen/Qwen3-14B-FP8), [FunAudioLLM/SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall), [OPUS-OpenSubtitles / TED2020](https://opus.nlpl.eu/), [Silero VAD](https://github.com/snakers4/silero-vad), [onnx-asr](https://github.com/istupakov/onnx-asr), [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), [CTranslate2](https://github.com/OpenNMT/CTranslate2).
- Sử dụng cho mục đích nghiên cứu, học tập và hỗ trợ xem livestream phi thương mại (`CC-BY-NC-4.0`).
