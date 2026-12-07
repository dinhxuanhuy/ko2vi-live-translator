# 🎮 KO2VI Live Translator — Gaming CPU Edition (PP1-v2)

[![Release](https://img.shields.io/github/v/release/dinhxuanhuy/ko2vi-live-translator?label=Windows%20EXE)](https://github.com/dinhxuanhuy/ko2vi-live-translator/releases/latest)
[![Models on HF](https://img.shields.io/badge/HuggingFace-Models%20(592MB)-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/dinhxuanhuy/ko2vi-gaming-cpu-pp1)
[![Pure CPU](https://img.shields.io/badge/Hardware-100%25%20Pure%20CPU-22C55E)](https://github.com/dinhxuanhuy/ko2vi-live-translator)
[![Zero PyTorch](https://img.shields.io/badge/Runtime-Zero%20PyTorch%20%2F%20Transformers-3B82F6)](https://github.com/dinhxuanhuy/ko2vi-live-translator)

Hệ thống **dịch trực tiếp (Realtime Speech-to-Text Translation) Livestream Streamer Game Hàn → Việt** chạy **100% THUẦN CPU** (không cần GPU, không cần cài Python trên máy người dùng cuối), tối ưu cho laptop phổ thông (như **Ryzen 5 5000U / Intel i5 + 16GB RAM**, chỉ tốn **~1.2 – 1.8 GB RAM** và **~15 – 25% CPU**).

- 👉 **Tải App Windows cài đặt 1-click (`v2.1.0` — chỉ ~40 MB):** [KO2VI_Translator_Setup_v2.1.0.exe](https://github.com/dinhxuanhuy/ko2vi-live-translator/releases/download/v2.1.0/KO2VI_Translator_Setup_v2.1.0.exe)
- 👉 **Tải bản Portable giải nén chạy ngay (`~60 MB`):** [KO2VI_Translator_Windows_Portable.zip](https://github.com/dinhxuanhuy/ko2vi-live-translator/releases/download/v2.1.0/KO2VI_Translator_Windows_Portable.zip)
- 👉 **Kho Model AI đã huấn luyện (`~592 MB`, app tự tải ở lần mở đầu tiên):** [HuggingFace Hub — `dinhxuanhuy/ko2vi-gaming-cpu-pp1`](https://huggingface.co/dinhxuanhuy/ko2vi-gaming-cpu-pp1)

---

## 📑 Mục lục
1. [Kiến trúc Hệ thống End-to-End](#-1-kiến-trúc-hệ-thống-end-to-end)
2. [Giải thích Chi tiết Mô hình Mạng & Kỹ thuật Tối ưu CPU](#-2-giải-thích-chi-tiết-mô-hình-mạng--kỹ-thuật-tối-ưu-cpu)
3. [Bộ 4 Notebook Huấn luyện từ A–Z (Data → Train → Export → Demo)](#-3-bộ-4-notebook-huấn-luyện-từ-az)
4. [Kết quả Thực nghiệm trên 4 vCPU](#-4-kết-quả-thực-nghiệm-trên-4-vcpu)
5. [Hướng dẫn Sử dụng App Windows (.exe)](#-5-hướng-dẫn-sử-dụng-app-windows-exe)
6. [Hướng dẫn Chạy từ Source, Sửa Glossary & Tự Build .exe](#-6-hướng-dẫn-chạy-từ-source-sửa-glossary--tự-build-exe)
7. [Cấu trúc Thư mục Dự án](#-7-cấu-trúc-thư-mục-dự-án)

---

## 🏗 1. Kiến trúc Hệ thống End-to-End

```mermaid
flowchart LR
    A["🪟 Cửa sổ Stream (Chrome / Edge / VLC)<br/>hoặc 🔊 Toàn bộ loa Windows"]
    --> B["proc_loopback.exe (C++ Win32)<br/>WASAPI Process Loopback 48kHz"]
    B --> C["NumPy FIR Resample 16kHz<br/>+ Soft Auto-Gain"]
    C --> D["Silero VAD ONNX (0.64 MB)<br/>SOV-Safe Ngắt câu tiếng Hàn"]
    D --> E["SenseVoiceSmall INT8 (239 MB)<br/>SAN-M Non-Autoregressive ASR"]
    E --> F["Gaming Phonetic Pre-fix<br/>& Lọc tạp âm"]
    F --> G["NLLB-600M Pruned-19k FT (381 MB)<br/>CTranslate2 INT8 + SentencePiece"]
    G --> H["Gaming Post-Glossary<br/>(T1 / LoL / Tiền won)"]
    H --> I["💬 Thanh Phụ Đề Nổi Trong Suốt<br/>(Kéo thả Always-on-Top)"]
```

### Tại sao chọn kiến trúc **Cascade PP1-v2** thay vì 1 model End-to-End?
| Tiêu chí (đo thực tế trên 4 vCPU) | E2E `Whisper-large-v3-turbo` (1 model) | **Cascade `PP1-v2` (2 model nhẹ chuyên biệt)** |
|---|---|---|
| **BLEU (FLEURS-80)** | `9.00` ❌ | **`22.32` (+13.32 BLEU!)** ✅ |
| **chrF (FLEURS-80)** | `30.39` | **`43.17`** ✅ |
| **Tốc độ CPU (RTF)** | `1.753` ❌ (chậm hơn realtime) | **`0.106` (~9.4× nhanh hơn realtime!)** ✅ |
| **Dung lượng model** | `~820 MB` | **`~620 MB` tổng cả 3 model** ✅ |
| **Khả năng sửa slang game** | Khó can thiệp vào giữa mạng | **Sửa trực tiếp qua Pre-fix / Glossary + Fine-tune MT cực nhanh (8.7 phút)** ✅ |

---

## 🧠 2. Giải thích Chi tiết Mô hình Mạng & Kỹ thuật Tối ưu CPU

### 2.1. Khối Bắt Âm Thanh Riêng Từng Cửa Sổ (`native/proc_loopback.cpp` → `proc_loopback.exe`, ~80 KB)
- Sử dụng API chính chủ của Microsoft trên Windows 10 (build 20348 / 21H2+) và Windows 11: **`ActivateAudioInterfaceAsync`** với định danh **`VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK`** và chế độ **`PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE`** (tương tự tính năng *Application Audio Capture* của OBS Studio).
- Khi bạn chọn một cửa sổ (ví dụ `Chrome`, `Edge`, `VLC`), hệ thống chỉ bắt luồng âm thanh của cây tiến trình ứng dụng đó — **tách biệt hoàn toàn khỏi tiếng game bạn đang chơi, tiếng Discord và âm báo Windows**.
- Kèm bộ **Resample FIR thuần NumPy** (`48kHz → 16kHz`) và **Soft Auto-Gain** tự nâng biên độ nhẹ khi bạn mở âm lượng loa Windows nhỏ (20–40%) mà không khuếch đại nhiễu tĩnh.

### 2.2. Khối Phát Hiện Giọng Nói (`Silero VAD ONNX` — `0.64 MB`, Zero PyTorch)
- Tiếng Hàn có trật tự từ **SOV (Chủ ngữ – Tân ngữ – Động từ nằm ở cuối câu)**. Nếu cắt câu quá sớm ở nhịp lấy hơi, động từ ở cuối bị rớt sang đoạn sau làm bản dịch mất nghĩa.
- Hệ thống gom âm thanh liên tục và **chốt dịch cả câu** khi gặp 1 trong 2 điều kiện (đều chỉnh trực tiếp được trên giao diện):
  1. **Ngắt hơi tự nhiên (`Ngắt câu sau im`, mặc định `0.45s`):** Streamer ngừng nói vượt mốc im lặng → cắt trọn câu vừa nói đưa vào ASR + MT.
  2. **Nói liên thanh (`Cắt tối đa`, mặc định `8.0s`):** Nếu streamer nói không nghỉ chạm trần thời gian → chủ động cắt để phụ đề không bị trễ lâu.
- Ngưỡng nghe mặc định **`VAD = 0.28`** (hạ từ `0.58`) + bỏ lọc `<|BGM|>` ở câu ngắn giúp không bỏ sót các đoạn nói nhỏ hoặc câu cảm thán ngắn trên nền nhạc game (`"가자!"`, `"까비!"`, `"나이스!"`).

### 2.3. Khối Nhận Dạng Giọng Nói ASR (`SenseVoiceSmall INT8` — `239 MB`, `sherpa-onnx`)
- **Kiến trúc mạng:** **SAN-M (Self-Attention with Memory / FSMN) + CTC Non-Autoregressive**.
- Khác với **Whisper** (luôn phải pad cứng đầu vào lên **30 giây** và giải mã autoregressive từng token nên câu ngắn livestream 2–3 giây chạy cực chậm trên CPU với `RTF = 0.803`), **SenseVoiceSmall** xử lý đúng độ dài thực của câu thoại và giải mã song song 1 bước → đạt **`RTF ASR = 0.05 – 0.07`** (**nhanh hơn Whisper-small ~11× trên clip ngắn**).
- Tích hợp sẵn các token nhận diện sự kiện âm thanh (`<|Laughter|>`, `<|BGM|>`, `<|Applause|>`) giúp chống hiện tượng bịa chữ (hallucination) khi streamer cười lớn.

### 2.4. Khối Dịch Máy MT (`NLLB-600M Pruned-19k + Fine-tuned Gaming` — `381 MB`, `CTranslate2 INT8`)
- **Kiến trúc mạng nền:** Transformer Encoder–Decoder (`12 Encoder layers`, `12 Decoder layers`, `d_model = 1024`, `FFN = 4096`, `16 Attention Heads`, tied Embedding & LM-Head).
- **Kỹ thuật 1 — Vocabulary Pruning (`256,204 → 19,941 tokens`, giảm `-92.2%`):**
  - Mô hình NLLB-200 gốc mang bảng từ vựng cho 200 ngôn ngữ (`256,204 × 1024 ≈ 262.3M tham số` ở tầng Embedding/LM-Head), chiếm tới **79% thời gian suy luận CPU** do tầng softmax đầu ra khổng lồ.
  - Ta giữ lại **19,941 tokens** chuyên Hàn (Hangul) + Việt (Latin có dấu) + Anh/số/thuật ngữ game + 200 language tags (`kor_Hang=19836`, `vie_Latn=19931`), ánh xạ chuẩn trọng số pretrained theo chuỗi token → **loại bỏ ~242 triệu tham số thừa**, giảm dung lượng từ `628.5 MB → 380.7 MB`, **tăng tốc CPU ~1.9×** mà giữ nguyên 100% độ chính xác trước khi train.
- **Kỹ thuật 2 — Fine-Tuning chuyên Livestream Game Hàn + 25% Spacing-Jitter Augmentation:**
  - Fine-tune 3 epochs (`bf16`, `effective_batch = 128`, `cosine LR = 8e-5`, `warmup = 250 steps`, `label_smoothing = 0.1`) trên **204,941 cặp câu sạch** (lọc nhiễu nghiêm ngặt từ `ko2vi-synth` + speech thực + FLEURS human + corpus streamer game Hàn).
  - Áp dụng **25% Spacing-Jitter** (16% tách ngẫu nhiên ký tự Hangul, 9% dính 2 từ kề nhau) mô phỏng chính xác lỗi vỡ khoảng trắng của `SenseVoice` khi streamer nói nhanh trên nền BGM.
  - Kết quả: `eval_loss` giảm mượt từ `2.205 → 1.9044` sau 8.7 phút trên RTX Pro 6000; điểm **BLEU FLEURS-80 (`beam=1`) tăng vọt `+3.87 điểm` (`18.45 → 22.32`)**!
- **Kỹ thuật 3 — Lượng tử hóa CTranslate2 INT8 + Runtime Zero-PyTorch:**
  - Chuyển đổi trọng số `float32 → int8` tối ưu AVX2/oneDNN trên CPU.
  - Ở app Desktop `.exe`, bỏ hoàn toàn `torch`, `transformers`, `scipy` (thay bằng `sentencepiece` trực tiếp + `sherpa-onnx` + `ctranslate2`) → **giảm bộ cài `.exe` từ ~2.5 GB xuống chỉ còn `~40 MB`**!

---

## 📓 3. Bộ 4 Notebook Huấn luyện từ A–Z

Toàn bộ quy trình xử lý dữ liệu, giải thích kiến trúc, benchmark, huấn luyện và export đều được đóng gói thành 4 notebook độc lập trong thư mục [`notebooks/`](notebooks/):

| STT | Notebook | Nội dung chính | Môi trường khuyến nghị |
|---|---|---|---|
| **01** | [`01_data_cleaning_and_vocab_pruning.ipynb`](notebooks/01_data_cleaning_and_vocab_pruning.ipynb) | Kiểm định & lọc 5 lỗi dữ liệu tổng hợp `ko2vi-synth` → tạo **204,941 cặp sạch** + corpus game; thực hiện **Vocabulary Pruning** NLLB-600M (`256,204 → 19,941` tokens). | Kaggle CPU (Internet On) |
| **02** | [`02_architecture_and_cpu_baseline_benchmark.ipynb`](notebooks/02_architecture_and_cpu_baseline_benchmark.ipynb) | Phân tích chi tiết kiến trúc mạng (E2E vs Cascade, SenseVoice vs Whisper, SOV VAD); đo benchmark baseline trên thuần 4 vCPU (FLEURS + Video T1 `TPwaDAPK4gY`). | Kaggle CPU (4 vCPU) |
| **03** | [`03_finetune_nllb_pruned_gaming.ipynb`](notebooks/03_finetune_nllb_pruned_gaming.ipynb) | Áp dụng **25% SenseVoice Spacing-Jitter**, giải thích `SafeSeq2SeqCollator` (`transformers 5.x`), full fine-tune 3 epoch (`bf16`, `eval_loss 2.205 → 1.9044`). | Kaggle GPU (RTX Pro 6000 / A100 / T4) |
| **04** | [`04_export_ct2_int8_benchmark_and_live_demo.ipynb`](notebooks/04_export_ct2_int8_benchmark_and_live_demo.ipynb) | Gộp trọng số + SentencePiece → export **CTranslate2 INT8** (`352.6 MB` zip), benchmark đầy đủ 4 vCPU (`BLEU 22.32`, `RTF 0.106`), giả lập livestream & burn phụ đề song ngữ lên video T1. | Kaggle CPU (4 vCPU) |

---

## 📊 4. Kết quả Thực nghiệm trên 4 vCPU

### 4.1. Định lượng trên tập chuẩn FLEURS (`Korean → Vietnamese`, 4 vCPU `INT8`)
| Hệ thống (thuần 4 vCPU INT8) | Tập test | **BLEU** | **chrF** | **chrF++** | **RTF Tổng CPU** | **ms/câu MT** | Dung lượng MT |
|---|---|---:|---:|---:|---:|---:|---:|
| `[CŨ]` E2E Whisper-large-v3-turbo (`b=4`) | FLEURS-80 | 9.00 | 30.39 | — | 1.753 ❌ | — | 820.0 MB |
| `[Baseline]` SenseVoice → NLLB-600M 256k (`b=2`) | FLEURS-80 | 19.37 | 41.37 | 40.72 | 0.283 | 2,719 ms | 628.5 MB |
| `[v1 chưa FT]` Pruned-19k (`b=1`) | FLEURS-80 | 18.45 | 40.77 | — | 0.153 | 1,037 ms | 377.8 MB |
| `[v1 chưa FT]` Pruned-19k (`b=2`) | FLEURS-80 | 19.50 | 41.30 | — | 0.207 | 1,720 ms | 377.8 MB |
| **🔥 `[v2 ĐÃ FT]` PP1-v2 Pruned-19k+FT (`b=1`)** | **FLEURS-80** | **22.32 (+3.87)** | **43.17** | **42.59** | **0.106 (~9.4× RT)** | **683 ms** | **380.7 MB** |
| **🔥 `[v2 ĐÃ FT]` PP1-v2 Pruned-19k+FT (`b=2`)** | **FLEURS-80** | **22.20 (+2.70)** | **43.38** | **42.81** | **0.133 (~7.5× RT)** | **1,025 ms** | **380.7 MB** |
| **🔥 `[v2 ĐÃ FT]` PP1-v2 Pruned-19k+FT (`b=2`)** | **FULL FLEURS-268** | **22.05 (+2.21)** | **43.59** | **43.03** | **0.129 (~7.8× RT)** | **992 ms** | **380.7 MB** |
| `Oracle Gold KO → Pruned-19k+FT (b=2)` | FLEURS-80 | **26.46** | **46.75** | **46.37** | 0.081 | 1,025 ms | 380.7 MB |

### 4.2. Thực chiến trên Video T1 thật (`TPwaDAPK4gY` — Gumayusi & Doran, 4 vCPU)
- **Batch VAD (60 segments, 308.9s tiếng nói, `beam=1`):** ASR `277 ms` + MT `401 ms` = **`~0.68 giây/câu`** (**`RTF CPU = 0.132`** — ~7.6× nhanh hơn realtime).
- **Streaming Simulation 32ms/frame (62 segments, 322.1s tiếng nói, `beam=1`):** Xử lý hết **67.3s** trên 4 vCPU → **`RTF CPU = 0.209`**.

### 4.3. So sánh trực tiếp câu thoại Streamer Game Hàn (Trước vs Sau Fine-tune + Glossary)
| Câu tiếng Hàn | Trước Fine-tune (v1) | **Sau Fine-tune + Glossary (`PP1-v2`, `beam=1`)** |
|---|---|---|
| `지각비가 10만 원이에요.` | `... 100.000 bảng` ❌ | **`Tiền trễ là 100 nghìn won.`** ✅ (`353 ms`) |
| `아 까비, 피 10 남았는데 못 잡았네.` | `Con bò ...` ❌ | **`Tôi rất tiếc, còn 10 máu, nhưng tôi không thể bắt được.`** ✅ (`568 ms`) |
| `와 궁극기 대박! 상대 원딜 플 없어요, 한타 이겼다!` | `... Hanta thắng` ❌ | **`Không có AD Flash đối phương, giao tranh tổng thắng!`** ✅ (`442 ms`) |
| `안녕하세요, 티원 구마유시입니다. 도란 씨가 새롭게 T1에 합류했습니다.` | Lệch tên tuyển thủ | **`Xin chào, tôi là Gumayusi của T1. Doran mới gia nhập T1.`** ✅ (`720 ms`) |

---

## 💻 5. Hướng dẫn Sử dụng App Windows (`.exe`)

### Cài đặt trong 3 bước (không cần cài Python hay GPU!)
1. Tải và chạy **[KO2VI_Translator_Setup_v2.1.0.exe](https://github.com/dinhxuanhuy/ko2vi-live-translator/releases/download/v2.1.0/KO2VI_Translator_Setup_v2.1.0.exe)** (`~40 MB`).
   - *Lưu ý:* Lần đầu mở file chưa ký số, nếu Windows SmartScreen hiện bảng xanh → bấm **More info → Run anyway**.
2. Mở **KO2VI Live Translator**:
   - Ở mục **Nguồn âm thanh**, chọn trực tiếp cửa sổ đang phát stream Hàn: ví dụ `🪟 [chrome.exe] ...`, `🪟 [msedge.exe] ...`, `🪟 [vlc.exe] ...` *(hoặc chọn `🔊 [Toàn bộ loa]` nếu muốn bắt toàn máy)*.
   - Bấm **▶ Bắt đầu dịch Livestream (Hiện Sub nổi)**.
3. **Lần chạy đầu tiên:** App tự động tải trọn bộ 3 model AI (`~592 MB`) từ HuggingFace Hub kèm thanh tiến trình. Từ lần thứ 2 trở đi mở trong **~1.5 giây** và chạy hoàn toàn offline!

### Mẹo tinh chỉnh các thông số trên giao diện
- **Laptop chip dòng U (Ryzen 5 5000U / i5-1135G7 / 16GB RAM):** giữ `CPU Threads = 4` và `Chế độ dịch = Nhanh (beam=1)`.
- **Ngưỡng nghe VAD (mặc định `0.28`):**
  - Video có tiếng nói nhỏ / nhạc game quá to → kéo xuống **`0.14 – 0.22`** để bắt trọn mọi câu nói.
  - Bật **`Tự kích âm khi loa nhỏ`** nếu bạn thường để âm lượng loa Windows dưới 40%.
- **Ngắt câu sau im (mặc định `0.45s`) & Cắt tối đa (mặc định `8.0s`):**
  - Muốn chữ hiện nhanh từng đoạn ngắn → đặt `0.30s` / `5.5s`.
  - Muốn đợi streamer nói tròn ý hơn → đặt `0.65s` / `10.0s`.
- **Dịch file video/audio có sẵn:** Bấm **📄 Dịch file Video/Audio → `.srt`** để tạo phụ đề tiếng Việt chuẩn `.srt` (yêu cầu có `ffmpeg` nếu chọn `.mp4/.mkv`; file `.wav` chạy trực tiếp).

---

## 🛠 6. Hướng dẫn Chạy từ Source, Sửa Glossary & Tự Build `.exe`

### 6.1. Chạy từ mã nguồn Python (Windows 10/11, Python 3.10 – 3.12 64-bit)
```powershell
git clone https://github.com/dinhxuanhuy/ko2vi-live-translator.git
cd ko2vi-live-translator

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Mở giao diện Desktop (tự tải model từ HuggingFace ở lần đầu)
python app_gui.py

# Hoặc chạy dòng lệnh CLI:
python live_translator.py --source loopback --overlay --threads 4 --mt-beam 1
```

### 6.2. Tùy chỉnh từ điển thuật ngữ game / tên streamer
Chỉnh trực tiếp file [`glossary_gaming.py`](glossary_gaming.py):
- `PRE_MT_FIXES`: Sửa tên tuyển thủ / slang tiếng Hàn **trước khi dịch** (ví dụ thêm tên streamer yêu thích, từ lóng Valorant/PUBG/LoL).
- `POST_MT_GLOSSARY`: Chuẩn hóa bản dịch tiếng Việt **sau khi dịch**.

### 6.3. Tự build `.exe` trên máy hoặc qua GitHub Actions CI/CD
- **Build trên máy Windows:**
  ```powershell
  # (Tùy chọn) Biên dịch helper bắt âm từng cửa sổ bằng MSVC x64 Developer Prompt:
  cl /nologo /O2 /EHsc /MT native\proc_loopback.cpp /Fe:proc_loopback.exe ole32.lib mmdevapi.lib

  # Đóng gói PyInstaller:
  powershell -ExecutionPolicy Bypass -File .\build_exe.ps1
  ```
- **Build tự động trên Cloud (khuyên dùng):** Chỉ cần tạo và đẩy một git tag dạng `v*` (ví dụ `v2.1.1`), workflow [`.github/workflows/build-windows-exe.yml`](.github/workflows/build-windows-exe.yml) sẽ tự động biên dịch `proc_loopback.exe`, build `KO2VI_Translator.exe`, đóng gói `Setup.exe` bằng Inno Setup và đăng thẳng lên **GitHub Releases** trong ~1.5 phút!

---

## 📂 7. Cấu trúc Thư mục Dự án

```text
ko2vi-live-translator/
├── app_gui.py                   # Ứng dụng Desktop Windows (GUI + chọn cửa sổ + thanh sub nổi)
├── engine.py                    # Core AI PP1-v2 (Zero-PyTorch / Zero-Transformers / NumPy FIR + Auto-Gain)
├── live_translator.py           # Luồng bắt âm thanh (Window Process Loopback / Speaker / URL / File .srt)
├── glossary_gaming.py           # Từ điển & chuẩn hóa slang game / tên tuyển thủ Hàn → Việt
├── model_downloader.py          # Tự động tải model AI (~592 MB) từ HuggingFace Hub lần đầu
├── native/
│   └── proc_loopback.cpp        # Helper C++ Win32 bắt âm thanh riêng từng cửa sổ (WASAPI Process Loopback)
├── notebooks/                   # Bộ 4 Notebook nghiên cứu & huấn luyện End-to-End
│   ├── 01_data_cleaning_and_vocab_pruning.ipynb
│   ├── 02_architecture_and_cpu_baseline_benchmark.ipynb
│   ├── 03_finetune_nllb_pruned_gaming.ipynb
│   └── 04_export_ct2_int8_benchmark_and_live_demo.ipynb
├── .github/workflows/
│   └── build-windows-exe.yml    # GitHub Actions CI/CD tự động biên dịch C++ + PyInstaller + Inno Setup
├── ko2vi.spec                   # Cấu hình PyInstaller (--onedir, loại bỏ torch/transformers/scipy)
├── build_exe.ps1                # Script build local 1-click trên Windows
├── installer.iss                # Script Inno Setup 6 tạo file Setup.exe duy nhất
└── requirements.txt             # Chỉ 6 gói runtime siêu nhẹ
```

---

## 📜 Giấy phép & Ghi nhận
- Mô hình nền: [FunAudioLLM/SenseVoiceSmall](https://huggingface.co/FunAudioLLM/SenseVoiceSmall), [facebook/nllb-200-distilled-600M](https://huggingface.co/facebook/nllb-200-distilled-600M), [Silero VAD](https://github.com/snakers4/silero-vad), [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx), [CTranslate2](https://github.com/OpenNMT/CTranslate2).
- Sử dụng cho mục đích nghiên cứu, học tập và hỗ trợ xem livestream phi thương mại (`CC-BY-NC-4.0` theo giấy phép mô hình NLLB-200 gốc).
