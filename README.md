# KO2VI Live Translator — Gaming CPU Edition (PP1-v2)

Ứng dụng dịch trực tiếp **Livestream Streamer Game Hàn → Việt** chạy **100% THUẦN CPU**, không cần GPU, không cần PyTorch hay Transformers.

- **Tải App Windows (`.exe` cài đặt sẵn — không cần cài Python):** [GitHub Releases](https://github.com/dinhxuanhuy/ko2vi-live-translator/releases)
- **Kho Model AI (tự động tải ở lần mở đầu tiên):** [HuggingFace Hub — `dinhxuanhuy/ko2vi-gaming-cpu-pp1`](https://huggingface.co/dinhxuanhuy/ko2vi-gaming-cpu-pp1)

- **ASR:** `SenseVoiceSmall INT8` (`sherpa-onnx`, ~239 MB, non-autoregressive, RTF CPU ~0.05)
- **VAD:** `Silero VAD ONNX` (`0.64 MB`, SOV-safe chống cắt cụt cuối câu tiếng Hàn)
- **MT:** `NLLB-600M Pruned-19k + Fine-tuned Gaming` (`CTranslate2 INT8` + `SentencePiece`, ~381 MB, BLEU FLEURS-80 `22.32`, RTF CPU ~0.11–0.21)
- **Tổng dung lượng models:** **~620 MB** | **RAM chạy thực tế:** **~1.2 – 1.8 GB** (chạy mượt trên laptop **Ryzen 5 5000U / Intel i5 + 16GB RAM**).

---

## 1. Cấu trúc thư mục
```text
KoreanVietnamese/
├── app_gui.py              # Ứng dụng Desktop Windows (giao diện điều khiển + thanh sub nổi)
├── live_translator.py      # Bản chạy dòng lệnh CLI (loopback / url / file .srt)
├── engine.py               # Core PP1-v2 Zero-PyTorch / Zero-Transformers
├── glossary_gaming.py      # Bộ từ điển & sửa lỗi tên tuyển thủ / slang game (tự sửa thoải mái)
├── requirements.txt        # Chỉ 6 gói siêu nhẹ (~110 MB)
├── ko2vi.spec              # Cấu hình PyInstaller đóng gói .exe
├── build_exe.ps1           # Script 1-click build ra dist/KO2VI_Translator/KO2VI_Translator.exe
├── installer.iss           # Script Inno Setup đóng gói thành 1 file KO2VI_Translator_Setup_v2.0.exe
└── models/                 # Đã tải sẵn đầy đủ 3 model (~620 MB)
    ├── nllb600m-ko2vi-gaming-ct2-int8/
    ├── sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/
    └── silero_vad.onnx
```

---

## 2. Chạy thử trên máy dev (Python 3.10 – 3.12 64-bit)
Nếu máy chưa có Python, cài nhanh bằng PowerShell:
```powershell
winget install -e --id Python.Python.3.12
```
Sau đó mở terminal mới trong thư mục này:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Mở giao diện Desktop (bấm nút là chạy!)
python app_gui.py
```
Hoặc chạy bản CLI thuần:
```powershell
# Dịch trực tiếp tiếng loa livestream (Twitch / YouTube / Chzzk / SOOP) + sub nổi
python live_translator.py --source loopback --overlay --threads 4 --mt-beam 1

# Dịch 1 file video/audio ra file phụ đề .srt
python live_translator.py --source file --file test.mp4 --srt-out test.vi.srt --threads 4
```

---

## 3. Đóng gói thành app `.exe` gửi cho người khác dùng (không cần cài Python!)

### Bước A — Build bản Portable `.exe` (1 lệnh duy nhất)
```powershell
powershell -ExecutionPolicy Bypass -File .\build_exe.ps1
```
Script tự tạo `.venv` sạch, cài đúng 6 gói nhẹ (loại bỏ hoàn toàn `torch`/`transformers`/`scipy`), build ra:
- `dist\KO2VI_Translator\KO2VI_Translator.exe` + thư mục `models\` bên cạnh (~750 MB tổng).
- Bạn có thể nén cả thư mục `dist\KO2VI_Translator\` thành `.zip` gửi cho bạn bè giải nén ra bấm `KO2VI_Translator.exe` là chạy ngay!

### Bước B — Đóng gói thành 1 file cài đặt `Setup.exe` chuyên nghiệp (khuyên dùng)
1. Cài **Inno Setup 6** (miễn phí): `winget install -e --id JRSoftware.InnoSetup`
2. Mở file `installer.iss` bằng Inno Setup → bấm **Build (`Ctrl + F9`)**.
3. Nhận file cài đặt duy nhất: `installer_out\KO2VI_Translator_Setup_v2.0.exe` (~500–550 MB nhờ nén LZMA2) có sẵn icon Desktop, Start Menu và trình gỡ cài đặt!

---

## 4. Lưu ý khi phân phối cho người dùng khác
- **Tối ưu laptop chip dòng U (R5 5000U / i5-1135G7):** giữ mặc định `CPU Threads = 4` và `beam = 1`.
- **Cảnh báo Windows SmartScreen:** `.exe` tự build chưa có chứng chỉ Code Signing sẽ hiện cảnh báo xanh lần đầu mở → người dùng bấm **More info → Run anyway** (chỉ 1 lần).
- **Nếu muốn file tải về siêu nhẹ (~100 MB):** bỏ dòng chép `models/` trong `build_exe.ps1` và để app tự tải 2 file model (~590 MB) từ GitHub Release / HuggingFace ở lần mở đầu tiên.
