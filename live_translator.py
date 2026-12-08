"""
Ứng dụng CLI & Streaming Core dịch Livestream Streamer Game Hàn -> Việt thuần CPU (V4 / Model V5).

Tính năng nổi bật V4:
  - Dịch liên tục (Live Draft Rolling-Window mỗi ~0.85s) + Cắt cứng tối đa (Hard Max Cap) -> KHÔNG bao giờ phải đợi 17-25 giây!
  - 3 nguồn đầu vào:
      1) Cửa sổ riêng Windows (WASAPI Process Loopback qua proc_loopback.exe)
      2) Toàn bộ loa hệ thống Windows (WASAPI loopback qua PyAudioWPatch)
      3) Link livestream/YouTube (--source url) hoặc File Video/Audio -> .srt (--source file)
"""
import argparse
import os
import queue
import subprocess
import threading
import time
from typing import Callable, List, Optional, Tuple

import numpy as np
import soundfile as sf

from engine import (
    Ko2ViRealtimeEngine,
    SileroOnnxVAD,
    SmoothAutoGain,
    all_model_paths,
    get_app_dir,
    resample_to_16k,
    split_vad_sov,
)

AudioEvent = Optional[Tuple[np.ndarray, bool]]  # (audio_16k, is_draft) hoặc None để dừng


def _enqueue_event(audio_q: "queue.Queue[AudioEvent]", seg: np.ndarray, is_draft: bool):
    """Đẩy sự kiện âm thanh vào hàng đợi worker: bỏ qua nháp nếu worker đang bận, luôn ưu tiên câu chốt!"""
    if is_draft:
        if not audio_q.empty():
            return
        try:
            audio_q.put_nowait((seg, True))
        except queue.Full:
            pass
        return

    # Câu chốt chính thức (is_draft=False)
    if audio_q.full():
        try:
            audio_q.get_nowait()
        except queue.Empty:
            pass
    audio_q.put((seg, False))


def find_proc_loopback_exe() -> Optional[str]:
    """Tìm proc_loopback.exe cạnh app hoặc trong _internal (PyInstaller)."""
    app_dir = get_app_dir()
    cands = [
        os.path.join(app_dir, "proc_loopback.exe"),
        os.path.join(app_dir, "_internal", "proc_loopback.exe"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "proc_loopback.exe"),
    ]
    for p in cands:
        if os.path.exists(p):
            return p
    return None


def list_audio_windows() -> List[Tuple[int, str, str]]:
    """
    Liệt kê các cửa sổ ứng dụng đang mở trên Windows (dùng thuần ctypes, 0 thư viện ngoài).
    Trả về: [(pid, exe_name, window_title), ...], ưu tiên trình duyệt / trình phát video lên đầu.
    """
    if os.name != "nt":
        return []
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

    my_pid = os.getpid()
    IGNORE_EXE = {
        "explorer.exe", "shellexperiencehost.exe", "searchhost.exe",
        "textinputhost.exe", "systemsettings.exe", "applicationframehost.exe",
        "nvidia overlay.exe", "lockapp.exe", "startmenuexperiencehost.exe",
    }
    MEDIA_PRIORITY = (
        "chrome.exe", "msedge.exe", "brave.exe", "firefox.exe", "opera.exe",
        "coccoc.exe", "browser.exe", "vlc.exe", "potplayermini64.exe",
        "potplayermini.exe", "mpc-hc64.exe", "mpv.exe", "twitch.exe",
    )

    def get_exe_name(pid: int) -> str:
        h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not h:
            return ""
        try:
            buf = ctypes.create_unicode_buffer(512)
            size = wintypes.DWORD(512)
            if kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
                return os.path.basename(buf.value)
            return ""
        finally:
            kernel32.CloseHandle(h)

    def resolve_uwp_child_pid(hwnd: int, parent_pid: int) -> int:
        found_pid = [parent_pid]
        ChildProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _cb(ch_hwnd, _lp):
            cpid = wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(ch_hwnd, ctypes.byref(cpid))
            if cpid.value and cpid.value != parent_pid:
                found_pid[0] = cpid.value
                return False
            return True

        user32.EnumChildWindows(hwnd, ChildProc(_cb), 0)
        return found_pid[0]

    seen_pids = set()
    results: List[Tuple[int, str, str]] = []
    EnumProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _enum_cb(hwnd, _lp):
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if not title or title == "Program Manager":
            return True
        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        p = int(pid.value)
        if p == 0 or p == my_pid:
            return True
        exe = get_exe_name(p)
        if exe.lower() == "applicationframehost.exe":
            p = resolve_uwp_child_pid(hwnd, p)
            exe = get_exe_name(p)
        if not exe or exe.lower() in IGNORE_EXE:
            return True
        if p in seen_pids:
            return True
        seen_pids.add(p)
        results.append((p, exe, title[:70]))
        return True

    user32.EnumWindows(EnumProc(_enum_cb), 0)

    def _sort_key(item):
        _, exe, title = item
        el = exe.lower()
        prio = MEDIA_PRIORITY.index(el) if el in MEDIA_PRIORITY else 99
        return (prio, el, title.lower())

    results.sort(key=_sort_key)
    return results


def stream_from_window_pid(
    pid: int,
    label: str,
    audio_q: "queue.Queue[AudioEvent]",
    stop_ev: threading.Event,
    vad_model_path: str,
    on_status: Optional[Callable[[str], None]] = None,
    vad_threshold: float = 0.32,
    min_silence_s: float = 0.42,
    max_speech_s: float = 6.5,
    auto_gain: bool = False,
    enable_draft: bool = True,
    draft_interval_s: float = 0.85,
):
    """Bắt âm thanh riêng của 1 cửa sổ/ứng dụng (WASAPI Process Loopback qua proc_loopback.exe)."""
    helper = find_proc_loopback_exe()
    if not helper:
        raise FileNotFoundError(
            "Không tìm thấy proc_loopback.exe! Hãy chọn nguồn 'Toàn bộ loa' hoặc tải bản Release v4.0.0."
        )

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.Popen(
        [helper, "--pid", str(pid)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=creationflags,
    )
    try:
        first_line = proc.stderr.readline().decode("utf-8", errors="replace").strip()
        if not first_line.startswith("READY"):
            rest = proc.stderr.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Không bắt được âm thanh ứng dụng (PID {pid}): {first_line} {rest}")
        parts = first_line.split()
        sr = int(parts[1]) if len(parts) > 1 else 48000
        ch = int(parts[2]) if len(parts) > 2 else 2

        draft_lbl = f"LiveDraft {draft_interval_s:.2f}s" if enable_draft else "Chỉ câu chốt"
        msg = (
            f"Đang bắt riêng cửa sổ: {label} ({sr}Hz) | "
            f"{draft_lbl} • VAD={vad_threshold:.2f}, im={min_silence_s:.2f}s, cắt={max_speech_s:.1f}s"
        )
        if on_status:
            on_status(msg)
        else:
            print(msg, flush=True)

        vad = SileroOnnxVAD(
            vad_model_path,
            threshold=vad_threshold,
            min_silence_s=min_silence_s,
            min_speech_s=0.22,
            max_speech_s=max_speech_s,
            draft_interval_s=draft_interval_s,
            enable_draft=enable_draft,
        )
        agc = SmoothAutoGain() if auto_gain else None
        pending = np.zeros(0, dtype=np.float32)
        chunk_bytes = int(sr * 0.064) * ch * 4

        while not stop_ev.is_set():
            raw = proc.stdout.read(chunk_bytes)
            if not raw:
                break
            valid_len = (len(raw) // (ch * 4)) * (ch * 4)
            if valid_len == 0:
                continue
            arr = np.frombuffer(raw[:valid_len], dtype=np.float32).copy()
            if ch > 1:
                arr = arr.reshape(-1, ch).mean(axis=1)
            if sr != 16000:
                arr = resample_to_16k(arr, sr)
            if agc is not None:
                arr = agc.process(arr)
            pending = np.concatenate([pending, arr])
            while len(pending) >= 512:
                frame, pending = pending[:512], pending[512:]
                for seg, is_draft in vad.push_512_events(frame):
                    _enqueue_event(audio_q, seg, is_draft)
        for seg in vad.flush():
            _enqueue_event(audio_q, seg, False)
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def list_loopback_devices() -> List[Tuple[int, str, int, int]]:
    """Trả về danh sách thiết bị Windows WASAPI loopback: [(index, name, sr, channels), ...]."""
    import pyaudiowpatch as pyaudio

    p = pyaudio.PyAudio()
    devices: List[Tuple[int, str, int, int]] = []
    try:
        wasapi = p.get_host_api_info_by_type(pyaudio.paWASAPI)
        default_out = p.get_device_info_by_index(wasapi["defaultOutputDevice"])
        default_name = default_out.get("name", "")
        for dev in p.get_loopback_device_info_generator():
            item = (
                int(dev["index"]),
                str(dev["name"]),
                int(dev["defaultSampleRate"]),
                int(dev["maxInputChannels"]),
            )
            if default_name and default_name in item[1]:
                devices.insert(0, item)
            else:
                devices.append(item)
    finally:
        p.terminate()
    return devices


class SubtitleOverlay:
    """Cửa sổ phụ đề nổi luôn ở trên cùng (tkinter, kéo thả được, phân biệt màu Live Draft vs Câu chốt)."""

    def __init__(self, master=None, show_ko: bool = True, font_size: int = 18, alpha: float = 0.86):
        import tkinter as tk

        self._owns_root = master is None
        self.root = tk.Tk() if master is None else tk.Toplevel(master)
        self.root.title("KO2VI Live Subtitle")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", alpha)
        self.root.configure(bg="#111318")

        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        w, h = min(1120, int(sw * 0.74)), 118
        x, y = (sw - w) // 2, sh - h - 72
        self.root.geometry(f"{w}x{h}+{x}+{y}")

        self.show_ko = show_ko
        self.font_size = font_size
        self.lbl_ko = tk.Label(
            self.root,
            text="",
            fg="#9BA8C5",
            bg="#111318",
            font=("Segoe UI", max(10, font_size - 6)),
            wraplength=w - 36,
            justify="center",
        )
        if show_ko:
            self.lbl_ko.pack(pady=(8, 2))

        self.lbl_vi = tk.Label(
            self.root,
            text="Đang lắng nghe livestream tiếng Hàn...",
            fg="#FFFFFF",
            bg="#111318",
            font=("Segoe UI", font_size, "bold"),
            wraplength=w - 36,
            justify="center",
        )
        self.lbl_vi.pack(pady=(2, 8))

        self._drag = (0, 0)
        for widget in (self.root, self.lbl_ko, self.lbl_vi):
            widget.bind("<Button-1>", lambda e: setattr(self, "_drag", (e.x, e.y)))
            widget.bind("<B1-Motion>", self._on_move)
        if self._owns_root:
            self.root.bind("<Escape>", lambda e: self.root.destroy())

    def _on_move(self, e):
        nx = self.root.winfo_x() + (e.x - self._drag[0])
        ny = self.root.winfo_y() + (e.y - self._drag[1])
        self.root.geometry(f"+{nx}+{ny}")

    def set_style(self, font_size: int, alpha: float, show_ko: bool):
        self.show_ko = show_ko
        self.font_size = font_size
        self.root.attributes("-alpha", max(0.3, min(1.0, alpha)))
        self.lbl_ko.config(font=("Segoe UI", max(10, font_size - 6)))
        self.lbl_vi.config(font=("Segoe UI", font_size, "bold"))
        if show_ko and not self.lbl_ko.winfo_ismapped():
            self.lbl_ko.pack(before=self.lbl_vi, pady=(8, 2))
        elif not show_ko and self.lbl_ko.winfo_ismapped():
            self.lbl_ko.pack_forget()

    def update_text(self, ko: str, vi: str, is_draft: bool = False):
        def _apply():
            if not self.root.winfo_exists():
                return
            if is_draft:
                self.lbl_ko.config(
                    text=(f"● {ko}" if self.show_ko else ""),
                    fg="#7DD3FC",
                )
                self.lbl_vi.config(
                    text=f"{vi} …",
                    fg="#CBD5E1",
                    font=("Segoe UI", self.font_size, "italic"),
                )
            else:
                self.lbl_ko.config(
                    text=(ko if self.show_ko else ""),
                    fg="#9BA8C5",
                )
                self.lbl_vi.config(
                    text=vi,
                    fg="#FFFFFF",
                    font=("Segoe UI", self.font_size, "bold"),
                )

        self.root.after(0, _apply)

    def close(self):
        if self.root.winfo_exists():
            self.root.destroy()

    def mainloop(self):
        self.root.mainloop()


def run_worker(
    audio_q: "queue.Queue[AudioEvent]",
    engine: Ko2ViRealtimeEngine,
    on_sub: Callable[[str, str, float, float, float, bool], None],
):
    last_draft_ko = ""
    while True:
        item = audio_q.get()
        if item is None:
            break
        chunk, is_draft = item
        if len(chunk) < 3200:  # < 0.2s
            continue
        # Nếu là bản nháp nhưng đã có câu mới hơn / câu chốt đang đợi -> bỏ qua bản nháp cũ ngay lập tức!
        if is_draft and not audio_q.empty():
            continue

        res = engine.process_chunk(
            chunk,
            is_draft=is_draft,
            prev_ko=last_draft_ko if is_draft else "",
        )
        if is_draft:
            if res.vi:
                last_draft_ko = res.ko_clean
                dur = len(chunk) / 16000.0
                on_sub(res.ko_clean, res.vi, dur, res.asr_ms, res.mt_ms, True)
        else:
            last_draft_ko = ""
            if res.vi:
                dur = len(chunk) / 16000.0
                on_sub(res.ko_clean, res.vi, dur, res.asr_ms, res.mt_ms, False)


def stream_from_loopback(
    audio_q: "queue.Queue[AudioEvent]",
    stop_ev: threading.Event,
    vad_model_path: str,
    device_index: Optional[int] = None,
    on_status: Optional[Callable[[str], None]] = None,
    vad_threshold: float = 0.32,
    min_silence_s: float = 0.42,
    max_speech_s: float = 6.5,
    auto_gain: bool = False,
    enable_draft: bool = True,
    draft_interval_s: float = 0.85,
):
    """Bắt âm thanh hệ thống Windows (WASAPI loopback) qua PyAudioWPatch + Silero ONNX VAD + Live Draft."""
    import pyaudiowpatch as pyaudio

    p = pyaudio.PyAudio()
    try:
        if device_index is not None:
            target = p.get_device_info_by_index(device_index)
        else:
            wasapi = p.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_spk = p.get_device_info_by_index(wasapi["defaultOutputDevice"])
            target = default_spk
            if not target["isLoopbackDevice"]:
                for dev in p.get_loopback_device_info_generator():
                    if default_spk["name"] in dev["name"]:
                        target = dev
                        break
        sr = int(target["defaultSampleRate"])
        ch = int(target["maxInputChannels"])
        draft_lbl = f"LiveDraft {draft_interval_s:.2f}s" if enable_draft else "Chỉ câu chốt"
        msg = (
            f"Đang bắt loa: {target['name']} ({sr}Hz) | "
            f"{draft_lbl} • VAD={vad_threshold:.2f}, im={min_silence_s:.2f}s, cắt={max_speech_s:.1f}s"
        )
        if on_status:
            on_status(msg)
        else:
            print(msg, flush=True)

        vad = SileroOnnxVAD(
            vad_model_path,
            threshold=vad_threshold,
            min_silence_s=min_silence_s,
            min_speech_s=0.22,
            max_speech_s=max_speech_s,
            draft_interval_s=draft_interval_s,
            enable_draft=enable_draft,
        )
        agc = SmoothAutoGain() if auto_gain else None
        pending = np.zeros(0, dtype=np.float32)
        frames_per_buf = max(256, int(sr * 0.064))

        stream = p.open(
            format=pyaudio.paFloat32,
            channels=ch,
            rate=sr,
            frames_per_buffer=frames_per_buf,
            input=True,
            input_device_index=int(target["index"]),
        )
        try:
            while not stop_ev.is_set():
                raw = stream.read(frames_per_buf, exception_on_overflow=False)
                arr = np.frombuffer(raw, dtype=np.float32)
                if ch > 1:
                    arr = arr.reshape(-1, ch).mean(axis=1)
                if sr != 16000:
                    arr = resample_to_16k(arr, sr)
                if agc is not None:
                    arr = agc.process(arr)
                pending = np.concatenate([pending, arr])
                while len(pending) >= 512:
                    frame, pending = pending[:512], pending[512:]
                    for seg, is_draft in vad.push_512_events(frame):
                        _enqueue_event(audio_q, seg, is_draft)
            for seg in vad.flush():
                _enqueue_event(audio_q, seg, False)
        finally:
            stream.stop_stream()
            stream.close()
    finally:
        p.terminate()


def stream_from_url(
    url: str,
    audio_q: "queue.Queue[AudioEvent]",
    stop_ev: threading.Event,
    vad_model_path: str,
    enable_draft: bool = True,
):
    """Bắt luồng audio từ YouTube / Chzzk / Twitch / SOOP qua yt-dlp + ffmpeg."""
    yt = subprocess.Popen(
        ["yt-dlp", "-q", "-f", "bestaudio/best", "-o", "-", url],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    ff = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1"],
        stdin=yt.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    vad = SileroOnnxVAD(vad_model_path, enable_draft=enable_draft)
    try:
        while not stop_ev.is_set():
            raw = ff.stdout.read(512 * 4)
            if not raw or len(raw) < 512 * 4:
                break
            frame = np.frombuffer(raw, dtype=np.float32).copy()
            for seg, is_draft in vad.push_512_events(frame):
                _enqueue_event(audio_q, seg, is_draft)
    finally:
        ff.terminate()
        yt.terminate()


def translate_file(
    file_path: str,
    engine: Ko2ViRealtimeEngine,
    srt_out: str,
    on_progress: Optional[Callable[[str], None]] = None,
    vad_threshold: float = 0.32,
    min_silence_s: float = 0.42,
    max_speech_s: float = 6.5,
):
    ext = os.path.splitext(file_path)[1].lower()
    wav_tmp = None
    if ext == ".wav":
        audio, sr = sf.read(file_path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            audio = resample_to_16k(audio, sr)
    else:
        wav_tmp = file_path + ".tmp16k.wav"
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", file_path, "-vn", "-ar", "16000", "-ac", "1", wav_tmp],
            check=True,
            creationflags=creationflags,
        )
        audio, _ = sf.read(wav_tmp, dtype="float32")
        os.remove(wav_tmp)

    segs = split_vad_sov(
        audio,
        vad_model_path=engine.vad_model_path,
        threshold=vad_threshold,
        min_silence_ms=int(min_silence_s * 1000),
        min_speech_ms=220,
        max_speech_s=max_speech_s,
    )
    if on_progress:
        on_progress(f"Đã tách {len(segs)} đoạn thoại SOV-safe từ {os.path.basename(file_path)}")
    else:
        print(f"Đã tách {len(segs)} đoạn thoại SOV-safe từ {file_path}")

    def to_ts(s: float) -> str:
        h, m_ = int(s // 3600), int(s % 3600 // 60)
        sec = s % 60
        return f"{h:02d}:{m_:02d}:{int(sec):02d},{int(round((sec % 1) * 1000)) % 1000:03d}"

    t0 = time.perf_counter()
    speech_s = sum(e - s for s, e, _ in segs)
    with open(srt_out, "w", encoding="utf-8") as f:
        k = 0
        for idx, (s, e, chunk) in enumerate(segs, 1):
            res = engine.process_chunk(chunk)
            if not res.vi:
                continue
            k += 1
            f.write(f"{k}\n{to_ts(s)} --> {to_ts(e)}\n{res.vi}\n\n")
            line = f"[{idx}/{len(segs)} | {s:5.1f}-{e:5.1f}s] {res.vi}"
            if on_progress:
                on_progress(line)
            else:
                print(f"[{s:6.1f}-{e:6.1f}s] KO: {res.ko_clean}\n                VI: {res.vi}")
    elapsed = time.perf_counter() - t0
    done_msg = f"Xong {srt_out} | Thoại {speech_s:.1f}s | Xử lý {elapsed:.1f}s | RTF CPU = {elapsed/max(speech_s,1e-6):.3f}"
    if on_progress:
        on_progress(done_msg)
    else:
        print("\n" + done_msg)


def main():
    paths = all_model_paths()
    ap = argparse.ArgumentParser(description="KO->VI Gaming Livestream Translator (Pure CPU V4 / Model V5)")
    ap.add_argument("--preset", choices=["v5_turbo", "v5_pro", "v5_sensevoice", "v2_lite"], default="v5_turbo")
    ap.add_argument("--source", choices=["loopback", "url", "file"], default="loopback")
    ap.add_argument("--url", type=str, default="")
    ap.add_argument("--file", type=str, default="")
    ap.add_argument("--srt-out", type=str, default="output.vi.srt")
    ap.add_argument("--asr", choices=["conformer_kr", "sensevoice", "whisper_ko"], default=None)
    ap.add_argument("--conformer-dir", type=str, default=paths["conformer_kr"])
    ap.add_argument("--sensevoice-dir", type=str, default=paths["sensevoice"])
    ap.add_argument("--whisper-dir", type=str, default=paths["whisper_ko"])
    ap.add_argument("--vad-model", type=str, default=paths["vad"])
    ap.add_argument("--mt-dir", type=str, default=None)
    ap.add_argument("--mt-beam", type=int, default=1)
    ap.add_argument("--no-draft", action="store_true", help="Tắt bản nháp liên tục (chỉ dịch khi chốt câu)")
    ap.add_argument("--threads", type=int, default=min(6, max(4, (os.cpu_count() or 4) // 2)))
    ap.add_argument("--overlay", action="store_true", help="Hiện cửa sổ phụ đề nổi trên màn hình")
    args = ap.parse_args()

    engine = Ko2ViRealtimeEngine(
        preset=args.preset,
        mt_dir=args.mt_dir,
        asr_backend=args.asr,
        conformer_dir=args.conformer_dir,
        sensevoice_dir=args.sensevoice_dir,
        whisper_dir=args.whisper_dir,
        vad_model_path=args.vad_model,
        num_threads=args.threads,
        mt_beam=args.mt_beam,
    )

    if args.source == "file":
        translate_file(args.file, engine, args.srt_out)
        return

    overlay = SubtitleOverlay() if args.overlay else None
    audio_q: "queue.Queue[AudioEvent]" = queue.Queue(maxsize=16)
    stop_ev = threading.Event()

    def on_sub(ko: str, vi: str, dur: float, asr_ms: float, mt_ms: float, is_draft: bool):
        if is_draft:
            print(f"  [LIVE {dur:3.1f}s] {vi}", flush=True)
        else:
            print(
                f"[{dur:4.1f}s | ASR {asr_ms:4.0f}ms + MT {mt_ms:4.0f}ms] KO: {ko}\n"
                f"{' ':36}VI: {vi}\n",
                flush=True,
            )
        if overlay:
            overlay.update_text(ko, vi, is_draft=is_draft)

    wt = threading.Thread(target=run_worker, args=(audio_q, engine, on_sub), daemon=True)
    wt.start()

    if args.source == "loopback":
        cap_t = threading.Thread(
            target=stream_from_loopback,
            kwargs=dict(
                audio_q=audio_q,
                stop_ev=stop_ev,
                vad_model_path=engine.vad_model_path,
                enable_draft=not args.no_draft,
            ),
            daemon=True,
        )
    else:
        assert args.url, "Cần truyền --url khi dùng --source url"
        cap_t = threading.Thread(
            target=stream_from_url,
            args=(args.url, audio_q, stop_ev, engine.vad_model_path, not args.no_draft),
            daemon=True,
        )
    cap_t.start()

    try:
        if overlay:
            overlay.mainloop()
        else:
            print("Đang chạy dịch livestream liên tục... Nhấn Ctrl+C để dừng.")
            while cap_t.is_alive():
                time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        stop_ev.set()
        audio_q.put(None)


if __name__ == "__main__":
    main()
