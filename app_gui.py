"""
KO2VI Gaming Livestream Translator V4 — Windows Desktop App (GUI, thuần CPU, Zero-PyTorch).
Model Chính V5 (Mega-Corpus 243k chống overfit: OPUS Human + Hunyuan-7B + Qwen3-14B Esports/LCK/Vlog):
  - V5-Turbo (Khuyên dùng) : Conformer-CTC-Medium-KR (198MB) + NLLB-1.3B v5-Turbo 24/12 (836MB) — Dịch liên tục Live Draft!
  - V5-Pro                 : Conformer-CTC-Medium-KR (198MB) + NLLB-1.3B v5-Full  24/24 (1.14GB) — Kỷ lục 24.44 BLEU / 46.69 chrF!
  - V5-SenseVoice          : SenseVoiceSmall INT8 + NLLB-1.3B v5-Turbo (Dự phòng đa ngôn ngữ Hàn/Anh)
  - V2-Lite                : SenseVoiceSmall INT8 + NLLB-600M v2 (Máy yếu / RAM < 1.5GB)
"""
import gc
import os
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import List, Optional, Tuple

from engine import PRESET_SPECS, Ko2ViRealtimeEngine, get_app_dir
from live_translator import (
    AudioEvent,
    SubtitleOverlay,
    find_proc_loopback_exe,
    list_audio_windows,
    list_loopback_devices,
    run_worker,
    stream_from_loopback,
    stream_from_window_pid,
    translate_file,
)
from model_downloader import DEFAULT_HF_REPO, download_models_from_hf, models_ready


class Ko2ViDesktopApp:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("KO2VI Live Translator V4 — Gaming CPU Edition (Model V5)")
        self.root.geometry("870x710")
        self.root.minsize(780, 610)
        self.root.configure(bg="#141821")

        self.engine: Optional[Ko2ViRealtimeEngine] = None
        self.loaded_preset: Optional[str] = None
        self.loaded_threads: Optional[int] = None
        self.overlay: Optional[SubtitleOverlay] = None
        self.audio_q: Optional["queue.Queue[AudioEvent]"] = None
        self.stop_ev: Optional[threading.Event] = None
        self.running = False
        self.sources: List[Tuple[str, int, str]] = []
        self.preset_keys = ["v5_turbo", "v5_pro", "v5_sensevoice", "v2_lite"]

        self._build_ui()
        self._refresh_devices()
        self._check_models_on_startup()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _selected_preset(self) -> str:
        idx = self.preset_combo.current()
        return self.preset_keys[max(0, idx)]

    def _build_ui(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TFrame", background="#141821")
        style.configure("TLabel", background="#141821", foreground="#E6ECF8", font=("Segoe UI", 10))
        style.configure("Header.TLabel", background="#141821", foreground="#FFFFFF", font=("Segoe UI", 14, "bold"))
        style.configure("Sub.TLabel", background="#141821", foreground="#96A4C2", font=("Segoe UI", 9))

        top = ttk.Frame(self.root, padding=(16, 12, 16, 6))
        top.pack(fill="x")
        ttk.Label(top, text="KO → VI Gaming Livestream Translator V4 (Thuần CPU)", style="Header.TLabel").pack(anchor="w")
        ttk.Label(
            top,
            text="Conformer-KR (5.89% CER) + NLLB-1.3B V5 (243k Esports/LCK/Đời sống) • Dịch liên tục Live Draft • Bắt riêng cửa sổ",
            style="Sub.TLabel",
        ).pack(anchor="w", pady=(2, 0))

        # --- Chọn cấu hình chất lượng (Preset V5-Turbo / V5-Pro / V5-SenseVoice / V2-Lite) ---
        p_frame = ttk.Frame(self.root, padding=(16, 4))
        p_frame.pack(fill="x")
        ttk.Label(p_frame, text="Chế độ Model AI (tự động tải model tương ứng khi bấm Bắt đầu):").pack(anchor="w")
        self.preset_var = tk.StringVar()
        self.preset_combo = ttk.Combobox(
            p_frame,
            textvariable=self.preset_var,
            state="readonly",
            values=[PRESET_SPECS[k]["label"] for k in self.preset_keys],
            width=78,
        )
        self.preset_combo.current(0)  # Mặc định V5-Turbo (Model Chính siêu nhanh & mượt)
        self.preset_combo.bind("<<ComboboxSelected>>", lambda _: self._check_models_on_startup())
        self.preset_combo.pack(fill="x", pady=(3, 0))

        # --- Khung chọn cửa sổ phát tiếng hoặc loa hệ thống ---
        dev_frame = ttk.Frame(self.root, padding=(16, 6))
        dev_frame.pack(fill="x")
        ttk.Label(dev_frame, text="Nguồn âm thanh (Chọn riêng Cửa sổ ứng dụng hoặc Toàn bộ loa):").pack(anchor="w")
        dev_row = ttk.Frame(dev_frame)
        dev_row.pack(fill="x", pady=(4, 0))
        self.dev_var = tk.StringVar()
        self.dev_combo = ttk.Combobox(dev_row, textvariable=self.dev_var, state="readonly", width=72)
        self.dev_combo.pack(side="left", fill="x", expand=True)
        tk.Button(
            dev_row, text="Làm mới", command=self._refresh_devices,
            bg="#263044", fg="#FFFFFF", relief="flat", padx=10, pady=3
        ).pack(side="left", padx=(8, 0))
        ttk.Label(
            dev_frame,
            text="💡 Chọn 🪟 [chrome.exe / msedge.exe / vlc.exe] để chỉ dịch đúng ứng dụng đó (tách sạch tiếng game & Discord!).",
            style="Sub.TLabel",
        ).pack(anchor="w", pady=(3, 0))

        # --- Khung cấu hình CPU, Sub, Live Draft & VAD ---
        cfg = ttk.Frame(self.root, padding=(16, 6))
        cfg.pack(fill="x")

        ttk.Label(cfg, text="CPU Threads:").grid(row=0, column=0, sticky="w")
        self.threads_var = tk.IntVar(value=min(6, max(4, (os.cpu_count() or 4) // 2)))
        tk.Spinbox(
            cfg, from_=1, to=max(2, os.cpu_count() or 8), textvariable=self.threads_var,
            width=5, bg="#1E2534", fg="#FFFFFF", insertbackground="#FFFFFF"
        ).grid(row=0, column=1, sticky="w", padx=(6, 16))

        ttk.Label(cfg, text="Chế độ dịch:").grid(row=0, column=2, sticky="w")
        self.beam_var = tk.IntVar(value=1)
        tk.Radiobutton(
            cfg, text="Nhanh (beam=1)", variable=self.beam_var, value=1,
            command=self._on_beam_change, bg="#141821", fg="#E6ECF8", selectcolor="#1E2534",
            activebackground="#141821", activeforeground="#FFFFFF"
        ).grid(row=0, column=3, sticky="w", padx=(4, 8))
        tk.Radiobutton(
            cfg, text="Mượt (beam=2)", variable=self.beam_var, value=2,
            command=self._on_beam_change, bg="#141821", fg="#E6ECF8", selectcolor="#1E2534",
            activebackground="#141821", activeforeground="#FFFFFF"
        ).grid(row=0, column=4, sticky="w", padx=(0, 12))

        self.show_ko_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            cfg, text="Hiện dòng tiếng Hàn", variable=self.show_ko_var,
            command=self._on_style_change, bg="#141821", fg="#E6ECF8", selectcolor="#1E2534",
            activebackground="#141821", activeforeground="#FFFFFF"
        ).grid(row=0, column=5, sticky="w")

        ttk.Label(cfg, text="Cỡ chữ sub:").grid(row=1, column=0, sticky="w", pady=(8, 0))
        self.font_var = tk.IntVar(value=18)
        tk.Scale(
            cfg, from_=12, to=28, orient="horizontal", variable=self.font_var,
            command=lambda _: self._on_style_change(), length=120,
            bg="#141821", fg="#E6ECF8", highlightthickness=0, troughcolor="#263044"
        ).grid(row=1, column=1, columnspan=2, sticky="w", pady=(4, 0))

        ttk.Label(cfg, text="Độ rõ nền:").grid(row=1, column=3, sticky="e", pady=(8, 0), padx=(0, 6))
        self.alpha_var = tk.DoubleVar(value=0.86)
        tk.Scale(
            cfg, from_=0.4, to=1.0, resolution=0.05, orient="horizontal", variable=self.alpha_var,
            command=lambda _: self._on_style_change(), length=120,
            bg="#141821", fg="#E6ECF8", highlightthickness=0, troughcolor="#263044"
        ).grid(row=1, column=4, sticky="w", pady=(4, 0))

        self.live_draft_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            cfg, text="⚡ Dịch liên tục (Live Draft)", variable=self.live_draft_var,
            bg="#141821", fg="#7DD3FC", selectcolor="#1E2534",
            activebackground="#141821", activeforeground="#FFFFFF"
        ).grid(row=1, column=5, sticky="w", pady=(8, 0))

        ttk.Label(cfg, text="Ngưỡng nghe VAD:").grid(row=2, column=0, sticky="w", pady=(8, 0))
        self.vad_thr_var = tk.DoubleVar(value=0.32)
        tk.Scale(
            cfg, from_=0.12, to=0.65, resolution=0.02, orient="horizontal", variable=self.vad_thr_var,
            length=120, bg="#141821", fg="#E6ECF8", highlightthickness=0, troughcolor="#263044"
        ).grid(row=2, column=1, columnspan=2, sticky="w", pady=(4, 0))

        ttk.Label(cfg, text="Ngắt câu sau im (s):").grid(row=2, column=3, sticky="e", pady=(8, 0), padx=(0, 6))
        self.min_sil_var = tk.DoubleVar(value=0.42)
        tk.Spinbox(
            cfg, from_=0.25, to=1.50, increment=0.05, textvariable=self.min_sil_var,
            width=5, format="%.2f", bg="#1E2534", fg="#FFFFFF", insertbackground="#FFFFFF"
        ).grid(row=2, column=4, sticky="w", pady=(8, 0))

        self.auto_gain_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            cfg, text="Kích âm mượt (khi loa nhỏ)", variable=self.auto_gain_var,
            bg="#141821", fg="#E6ECF8", selectcolor="#1E2534",
            activebackground="#141821", activeforeground="#FFFFFF"
        ).grid(row=2, column=5, sticky="w", pady=(8, 0))

        ttk.Label(cfg, text="Cắt tối đa (giây):").grid(row=3, column=0, sticky="w", pady=(6, 0))
        self.max_sp_var = tk.DoubleVar(value=6.5)
        tk.Spinbox(
            cfg, from_=3.0, to=12.0, increment=0.5, textvariable=self.max_sp_var,
            width=5, format="%.1f", bg="#1E2534", fg="#FFFFFF", insertbackground="#FFFFFF"
        ).grid(row=3, column=1, sticky="w", padx=(6, 0), pady=(6, 0))

        ttk.Label(
            cfg,
            text="(Live Draft hiện chữ xám nghiêng cập nhật mỗi ~0.85s khi đang nói, chốt trắng ngay khi ngừng hoặc chạm mốc cắt)",
            style="Sub.TLabel",
        ).grid(row=3, column=2, columnspan=4, sticky="w", padx=(8, 0), pady=(6, 0))

        # --- Nút điều khiển chính ---
        btns = ttk.Frame(self.root, padding=(16, 8))
        btns.pack(fill="x")
        self.btn_start = tk.Button(
            btns, text="▶  Bắt đầu dịch Livestream (Hiện Sub nổi)", command=self.toggle_live,
            bg="#22C55E", fg="#08120B", font=("Segoe UI", 11, "bold"),
            relief="flat", padx=18, pady=8, cursor="hand2"
        )
        self.btn_start.pack(side="left")

        self.btn_file = tk.Button(
            btns, text="📄 Dịch file Video/Audio → .srt", command=self.on_translate_file,
            bg="#3B82F6", fg="#FFFFFF", font=("Segoe UI", 10, "bold"),
            relief="flat", padx=14, pady=8, cursor="hand2"
        )
        self.btn_file.pack(side="left", padx=(10, 0))

        tk.Button(
            btns, text="📂 Mở thư mục app", command=lambda: os.startfile(get_app_dir()),
            bg="#263044", fg="#FFFFFF", font=("Segoe UI", 10),
            relief="flat", padx=12, pady=8, cursor="hand2"
        ).pack(side="right")

        # --- Lịch sử phụ đề ---
        log_frame = ttk.Frame(self.root, padding=(16, 4, 16, 8))
        log_frame.pack(fill="both", expand=True)
        ttk.Label(log_frame, text="Lịch sử phụ đề đã chốt (kéo thanh sub nổi trên màn hình bằng chuột trái):").pack(anchor="w")
        self.log_box = scrolledtext.ScrolledText(
            log_frame, wrap="word", bg="#0D1017", fg="#E6ECF8",
            font=("Consolas", 10), relief="flat", padx=10, pady=8
        )
        self.log_box.pack(fill="both", expand=True, pady=(4, 0))
        self.log_box.configure(state="disabled")

        # --- Thanh tiến trình tải model & trạng thái ---
        self.progress = ttk.Progressbar(self.root, mode="determinate", maximum=100)
        self.progress.pack(fill="x", side="bottom")
        self.status_var = tk.StringVar(value="Sẵn sàng.")
        status_bar = tk.Label(
            self.root, textvariable=self.status_var, anchor="w",
            bg="#0D1017", fg="#94A3B8", font=("Segoe UI", 9), padx=14, pady=6
        )
        status_bar.pack(fill="x", side="bottom")

    def _log(self, msg: str):
        def _append():
            self.log_box.configure(state="normal")
            self.log_box.insert("end", msg + "\n")
            self.log_box.see("end")
            self.log_box.configure(state="disabled")

        self.root.after(0, _append)

    def _set_status(self, msg: str):
        self.root.after(0, lambda: self.status_var.set(msg))

    def _refresh_devices(self):
        self.sources = []
        names: List[str] = []
        if find_proc_loopback_exe() is not None:
            try:
                for pid, exe, title in list_audio_windows():
                    lbl = f"🪟 [{exe}] {title} (PID {pid})"
                    self.sources.append(("window", pid, f"[{exe}] {title}"))
                    names.append(lbl)
            except Exception as e:
                self._log(f"⚠️ Không đọc được danh sách cửa sổ Windows: {e}")

        try:
            for idx, name, sr, _ in list_loopback_devices():
                lbl = f"🔊 [Toàn bộ loa] {name} ({sr}Hz)"
                self.sources.append(("speaker", idx, name))
                names.append(lbl)
        except Exception as e:
            self._log(f"⚠️ Không đọc được thiết bị âm thanh WASAPI: {e}")

        self.dev_combo["values"] = names
        if names:
            self.dev_combo.current(0)

    def _check_models_on_startup(self):
        preset = self._selected_preset()
        if not models_ready(preset):
            self._set_status(f"ℹ️ Chế độ [{preset}] chưa có đủ model — bấm Bắt đầu sẽ tự tải từ HuggingFace ({DEFAULT_HF_REPO}).")
        else:
            self._set_status(f"✅ Model cho chế độ [{preset}] đã sẵn sàng trên máy!")

    def _ensure_engine(self) -> bool:
        preset = self._selected_preset()
        threads = int(self.threads_var.get())
        if self.engine is not None and self.loaded_preset == preset and self.loaded_threads == threads:
            self.engine.set_beam(int(self.beam_var.get()))
            return True

        if not models_ready(preset):
            self._log(f"⬇ Bắt đầu tải model AI cho chế độ [{preset}] từ HuggingFace: {DEFAULT_HF_REPO}")
            try:
                def _on_dl(msg: str, pct: float):
                    self._set_status(msg)
                    self.root.after(0, lambda p=pct: self.progress.configure(value=p))

                download_models_from_hf(DEFAULT_HF_REPO, preset=preset, on_progress=_on_dl)
                self._log(f"✅ Đã tải xong model cho chế độ [{preset}]!")
            except Exception as e:
                self._set_status(f"❌ Lỗi tải model từ HuggingFace: {e}")
                self.root.after(0, lambda err=str(e): messagebox.showerror("Lỗi tải model", err))
                return False

        if self.engine is not None:
            self.engine = None
            gc.collect()

        self._set_status(f"⏳ Đang nạp model AI [{preset}] vào RAM...")
        self._log(f"⏳ Đang nạp {PRESET_SPECS[preset]['label']}...")
        try:
            self.engine = Ko2ViRealtimeEngine(
                preset=preset,
                num_threads=threads,
                mt_beam=int(self.beam_var.get()),
            )
            self.loaded_preset = preset
            self.loaded_threads = threads
            self._set_status(f"✅ Nạp xong [{preset}]! Đang chạy thuần CPU ({threads} threads).")
            self._log(f"✅ Sẵn sàng! Preset={preset}, ASR={self.engine.asr_backend}, Threads={threads}, Beam={self.engine.mt.beam_size}")
            return True
        except Exception as e:
            self._set_status(f"❌ Lỗi nạp model: {e}")
            self.root.after(0, lambda err=str(e): messagebox.showerror("Lỗi nạp model", err))
            return False

    def _on_beam_change(self):
        if self.engine is not None:
            self.engine.set_beam(int(self.beam_var.get()))

    def _on_style_change(self):
        if self.overlay is not None:
            self.overlay.set_style(
                font_size=int(self.font_var.get()),
                alpha=float(self.alpha_var.get()),
                show_ko=bool(self.show_ko_var.get()),
            )

    def toggle_live(self):
        if self.running:
            self.stop_live()
        else:
            self.start_live()

    def start_live(self):
        if not self.sources:
            messagebox.showwarning("Chưa có nguồn âm thanh", "Không tìm thấy cửa sổ hoặc thiết bị loa nào.")
            return
        sel = self.dev_combo.current()
        src_kind, src_id, src_label = self.sources[max(0, sel)]
        self.btn_start.configure(state="disabled", text="⏳ Đang tải/nạp model...")

        def _boot():
            if not self._ensure_engine():
                self.root.after(0, lambda: self.btn_start.configure(state="normal", text="▶  Bắt đầu dịch Livestream (Hiện Sub nổi)"))
                return
            self.root.after(0, lambda: self._launch_streams(src_kind, src_id, src_label))

        threading.Thread(target=_boot, daemon=True).start()

    def _launch_streams(self, src_kind: str, src_id: int, src_label: str):
        self.running = True
        self.audio_q = queue.Queue(maxsize=16)
        self.stop_ev = threading.Event()
        self.overlay = SubtitleOverlay(
            master=self.root,
            show_ko=bool(self.show_ko_var.get()),
            font_size=int(self.font_var.get()),
            alpha=float(self.alpha_var.get()),
        )

        def on_sub(ko: str, vi: str, dur: float, asr_ms: float, mt_ms: float, is_draft: bool):
            if self.overlay:
                self.overlay.update_text(ko, vi, is_draft=is_draft)
            if is_draft:
                self._set_status(f"● Live ({dur:.1f}s | {asr_ms:.0f}+{mt_ms:.0f}ms): {vi[:95]}")
            else:
                self._log(f"[{dur:4.1f}s | ASR {asr_ms:3.0f}ms + MT {mt_ms:3.0f}ms] KO: {ko}\n{' ':31}VI: {vi}\n")

        vad_thr = float(self.vad_thr_var.get())
        min_sil = float(self.min_sil_var.get())
        max_sp = float(self.max_sp_var.get())
        use_gain = bool(self.auto_gain_var.get())
        use_draft = bool(self.live_draft_var.get())

        def _capture_wrapper():
            try:
                if src_kind == "window":
                    stream_from_window_pid(
                        src_id, src_label, self.audio_q, self.stop_ev,
                        self.engine.vad_model_path, self._set_status,
                        vad_thr, min_sil, max_sp, use_gain,
                        enable_draft=use_draft, draft_interval_s=0.85,
                    )
                else:
                    stream_from_loopback(
                        self.audio_q, self.stop_ev, self.engine.vad_model_path,
                        src_id, self._set_status, vad_thr, min_sil, max_sp, use_gain,
                        enable_draft=use_draft, draft_interval_s=0.85,
                    )
            except Exception as e:
                self._log(f"❌ Lỗi bắt âm thanh: {e}")
                self._set_status(f"❌ Lỗi bắt âm thanh: {e}")
                self.root.after(0, lambda err=str(e): messagebox.showerror("Lỗi bắt âm thanh", err))
                self.root.after(0, self.stop_live)

        threading.Thread(target=run_worker, args=(self.audio_q, self.engine, on_sub), daemon=True).start()
        threading.Thread(target=_capture_wrapper, daemon=True).start()

        self.btn_start.configure(
            state="normal", text="⏹  Dừng dịch Livestream", bg="#EF4444", fg="#FFFFFF"
        )

    def stop_live(self):
        self.running = False
        if self.stop_ev:
            self.stop_ev.set()
        if self.audio_q:
            try:
                self.audio_q.put_nowait(None)
            except Exception:
                pass
        if self.overlay:
            self.overlay.close()
            self.overlay = None
        self.btn_start.configure(
            state="normal", text="▶  Bắt đầu dịch Livestream (Hiện Sub nổi)", bg="#22C55E", fg="#08120B"
        )
        self._set_status("Đã dừng dịch livestream.")

    def on_translate_file(self):
        fp = filedialog.askopenfilename(
            title="Chọn file Video / Audio tiếng Hàn",
            filetypes=[("Media files", "*.mp4 *.mkv *.webm *.mov *.wav *.mp3 *.m4a"), ("All files", "*.*")],
        )
        if not fp:
            return
        srt_out = os.path.splitext(fp)[0] + ".vi.srt"
        self.btn_file.configure(state="disabled")

        def _work():
            try:
                if not self._ensure_engine():
                    return
                self._set_status(f"⏳ Đang dịch file {os.path.basename(fp)}...")
                translate_file(
                    fp, self.engine, srt_out, on_progress=self._log,
                    vad_threshold=float(self.vad_thr_var.get()),
                    min_silence_s=float(self.min_sil_var.get()),
                    max_speech_s=float(self.max_sp_var.get()),
                )
                self._set_status(f"✅ Đã xuất phụ đề: {srt_out}")
                self.root.after(0, lambda: messagebox.showinfo("Hoàn tất", f"Đã xuất phụ đề tiếng Việt:\n{srt_out}"))
            except Exception as e:
                self._log(f"❌ Lỗi dịch file: {e}")
                self.root.after(0, lambda err=str(e): messagebox.showerror("Lỗi dịch file", err))
            finally:
                self.root.after(0, lambda: self.btn_file.configure(state="normal"))

        threading.Thread(target=_work, daemon=True).start()

    def _on_close(self):
        self.stop_live()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    Ko2ViDesktopApp().run()
