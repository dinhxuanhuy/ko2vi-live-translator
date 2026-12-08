# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec đóng gói KO2VI_Translator.exe V4 / Model V5 (--onedir, KHÔNG kèm PyTorch/Transformers/SciPy).
Chạy: pyinstaller --clean --noconfirm ko2vi.spec
"""
from PyInstaller.utils.hooks import collect_all

datas = []
binaries = []
hiddenimports = [
    "pyaudiowpatch",
    "soundfile",
    "sentencepiece",
    "onnx_asr",
    "onnxruntime",
    "faster_whisper",
    "tokenizers",
    "av",
]

for pkg in ("onnx_asr", "onnxruntime", "sherpa_onnx", "ctranslate2", "faster_whisper", "tokenizers"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

a = Analysis(
    ["app_gui.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "torch",
        "torchaudio",
        "torchvision",
        "transformers",
        "scipy",
        "matplotlib",
        "pandas",
        "PIL",
        "pytest",
        "IPython",
        "jupyter",
    ],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="KO2VI_Translator",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,  # Tắt cửa sổ terminal đen khi người dùng bấm mở app
    disable_windowed_traceback=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="KO2VI_Translator",
)
