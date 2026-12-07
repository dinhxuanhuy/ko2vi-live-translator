# Build script 1-click đóng gói KO2VI_Translator.exe (thuần CPU, không cần PyTorch/Transformers)
# Yêu cầu: Python 3.10 - 3.12 (64-bit) đã cài trên Windows.
# Chạy: powershell -ExecutionPolicy Bypass -File .\build_exe.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# 1. Tìm Python thật (tránh Windows Store stub)
$py = $null
foreach ($cand in @(
    "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
    "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe",
    "$env:LOCALAPPDATA\Programs\Python\Python310\python.exe",
    "C:\Python312\python.exe",
    "C:\Python311\python.exe",
    "C:\Python310\python.exe"
)) {
    if (Test-Path $cand) { $py = $cand; break }
}
if (-not $py) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd -and ($cmd.Source -notlike "*WindowsApps*")) { $py = $cmd.Source }
}
if (-not $py) {
    Write-Host "Chua tim thay Python 3.10-3.12! Cai nhanh bang lenh:" -ForegroundColor Yellow
    Write-Host "  winget install -e --id Python.Python.3.12" -ForegroundColor Cyan
    exit 1
}
Write-Host "Dung Python: $py" -ForegroundColor Green

# 2. Tạo môi trường ảo sạch .venv để .exe không bị phình bởi thư viện thừa
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    & $py -m venv .venv
}
$vpy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
& $vpy -m pip install --upgrade pip
& $vpy -m pip install -r requirements.txt

# 3. Build .exe bằng PyInstaller
& $vpy -m PyInstaller --clean --noconfirm ko2vi.spec

# 4. Chép models/ sang cạnh file .exe để chạy portable ngay
$distDir = Join-Path $PSScriptRoot "dist\KO2VI_Translator"
if (Test-Path "models") {
    Write-Host "Dang chep models/ sang $distDir\models ..." -ForegroundColor Cyan
    Copy-Item -Recurse -Force "models" (Join-Path $distDir "models")
} else {
    Write-Warning "Chua co thu muc models/. Hay chep models/ vao $distDir\models truoc khi gui cho nguoi khac!"
}

$sizeMb = [math]::Round(((Get-ChildItem -Recurse $distDir | Measure-Object -Property Length -Sum).Sum / 1MB), 1)
Write-Host ""
Write-Host "BUILD THANH CONG!" -ForegroundColor Green
Write-Host "  File chay : $distDir\KO2VI_Translator.exe"
Write-Host "  Tong kich thuoc portable (da gom ca 2 model AI): $sizeMb MB"
Write-Host "  De dong goi thanh 1 file cai dat Setup.exe duy nhat: mo installer.iss bang Inno Setup!"
