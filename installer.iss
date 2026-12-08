; Script Inno Setup 6 tạo 1 file cài đặt duy nhất KO2VI_Translator_Setup.exe cho người dùng cuối
; Tải Inno Setup miễn phí tại: https://jrsoftware.org/isinfo.php
; Sau khi chạy .\build_exe.ps1 xong, mở file này bằng Inno Setup -> bấm Build (Ctrl+F9).

#define MyAppName "KO2VI Live Translator"
#define MyAppVersion "3.0.0"
#define MyAppPublisher "KO2VI Gaming CPU Edition"
#define MyAppExeName "KO2VI_Translator.exe"

[Setup]
AppId={{B9A84D17-9F11-4E53-B4F3-8E71D9C02F11}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={localappdata}\Programs\KO2VI_Translator
DefaultGroupName={#MyAppName}
PrivilegesRequired=lowest
OutputDir=installer_out
OutputBaseFilename=KO2VI_Translator_Setup_v{#MyAppVersion}
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Additional icons:"

[Files]
Source: "dist\KO2VI_Translator\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName}"; Flags: nowait postinstall skipifsilent
