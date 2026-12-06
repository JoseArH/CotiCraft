; CotiCraft - Instalador nativo de Windows (Inno Setup 6)
#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif

[Setup]
AppId={{8E92D6E7-7E3F-4F4A-9B9A-6D8C2B104C71}
AppName=CotiCraft
AppVersion={#AppVersion}
AppPublisher=JoseArH - CotiCraft
AppPublisherURL=https://github.com/JoseArH/CotiCraft
AppSupportURL=https://github.com/JoseArH/CotiCraft/issues
AppUpdatesURL=https://github.com/JoseArH/CotiCraft/releases
DefaultDirName={localappdata}\CotiCraft
DefaultGroupName=CotiCraft
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\installer_output
OutputBaseFilename=CotiCraft-Setup-v{#AppVersion}
SetupIconFile=..\assets\coticraft.ico
UninstallDisplayIcon={app}\assets\coticraft.ico
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes

[Languages]
Name: "spanish"; MessagesFile: "compiler:Languages\Spanish.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Crear acceso directo en el Escritorio"; GroupDescription: "Accesos directos:"

[Files]
Source: "..\VERSION"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\pyproject.toml"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\requirements.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\.env.example"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\.env.example"; DestDir: "{app}"; DestName: ".env"; Flags: onlyifdoesntexist
Source: "..\Lanzar CotiCraft.bat"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\Detener CotiCraft.bat"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\Instalar CotiCraft.bat"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\Desinstalar CotiCraft.bat"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\src\*"; DestDir: "{app}\src"; Excludes: "__pycache__,*.pyc,*.pyo"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\agents\*"; DestDir: "{app}\agents"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\schemas\*"; DestDir: "{app}\schemas"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\scripts\*"; DestDir: "{app}\scripts"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\assets\*"; DestDir: "{app}\assets"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\installer\*"; DestDir: "{app}\installer"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\samples\*"; DestDir: "{app}\samples"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\CotiCraft"; Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File ""{app}\scripts\launch.ps1"""; WorkingDir: "{app}"; IconFilename: "{app}\assets\coticraft.ico"
Name: "{group}\Detener CotiCraft"; Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\scripts\stop.ps1"""; WorkingDir: "{app}"; IconFilename: "{app}\assets\coticraft_stop.ico"
Name: "{group}\Desinstalar CotiCraft"; Filename: "{uninstallexe}"
Name: "{autodesktop}\CotiCraft"; Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File ""{app}\scripts\launch.ps1"""; WorkingDir: "{app}"; IconFilename: "{app}\assets\coticraft.ico"; Tasks: desktopicon

[Run]
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\scripts\setup_env.ps1"""; StatusMsg: "Configurando Python y dependencias de CotiCraft..."; Flags: runhidden waituntilterminated
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File ""{app}\scripts\launch.ps1"""; Description: "Iniciar CotiCraft ahora"; Flags: nowait postinstall skipifsilent

[UninstallRun]
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\scripts\stop.ps1"""; Flags: runhidden waituntilterminated; RunOnceId: "StopCotiCraft"
