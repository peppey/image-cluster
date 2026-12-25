; Inno Setup – baut Windows-Installer aus dist\VisualAtlas (siehe .github/workflows/release.yml)
#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif

[Setup]
AppName=Visual Atlas
AppVersion={#AppVersion}
AppPublisher=peppey
DefaultDirName={autopf}\Visual Atlas
DefaultGroupName=Visual Atlas
OutputDir=..\..\dist
OutputBaseFilename=VisualAtlas-{#AppVersion}-windows-setup
Compression=lzma2
SolidCompression=yes
PrivilegesRequired=lowest
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayIcon={app}\VisualAtlas.exe

[Files]
Source: "..\..\dist\VisualAtlas\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{group}\Visual Atlas"; Filename: "{app}\VisualAtlas.exe"
Name: "{autodesktop}\Visual Atlas"; Filename: "{app}\VisualAtlas.exe"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "Desktop-Verknüpfung erstellen"; Flags: unchecked

[Run]
Filename: "{app}\VisualAtlas.exe"; Description: "Visual Atlas starten"; Flags: nowait postinstall skipifsilent
; Benutzerdaten (Datenordner, Konfiguration) liegen außerhalb und bleiben bei Deinstallation erhalten.
