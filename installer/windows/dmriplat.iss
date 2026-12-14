; Inno Setup script for the dmriplat Windows installer. Built by build.ps1, which passes
; AppVersion, SourceDir (the private Python with dmriplat) and OutDir.
;
; Installs for the current user only (no administrator rights), in
; %LOCALAPPDATA%\Programs\dmriplat, with a Start-menu and (optional) desktop icon that run
; "pythonw -m dmriplat.gui.launch". The workspace (~\dmriplat_workspace) and the models
; (~\.dmriplat) are the user's data: uninstalling keeps them.
;
; Command-line options of the built installer, besides Inno Setup's own (/VERYSILENT ...):
;   /NOMODELS=1   do not download the models and atlases (used by the automatic build test)

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef SourceDir
  #define SourceDir "build\app"
#endif
#ifndef OutDir
  #define OutDir "dist"
#endif

[Setup]
AppId={{8C3E0F7A-5B2D-4E61-9A7C-2F4D1B6E9A10}
AppName=dmriplat
AppVersion={#AppVersion}
AppVerName=dmriplat {#AppVersion}
AppPublisher=the dmriplat authors
AppPublisherURL=https://github.com/mohammadhadiaarabi/dmriplat
AppSupportURL=https://github.com/mohammadhadiaarabi/dmriplat/issues
DefaultDirName={localappdata}\Programs\dmriplat
DefaultGroupName=dmriplat
DisableProgramGroupPage=yes
DisableDirPage=yes
PrivilegesRequired=lowest
OutputDir={#OutDir}
OutputBaseFilename=dmriplat-{#AppVersion}-Windows-setup
SetupIconFile=dmriplat.ico
UninstallDisplayIcon={app}\dmriplat.ico
UninstallDisplayName=dmriplat {#AppVersion}
LicenseFile=..\..\LICENSE.md
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
WizardStyle=modern
CloseApplications=no

[Tasks]
Name: "desktopicon"; Description: "Put a dmriplat icon on the desktop"
Name: "synb0"; Description: "Also download Synb0 (distortion correction for scans without a reverse phase-encoded image; about 300 MB)"; Flags: unchecked

[InstallDelete]
; an upgrade starts from a clean Python, so libraries from an older version do not linger
Type: filesandordirs; Name: "{app}\python"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{group}\dmriplat"; Filename: "{app}\python\pythonw.exe"; Parameters: "-m dmriplat.gui.launch"; WorkingDir: "{%USERPROFILE}"; IconFilename: "{app}\dmriplat.ico"; Comment: "Diffusion MRI analysis"
Name: "{group}\Uninstall dmriplat"; Filename: "{uninstallexe}"
Name: "{userdesktop}\dmriplat"; Filename: "{app}\python\pythonw.exe"; Parameters: "-m dmriplat.gui.launch"; WorkingDir: "{%USERPROFILE}"; IconFilename: "{app}\dmriplat.ico"; Comment: "Diffusion MRI analysis"; Tasks: desktopicon

[Run]
Filename: "{app}\python\python.exe"; Parameters: "-m dmriplat.synb0.models install all"; StatusMsg: "Downloading atlases, templates and the TractSeg network (about 450 MB, only the first time; a few minutes)..."; Flags: runhidden waituntilterminated; Check: WantModels
Filename: "{app}\python\python.exe"; Parameters: "-m dmriplat.synb0.models install synb0"; StatusMsg: "Downloading Synb0 (a few minutes)..."; Flags: runhidden waituntilterminated; Tasks: synb0; Check: WantModels
Filename: "{app}\python\pythonw.exe"; Parameters: "-m dmriplat.gui.launch"; Description: "Open dmriplat now"; Flags: postinstall nowait skipifsilent

[UninstallDelete]
; libraries added later from the app's Models tab live here too
Type: filesandordirs; Name: "{app}\python"

[Code]
function WantModels(): Boolean;
begin
  Result := ExpandConstant('{param:NOMODELS|0}') <> '1';
end;

{ Ask a running dmriplat to stop (the app's Quit button does the same). It refuses while a
  job is running, so an analysis is never killed by an upgrade. }
function StopRunningApp(var Msg: String): Boolean;
var
  Http: Variant;
begin
  Result := True;
  try
    Http := CreateOleObject('WinHttp.WinHttpRequest.5.1');
    Http.SetTimeouts(1000, 1000, 3000, 5000);
    Http.Open('POST', 'http://127.0.0.1:8765/api/shutdown', False);
    Http.SetRequestHeader('Content-Type', 'application/json');
    Http.Send('{}');
    if Http.Status = 409 then
    begin
      Result := False;
      Msg := 'dmriplat is running an analysis right now.' + #13#10 + #13#10 +
             'Wait until it has finished (Jobs tab), or cancel it, then run this again.';
    end
    else
      Sleep(3000);   { let it close its files }
  except
    { nothing is listening: dmriplat is not running }
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Msg: String;
begin
  Result := '';
  if not StopRunningApp(Msg) then
    Result := Msg;
end;

function InitializeUninstall(): Boolean;
var
  Msg: String;
begin
  Result := StopRunningApp(Msg);
  if not Result then
    MsgBox(Msg, mbError, MB_OK);
end;
