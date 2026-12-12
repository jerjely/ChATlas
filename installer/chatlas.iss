; Inno Setup script for the ChATlas Windows installer. Per-user install, no admin rights needed.
; A new version installs over the previous one (same AppId): the old program files are removed first,
; the data folder (%USERPROFILE%\ChATlas: settings, mesh cache, outputs) is never touched.
; Built in CI:  iscc /DMyVersion=1.2.3 /DEnvDir=<packed conda env> installer\chatlas.iss
#ifndef MyVersion
  #define MyVersion "0.0.0"
#endif
#ifndef EnvDir
  #define EnvDir "..\dist\env"
#endif

[Setup]
AppId={{5C3E9A71-2B84-4F0D-A6C1-7E2D9B4F8A13}
AppName=ChATlas
AppVersion={#MyVersion}
AppVerName=ChATlas {#MyVersion}
AppPublisher=Gergely Szarka
AppPublisherURL=https://github.com/jerjely/ChATlas
DefaultDirName={autopf}\ChATlas
; the folder is wiped on upgrade, so don't let it be pointed at a folder with other things in it
DisableDirPage=yes
UsePreviousAppDir=yes
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\dist
OutputBaseFilename=ChATlas-{#MyVersion}-Windows-x86_64
SetupIconFile=..\chatlas\assets\chatlas.ico
UninstallDisplayIcon={app}\chatlas.ico
UninstallDisplayName=ChATlas
Compression=lzma2/normal
SolidCompression=yes
LZMANumBlockThreads=4
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
LicenseFile=..\LICENSE
CloseApplications=yes

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"

[InstallDelete]
; upgrade: remove the previous version's files before copying the new ones (no stale packages left behind)
Type: filesandordirs; Name: "{app}\*"

[Dirs]
Name: "{%USERPROFILE}\ChATlas"; Flags: uninsneveruninstall

[Files]
Source: "{#EnvDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\ChATlas"; Filename: "{app}\pythonw.exe"; Parameters: "-s -m chatlas"; WorkingDir: "{%USERPROFILE}\ChATlas"; IconFilename: "{app}\chatlas.ico"; Comment: "ChATlas - retina connectome explorer"
Name: "{autodesktop}\ChATlas"; Filename: "{app}\pythonw.exe"; Parameters: "-s -m chatlas"; WorkingDir: "{%USERPROFILE}\ChATlas"; IconFilename: "{app}\chatlas.ico"; Comment: "ChATlas - retina connectome explorer"; Tasks: desktopicon

[Run]
; conda-pack: rewrite the build machine's paths inside the environment to this folder
Filename: "{app}\Scripts\conda-unpack.exe"; WorkingDir: "{app}"; StatusMsg: "Finishing the Python environment..."; Flags: runhidden waituntilterminated
Filename: "{app}\pythonw.exe"; Parameters: "-s -m chatlas"; WorkingDir: "{%USERPROFILE}\ChATlas"; Description: "Start ChATlas"; Flags: nowait postinstall skipifsilent
; ChATlas's "Update now" runs this installer silently with /RESTARTAPP: then the new version starts by itself.
; (A plain silent install, e.g. the CI smoke test, does not start it.)
Filename: "{app}\pythonw.exe"; Parameters: "-s -m chatlas"; WorkingDir: "{%USERPROFILE}\ChATlas"; Flags: nowait; Check: RestartRequested

[UninstallDelete]
Type: filesandordirs; Name: "{app}"

[Code]
function RestartRequested(): Boolean;
begin
  Result := Pos('/RESTARTAPP', UpperCase(GetCmdTail())) > 0;
end;

{ Versions up to 1.6.x were installed with a different installer into %USERPROFILE%\ChATlas-app.
  Remove that copy (and its shortcuts) so only this one is left. }
procedure RemoveOldInstall();
var
  Old, Bat: String;
  Code: Integer;
begin
  Old := ExpandConstant('{%USERPROFILE}\ChATlas-app');
  if FileExists(Old + '\Uninstall-ChATlas.exe') then
  begin
    { _?= runs the uninstaller in place and waits for it }
    Exec(Old + '\Uninstall-ChATlas.exe', '/S _?=' + Old, '', SW_HIDE, ewWaitUntilTerminated, Code);
  end;
  if DirExists(Old) then
    DelTree(Old, True, True, True);
  DeleteFile(ExpandConstant('{userdesktop}\ChATlas.lnk'));
  DeleteFile(ExpandConstant('{userprograms}\ChATlas.lnk'));
  { the old script installer's launcher: point it at this installation }
  Bat := ExpandConstant('{%USERPROFILE}\ChATlas\ChATlas.bat');
  if FileExists(Bat) then
    SaveStringToFile(Bat, '@echo off' + #13#10 + 'start "" "' + ExpandConstant('{app}') + '\pythonw.exe" -s -m chatlas' + #13#10, False);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssInstall then
    RemoveOldInstall();
end;
