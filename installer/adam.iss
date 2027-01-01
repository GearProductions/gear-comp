; Gear Comp installer (Inno Setup), made from the portable folder by tools\package_windows.ps1 -Installer:
; ISCC /DAppVersion=<version> /DSrc=<portable folder> /O<output folder> adam.iss -> GearComp-Setup.exe
; Everything is shipped: exe, C++ runtime, Gear Comp's Python with USD, data (OCIO, Caustics, RAW).
; Per-user install (no administrator rights needed).

#ifndef AppVersion
  #define AppVersion GetDateTimeString('yyyy.mm.dd.hhnn', '', '')
#endif
#ifndef Src
  #define Src "..\Adam-install"
#endif

[Setup]
AppId={{6B0C2B53-3F7E-4E0B-9C1D-ADA4C0A0E001}
AppName=Gear Comp
AppVersion={#AppVersion}
AppPublisher=Gear Productions
DefaultDirName={localappdata}\Adam
DefaultGroupName=Gear Comp
DisableProgramGroupPage=yes
DisableDirPage=yes
PrivilegesRequired=lowest
OutputDir=..
OutputBaseFilename=GearComp-Setup
Compression=lzma2/fast
SolidCompression=no
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=yes
RestartApplications=no
UninstallDisplayIcon={app}\gear-comp.exe
SetupIconFile=..\crates\adam-view\assets\icon.ico
UninstallDisplayName=Gear Comp
ChangesAssociations=yes
WizardStyle=modern
; a signed release (tools\sign_windows.ps1): the uninstaller, which Inno Setup makes itself, is taken
; signed from this folder
#ifdef SignedUninstallerDir
SignedUninstaller=yes
SignedUninstallerDir={#SignedUninstallerDir}
#endif

[Languages]
Name: "fr"; MessagesFile: "compiler:Languages\French.isl"
Name: "en"; MessagesFile: "compiler:Default.isl"
Name: "es"; MessagesFile: "compiler:Languages\Spanish.isl"
Name: "ja"; MessagesFile: "compiler:Languages\Japanese.isl"

[CustomMessages]
en.AssocTask=Open .gcomp scenes with Gear Comp
fr.AssocTask=Ouvrir les scènes .gcomp avec Gear Comp
es.AssocTask=Abrir las escenas .gcomp con Gear Comp
ja.AssocTask=.gcomp シーンを Gear Comp で開く
en.SceneType=Gear Comp scene
fr.SceneType=Scène Gear Comp
es.SceneType=Escena de Gear Comp
ja.SceneType=Gear Comp シーン

[Tasks]
Name: "desktop"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "assoc"; Description: "{cm:AssocTask}"; GroupDescription: "{cm:AdditionalIcons}"

[InstallDelete]
Type: files; Name: "{app}\DirectML.dll"
Type: files; Name: "{app}\adam-view.exe"
Type: files; Name: "{app}\adam-render.exe"
Type: files; Name: "{app}\adam-ofx-host.exe"
Type: files; Name: "{app}\adam_view.pdb"
; shortcuts of the versions named Adam (replaced by Gear Comp's)
Type: filesandordirs; Name: "{userprograms}\Adam"
Type: files; Name: "{userdesktop}\Adam.lnk"
; and those of the versions named Gear Comper
Type: filesandordirs; Name: "{userprograms}\Gear Comper"
Type: files; Name: "{userdesktop}\Gear Comper.lnk"
; the uninstall shortcut of the builds that named it in French whatever the language
Type: files; Name: "{group}\Désinstaller Gear Comp.lnk"
; earlier versions of the shipped files: replaced whole. In data, only what this installer puts there:
; a flare library or scene converters someone added stay
Type: filesandordirs; Name: "{app}\runtime"
Type: filesandordirs; Name: "{app}\data\ocio"
Type: filesandordirs; Name: "{app}\data\caustics"
Type: files; Name: "{app}\data\cameras.xml"
Type: filesandordirs; Name: "{app}\python"

[Files]
Source: "{#Src}\gear-comp.exe"; DestDir: "{app}"; Flags: ignoreversion
; symbols: crash reports name the functions (skipped when the folder lacks it)
Source: "{#Src}\gear_comp.pdb"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
; OpenFX plug-ins run in this process, beside gear-comp.exe (a crashing plug-in leaves Gear Comp open)
Source: "{#Src}\gear-comp-ofx-host.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#Src}\*.dll"; DestDir: "{app}"; Excludes: "DirectML.dll"; Flags: ignoreversion
Source: "{#Src}\addons\*"; DestDir: "{app}\addons"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#Src}\runtime\*"; DestDir: "{app}\runtime"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#Src}\data\*"; DestDir: "{app}\data"; Flags: ignoreversion recursesubdirs createallsubdirs
; the repository's data (Caustics, AI workflows, .nk scene converters), taken from the source
; so that none is missing when the install folder is put together by hand
Source: "..\data\*"; DestDir: "{app}\data"; Excludes: "__pycache__,*.pyc"; Flags: ignoreversion recursesubdirs createallsubdirs
; the Matte node's models (SAM 2.1, ONNX: small and base_plus, ~600 MB), looked for beside the program, when
; the folder has them; otherwise the node's panel downloads them
Source: "{#Src}\models\matte\*"; DestDir: "{app}\models\matte"; Flags: ignoreversion recursesubdirs createallsubdirs skipifsourcedoesntexist
Source: "..\THIRD-PARTY-NOTICES.html"; DestDir: "{app}"; Flags: ignoreversion
; Gear Comp's licence, and those of the libraries shipped separately (gear_raw.dll: LGPL-2.1)
Source: "{#Src}\licenses\*"; DestDir: "{app}\licenses"; Flags: ignoreversion recursesubdirs createallsubdirs
; the scripts' Python package (script host, run_python, render hooks): the modules only
Source: "..\python\adam\*.py"; DestDir: "{app}\python\adam"; Flags: ignoreversion
Source: "..\python\adam\*.pyi"; DestDir: "{app}\python\adam"; Flags: ignoreversion

[Icons]
Name: "{group}\Gear Comp"; Filename: "{app}\gear-comp.exe"; WorkingDir: "{app}"
Name: "{group}\{cm:UninstallProgram,Gear Comp}"; Filename: "{uninstallexe}"
Name: "{userdesktop}\Gear Comp"; Filename: "{app}\gear-comp.exe"; WorkingDir: "{app}"; Tasks: desktop

[Registry]
Root: HKCU; Subkey: "Software\Classes\.gcomp"; ValueType: string; ValueName: ""; ValueData: "Adam.Scene"; Flags: uninsdeletevalue; Tasks: assoc
Root: HKCU; Subkey: "Software\Classes\.gearcomp"; ValueType: string; ValueName: ""; ValueData: "Adam.Scene"; Flags: uninsdeletevalue; Tasks: assoc
Root: HKCU; Subkey: "Software\Classes\.adam"; ValueType: string; ValueName: ""; ValueData: "Adam.Scene"; Flags: uninsdeletevalue; Tasks: assoc
Root: HKCU; Subkey: "Software\Classes\Adam.Scene"; ValueType: string; ValueName: ""; ValueData: "{cm:SceneType}"; Flags: uninsdeletekey; Tasks: assoc
Root: HKCU; Subkey: "Software\Classes\Adam.Scene\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\gear-comp.exe,0"; Tasks: assoc
Root: HKCU; Subkey: "Software\Classes\Adam.Scene\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\gear-comp.exe"" ""%1"""; Tasks: assoc

[Run]
Filename: "{app}\gear-comp.exe"; Description: "{cm:LaunchProgram,Gear Comp}"; Flags: nowait postinstall skipifsilent
