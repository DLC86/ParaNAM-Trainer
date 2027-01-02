#ifndef BuildRoot
  #define BuildRoot "..\dist\ParaNAM Trainer"
#endif
#ifndef OutputRoot
  #define OutputRoot "..\installers"
#endif
#ifndef Flavor
  #define Flavor "CPU"
#endif
#ifndef AppVersion
  #error AppVersion must be supplied by packaging/build.py
#endif
[Setup]
AppId={{95150E04-60A8-43D8-A3C0-0FB244A1A128}
AppName=ParaNAM Trainer
AppVersion={#AppVersion}
VersionInfoVersion={#AppVersion}
AppPublisher=DLC86
DefaultDirName={localappdata}\Programs\ParaNAM Trainer
DefaultGroupName=ParaNAM Trainer
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#OutputRoot}
OutputBaseFilename=ParaNAM-Trainer-{#AppVersion}-Windows-x64-Setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\ParaNAM Trainer.exe
LicenseFile=..\LICENSE
CloseApplications=yes
[Files]
Source: "{#BuildRoot}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
[InstallDelete]
; Replace program libraries as a unit, including upgrades from the old CUDA bundle.
Type: filesandordirs; Name: "{app}\_internal"
[Icons]
; Use the Qt Core's AppUserModelID for the launcher shortcuts, too.
Name: "{group}\ParaNAM Trainer"; Filename: "{app}\ParaNAM Trainer.exe"; AppUserModelID: "DLC86.ParaNAMTrainer"
Name: "{autodesktop}\ParaNAM Trainer"; Filename: "{app}\ParaNAM Trainer.exe"; AppUserModelID: "DLC86.ParaNAMTrainer"; Tasks: desktopicon
[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"
[Run]
Filename: "{app}\ParaNAM Trainer Core.exe"; Parameters: "--configure-installation"; Flags: runhidden waituntilterminated; StatusMsg: "Removing obsolete GPU support..."
Filename: "{app}\ParaNAM Trainer.exe"; Description: "Launch ParaNAM Trainer"; Flags: nowait postinstall skipifsilent

