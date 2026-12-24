#ifndef MyAppVersion
  #define MyAppVersion "0.1.0"
#endif

#define MyAppName "mini-llm"
#define MyAppPublisher "mini-llm contributors"
#define MyAppExeName "mini-llm.exe"

[Setup]
AppId={{8F54A3E1-912C-4D7A-B1B8-34C2F9A0E101}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={localappdata}\Programs\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ChangesEnvironment=yes
OutputDir=..\dist
OutputBaseFilename=mini-llm-setup-v{#MyAppVersion}-win64-cuda
Compression=lzma2/max
SolidCompression=yes
ArchitecturesInstallIn64BitMode=x64compatible
WizardStyle=modern

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "addtopath"; Description: "Add mini-llm to User PATH (recommended)"; Flags: checkedonce

[Files]
Source: "..\dist\staging\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\mini-llm Doctor"; Filename: "powershell.exe"; Parameters: "-NoExit -Command ""& '{app}\{#MyAppExeName}' doctor"""
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"

[Code]
procedure AddToUserPath(Dir: string);
var
  OldPath, CheckPath, CheckDir: string;
begin
  if not RegQueryStringValue(HKCU, 'Environment', 'Path', OldPath) then
    OldPath := '';
  CheckPath := ';' + Uppercase(OldPath) + ';';
  CheckDir := ';' + Uppercase(Dir) + ';';
  if Pos(CheckDir, CheckPath) > 0 then
    Exit;
  if (OldPath <> '') and (OldPath[Length(OldPath)] <> ';') then
    OldPath := OldPath + ';';
  RegWriteExpandStringValue(HKCU, 'Environment', 'Path', OldPath + Dir);
end;

procedure RemoveFromUserPath(Dir: string);
var
  OldPath, NewPath, Entry: string;
  P: Integer;
begin
  if not RegQueryStringValue(HKCU, 'Environment', 'Path', OldPath) then
    Exit;
  NewPath := '';
  while OldPath <> '' do
  begin
    P := Pos(';', OldPath);
    if P > 0 then
    begin
      Entry := Copy(OldPath, 1, P - 1);
      Delete(OldPath, 1, P);
    end
    else
    begin
      Entry := OldPath;
      OldPath := '';
    end;
    if (Entry <> '') and (CompareText(Entry, Dir) <> 0) then
    begin
      if NewPath <> '' then NewPath := NewPath + ';';
      NewPath := NewPath + Entry;
    end;
  end;
  RegWriteExpandStringValue(HKCU, 'Environment', 'Path', NewPath);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if (CurStep = ssPostInstall) and WizardIsTaskSelected('addtopath') then
    AddToUserPath(ExpandConstant('{app}'));
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usPostUninstall then
    RemoveFromUserPath(ExpandConstant('{app}'));
end;
