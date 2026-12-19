@echo off
rem FloorSplat new project (double-click).
rem Asks for a folder name, runs "floorsplat init" which finds COLMAP / Brush / LichtFeld
rem automatically (PATH, C:\tools, and the SEARCH folders below), then opens project.yaml.
setlocal

rem ===== optional: edit for your PC =====
rem SEARCH: extra folders to look for COLMAP / Brush in (depth 4), e.g. set SEARCH="D:\tools" "E:\apps"
rem Default: the FLOORSPLAT_TOOLS environment variable if set, else C:\tools and PATH only.
set SEARCH=
rem a trailing \ before the closing quote ("D:\tools\") would swallow the next argument: drop it (not from D:\)
if defined FLOORSPLAT_TOOLS if "%FLOORSPLAT_TOOLS:~-1%"=="\" if not "%FLOORSPLAT_TOOLS:~-2,1%"==":" set "FLOORSPLAT_TOOLS=%FLOORSPLAT_TOOLS:~0,-1%"
if defined FLOORSPLAT_TOOLS set SEARCH="%FLOORSPLAT_TOOLS%"
set "SEARCHARG="
if defined SEARCH set SEARCHARG=--search %SEARCH%
rem PROJECTS: where a plain folder name goes. English path is safer than Korean.
set "PROJECTS=%USERPROFILE%\FloorSplat_projects"
rem ===========================================

for %%I in ("%~dp0..") do set "PKG=%%~fI"
for %%I in ("%~dp0..\..") do set "REPO=%%~fI"
set "IG=%PKG%\.venv\Scripts\floorsplat.exe"
if not exist "%IG%" set "IG=%REPO%\.venv\Scripts\floorsplat.exe"
if not exist "%IG%" goto :no_install

echo Project name, for example my_building (goes under %PROJECTS%),
echo or a full path, for example D:\scan\my_building
set "NAME="
set /p "NAME=Name or path: "
if "%NAME%"=="" goto :no_name
set "NAME=%NAME:"=%"
rem "D:\scan\my_building\" -> drop one trailing \ (else "%TARGET%" ends as \" and swallows the next argument)
if "%NAME:~-1%"=="\" if not "%NAME:~-2,1%"==":" set "NAME=%NAME:~0,-1%"
if "%NAME%"=="" goto :no_name
set "TARGET=%PROJECTS%\%NAME%"
echo(%NAME%| findstr /c:":" >nul && set "TARGET=%NAME%"
echo(%NAME%| findstr /b /c:"\\" >nul && set "TARGET=%NAME%"

if exist "%TARGET%\project.yaml" goto :exists
"%IG%" init "%TARGET%" %SEARCHARG%
if errorlevel 1 goto :fail
:exists

echo.
echo Next: write the videos under "sections:" in project.yaml, save, and close Notepad.
start "" /wait notepad "%TARGET%\project.yaml"
"%IG%" check "%TARGET%" %SEARCHARG%
echo.
choice /m "Open the FloorSplat screen now"
if errorlevel 2 goto :end
call "%~dp0FloorSplat.bat" "%TARGET%"
:end
exit /b 0

:no_install
echo [!] FloorSplat is not installed yet. Run install.bat first.
pause
exit /b 1

:no_name
echo [!] No name given.
pause
exit /b 1

:fail
echo [!] floorsplat init failed. Read the message above.
pause
exit /b 1
