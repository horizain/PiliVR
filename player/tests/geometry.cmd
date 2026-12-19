@echo off
setlocal
cd /d "%~dp0.."
set "VSCALL=%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VSCALL%" exit /b 2
call "%VSCALL%" >nul
if errorlevel 1 exit /b 3
cl.exe /nologo /std:c++17 /utf-8 /EHsc /O2 /I".tools\xr\prefab\modules\headers\include" tests\PanelGeometryTest.cpp /Fo"build\PanelGeometryTest.obj" /Fe"build\PanelGeometryTest.exe"
if errorlevel 1 exit /b 4
build\PanelGeometryTest.exe build\targets-v050.txt
