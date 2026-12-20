@echo off
setlocal
cd /d "%~dp0.."
set "VSCALL=%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if not exist "%VSCALL%" exit /b 2
call "%VSCALL%" >nul
cl.exe /nologo /std:c++17 /utf-8 /EHsc /O2 tests\SpaceDepthTest.cpp /Fo"build\SpaceDepthTest.obj" /Fe"build\SpaceDepthTest.exe"
if errorlevel 1 exit /b 3
build\SpaceDepthTest.exe
