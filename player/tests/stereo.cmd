@echo off
setlocal
cd /d "%~dp0.."
call "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 2
cl.exe /nologo /std:c++17 /O2 /EHsc tests\StereoReview.cpp /Fobuild\StereoReview.obj /Febuild\StereoReview.exe
if errorlevel 1 exit /b 3
build\StereoReview.exe ..\bench\.cache %*
