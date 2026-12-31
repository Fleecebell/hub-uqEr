@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if exist "D:\Miniconda3\python.exe" (
 "D:\Miniconda3\python.exe" -I -B "DevBase\server.py"
) else (
 python -I -B "DevBase\server.py"
)
if errorlevel 1 pause
