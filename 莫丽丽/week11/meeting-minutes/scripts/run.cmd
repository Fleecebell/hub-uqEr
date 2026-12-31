@echo off
rem Locate a usable Python interpreter for the meeting-minutes skill.
rem Priority: MEETING_MINUTES_PYTHON, DSH bundled runtime, PATH python, py launcher.
setlocal EnableExtensions
set "PYTHON_EXE="

if defined MEETING_MINUTES_PYTHON if exist "%MEETING_MINUTES_PYTHON%" set "PYTHON_EXE=%MEETING_MINUTES_PYTHON%"

if not defined PYTHON_EXE if defined DSH_HOME (
  for /d %%D in ("%DSH_HOME%\dsh-runtimes\*") do (
    if not defined PYTHON_EXE if exist "%%~fD\dependencies\python\python.exe" set "PYTHON_EXE=%%~fD\dependencies\python\python.exe"
  )
)

if not defined PYTHON_EXE (
  where python >nul 2>nul && set "PYTHON_EXE=python"
)
if not defined PYTHON_EXE (
  where py >nul 2>nul && set "PYTHON_EXE=py"
)

if not defined PYTHON_EXE (
  echo ERROR: No Python interpreter found. 1>&2
  echo Set MEETING_MINUTES_PYTHON to a Python 3.10+ executable, or add one to PATH. 1>&2
  exit /b 2
)

"%PYTHON_EXE%" %*
exit /b %ERRORLEVEL%
