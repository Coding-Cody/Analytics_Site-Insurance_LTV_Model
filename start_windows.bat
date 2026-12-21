@echo off
REM Double-click to run on Windows (first run installs dependencies).
REM Finds Python via the py launcher, PATH, or a standard Anaconda /
REM Miniconda install (Anaconda usually does NOT add itself to PATH).
cd /d "%~dp0"

set "PY="
where py >nul 2>nul && set "PY=py"
if not defined PY (
  where python >nul 2>nul && set "PY=python"
)
if not defined PY (
  for %%P in (
    "%USERPROFILE%\anaconda3\python.exe"
    "%USERPROFILE%\miniconda3\python.exe"
    "%USERPROFILE%\AppData\Local\anaconda3\python.exe"
    "%USERPROFILE%\AppData\Local\miniconda3\python.exe"
    "C:\ProgramData\anaconda3\python.exe"
    "C:\ProgramData\miniconda3\python.exe"
    "C:\anaconda3\python.exe"
    "C:\miniconda3\python.exe"
  ) do (
    if not defined PY if exist %%P set "PY=%%P"
  )
)

if not defined PY (
  echo Python not found via py launcher, PATH, or Anaconda/Miniconda folders.
  echo If you use Anaconda, open "Anaconda Prompt" from the Start menu and run:
  echo   cd /d "%CD%"
  echo   python -m venv .venv
  echo   .venv\Scripts\activate.bat
  echo   python -m pip install -r requirements.txt
  echo   streamlit run app.py
  pause
  exit /b 1
)

echo Using Python: %PY%
%PY% --version

if not exist ".venv" (
  echo Creating virtual environment...
  %PY% -m venv .venv
)

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
echo.
echo Starting CLV Intelligence at http://localhost:8501
echo Press Ctrl+C in this window to stop.
streamlit run app.py
pause
