@echo off
cd /d "%~dp0"
py -3.11 -m venv .venv || goto fail
.venv\Scripts\python.exe -m pip install --upgrade pip || goto fail
.venv\Scripts\python.exe -m pip install -r requirements.txt || goto fail
echo Setup complete. Run run_app.bat.
pause
exit /b 0
:fail
echo Setup failed. Install Python 3.11 and check internet connectivity.
pause
exit /b 1
