@echo off
cd /d "%~dp0"
set "model=%~1"
if not defined model set "model=runs\long200\cart-1\step-100000.pt"
".venv\Scripts\python.exe" prototype\check_gui_seeds.py --view "%model%"
if errorlevel 1 pause
