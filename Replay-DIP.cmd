@echo off
setlocal
cd /d "%~dp0"
set "model=%~1"
if not defined model set "model=runs\long200\cart-1\step-100000.pt"
if "%~2"=="" goto gui
".venv\Scripts\python.exe" prototype\evaluate_dip.py runs\original\DoubleInvertedPendulum.exe %*
goto done
:gui
".venv\Scripts\python.exe" prototype\replay_gui.py "%model%"
:done
if errorlevel 1 pause
