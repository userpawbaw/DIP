@echo off
setlocal
cd /d "%~dp0"
set "model=%~1"
if not defined model set "model=runs\long200\cart-1\step-100000.pt"
set "original=runs\original"
if not exist "%original%\." mkdir "%original%"
if not exist "%original%\." (
    echo Could not create "%CD%\%original%".
    goto missing
)
if not exist "%original%\DoubleInvertedPendulum.exe" (
    echo Extract the original DIP ZIP into "%CD%\%original%".
    echo DoubleInvertedPendulum.exe must be directly inside that folder.
    goto missing
)
if not exist ".venv\Scripts\python.exe" (
    echo Missing Python environment at "%CD%\.venv".
    echo Create the virtual environment on this computer before running this script.
    goto missing
)
if not exist "%model%" (
    echo Checkpoint not found. Drag a .pt file onto Replay-DIP.cmd.
    echo Expected: "%model%"
    goto missing
)
if "%~2"=="" goto gui
".venv\Scripts\python.exe" prototype\evaluate_dip.py runs\original\DoubleInvertedPendulum.exe %*
goto done
:gui
".venv\Scripts\python.exe" prototype\replay_gui.py "%model%"
:done
set "result=%errorlevel%"
if not "%result%"=="0" pause
exit /b %result%
:missing
pause
exit /b 1
