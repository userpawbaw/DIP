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
set "python=.venv\Scripts\python.exe"
if not exist "%python%" (
    echo Creating the Python 3.11 virtual environment...
    py -3.11 -m venv .venv
    if errorlevel 1 (
        echo Could not create .venv. Install Python 3.11 with the Windows Python launcher and retry.
        goto missing
    )
)
"%python%" -c "import mujoco, numpy, torch; from PyInstaller.archive.readers import CArchiveReader" >nul 2>&1
if errorlevel 1 (
    echo Installing replay dependencies. This can take several minutes...
    "%python%" -m pip install torch numpy mujoco pyinstaller
    if errorlevel 1 goto missing
    "%python%" -c "import mujoco, numpy, torch; from PyInstaller.archive.readers import CArchiveReader"
    if errorlevel 1 goto missing
)
if not exist "%original%\DoubleInvertedPendulum.exe" (
    echo Extract the original DIP ZIP into "%CD%\%original%".
    echo DoubleInvertedPendulum.exe must be directly inside that folder.
    goto missing
)
if not exist "%model%" (
    echo Checkpoint not found. Drag a .pt file onto Replay-DIP.cmd.
    echo Expected: "%model%"
    goto missing
)
if "%~2"=="" goto gui
"%python%" prototype\evaluate_dip.py runs\original\DoubleInvertedPendulum.exe %*
goto done
:gui
"%python%" prototype\replay_gui.py "%model%"
:done
set "result=%errorlevel%"
if not "%result%"=="0" pause
exit /b %result%
:missing
pause
exit /b 1
