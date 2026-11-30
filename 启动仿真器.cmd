@echo off
setlocal EnableExtensions

pushd "%~dp0" || goto folder_error
set "SIM_PYTHON="
set "INSTALL_PYTHON="
set "IMPORT_CHECK=import inspect, tkinter, numpy, cv2; from PIL import ImageGrab, ImageTk; getattr(cv2, 'DISOpticalFlow_create'); inspect.signature(ImageGrab.grab).parameters['window']"

for %%P in (".venv\Scripts\python.exe" "py -3" "python") do (
    %%~P -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
    if not errorlevel 1 (
        if not defined INSTALL_PYTHON set "INSTALL_PYTHON=%%~P"
        %%~P -c "%IMPORT_CHECK%" >nul 2>&1
        if not errorlevel 1 (
            set "SIM_PYTHON=%%~P"
            goto launch
        )
    )
)
goto environment_error

:launch
%SIM_PYTHON% simulator.py %*
set "SIM_EXIT=%ERRORLEVEL%"
if "%SIM_EXIT%"=="0" goto finish
echo.
echo The simulator exited with code %SIM_EXIT%.
goto failed

:environment_error
set "SIM_EXIT=1"
if not defined INSTALL_PYTHON goto python_error
echo.
echo The simulator could not load its GUI or Python packages.
%INSTALL_PYTHON% -c "%IMPORT_CHECK%"
echo.
echo To install the dependencies in this environment, run:
echo   %INSTALL_PYTHON% -m pip install -r requirements.txt
echo Tkinter is included when Python is installed with Tcl/Tk support.
goto failed

:python_error
echo Python 3.10 or later is required.
echo Install Python with Tcl/Tk support, then double-click this file again.
goto failed

:folder_error
echo The simulator folder could not be opened.
if "%~1"=="" pause
exit /b 1

:failed
if "%~1"=="" pause

:finish
popd
exit /b %SIM_EXIT%
