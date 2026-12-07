@echo off
setlocal
cd /d "%~dp0"

set "CONDA_ROOT=C:\ProgramData\miniforge3"
set "CONDA_ENV=C:\Users\Elizar\.conda\envs\movie-recommender"
set "PYTHON=%CONDA_ENV%\python.exe"

if not exist "%PYTHON%" (
    echo Conda environment interpreter was not found:
    echo %PYTHON%
    pause
    exit /b 1
)

if not exist "%~dp0app.py" (
    echo app.py was not found in:
    echo %~dp0
    echo Add the Streamlit application before launching it.
    pause
    exit /b 1
)

if not exist "%CONDA_ROOT%\condabin\conda.bat" (
    echo Conda activation script was not found:
    echo %CONDA_ROOT%\condabin\conda.bat
    pause
    exit /b 1
)

call "%CONDA_ROOT%\condabin\conda.bat" activate "%CONDA_ENV%"
if errorlevel 1 (
    echo Could not activate the movie-recommender Conda environment.
    pause
    exit /b 1
)

if /I not "%CONDA_PREFIX%"=="%CONDA_ENV%" (
    echo Wrong Conda environment is active: %CONDA_PREFIX%
    pause
    exit /b 1
)

set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
python -m streamlit run "%~dp0app.py" --server.address 127.0.0.1 --server.headless false %*
exit /b %errorlevel%
