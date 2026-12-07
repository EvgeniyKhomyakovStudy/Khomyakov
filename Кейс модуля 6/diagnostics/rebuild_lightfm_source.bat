@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64
if errorlevel 1 exit /b 1
call "C:\ProgramData\miniforge3\condabin\conda.bat" activate "C:\Users\Elizar\.conda\envs\movie-recommender-compat"
if errorlevel 1 exit /b 1
set "LIGHTFM_NO_CFLAGS=1"
cd /d "%~dp0lightfm-cython3"
python setup.py cythonize
if errorlevel 1 exit /b 1
python setup.py build_ext --force --inplace
exit /b %errorlevel%
