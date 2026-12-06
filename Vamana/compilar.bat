@echo off
setlocal
set AQUI=%~dp0
set VAMANA=%AQUI%..\USearch_Vamana

if /I "%~1"=="mingw" (
    set GEN=-G "MinGW Makefiles"
) else (
    set GEN=
)

cmake -S "%VAMANA%" -B "%VAMANA%\build" %GEN% -DCMAKE_BUILD_TYPE=Release -DUSEARCH_BUILD_BENCH_EDA=ON || goto error
cmake --build "%VAMANA%\build" --config Release || goto error

echo.
echo Listo. Ejecutables: %VAMANA%\build\bench_eda.exe y %VAMANA%\build\test_eda.exe
exit /b 0

:error
echo.
echo La compilacion fallo. Revisa el mensaje de arriba.
exit /b 1
