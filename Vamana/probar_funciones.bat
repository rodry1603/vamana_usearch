@echo off
setlocal
set AQUI=%~dp0
set TEST=%AQUI%..\USearch_Vamana\build\test_eda.exe
if not exist "%TEST%" (
    echo No encontre %TEST%. Primero corre compilar.bat
    exit /b 1
)
"%TEST%"
