@echo off
setlocal

set "ROOT=%~dp0"
set "SERVER=%ROOT%build\bin\Release\llama-server.exe"
set "MODEL=C:\lm-studio-models\havenoammo\Qwen3.6-27B-MTP-UD-GGUF\Qwen3.6-27B-MTP-UD-Q4_K_XL.gguf"

if not exist "%SERVER%" (
    echo llama-server.exe was not found at:
    echo   %SERVER%
    echo.
    echo Build it first with:
    echo   cmake --build build --config Release --target llama-server
    exit /b 1
)

if not exist "%MODEL%" (
    echo Model was not found at:
    echo   %MODEL%
    exit /b 1
)

"%SERVER%" ^
    -m "%MODEL%" ^
    --spec-type mtp ^
    --spec-draft-n-max 3 ^
    --parallel 1 ^
    --reasoning on ^
    --host 127.0.0.1 ^
    --port 8080 ^
    --no-webui ^
    -ngl 99 ^
    -c 100000
