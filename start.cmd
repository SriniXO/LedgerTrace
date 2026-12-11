@echo off
REM LedgerTrace: start Qdrant (Docker) and the FastAPI backend. Frontend: later.
REM Start Docker Desktop first. Ctrl+C stops the backend, then the Qdrant container.
REM If Windows then asks "Terminate batch job (Y/N)?", either answer is fine: everything is already stopped.
setlocal
cd /d "%~dp0"

set "ENV_NAME=rbac"
set "API_PORT=8000"

docker info >nul 2>&1
if errorlevel 1 (
  echo Docker is not running. Start Docker Desktop, then run start.cmd again.
  goto fail
)

echo [1/2] Starting Qdrant...
docker compose up -d qdrant
if errorlevel 1 goto fail
set /a TRIES=0
:wait_qdrant
curl -s -f -o nul http://localhost:6333/readyz && goto qdrant_ready
set /a TRIES+=1
if %TRIES% geq 30 (
  echo Qdrant did not become ready within 60 seconds. Check: docker compose logs qdrant
  goto fail
)
ping -n 3 127.0.0.1 >nul
goto wait_qdrant
:qdrant_ready
echo Qdrant is ready: http://localhost:6333/dashboard

for /f "delims=" %%i in ('conda info --base 2^>nul') do set "CONDA_BASE=%%i"
set "PY=%CONDA_BASE%\envs\%ENV_NAME%\python.exe"
if not exist "%PY%" (
  echo Conda env "%ENV_NAME%" not found. Create it with: conda env create -f backend\environment.yml -n %ENV_NAME%
  docker compose stop qdrant
  goto fail
)

echo [2/2] Starting backend: http://localhost:%API_PORT%/docs  (Ctrl+C stops backend + Qdrant)
cd backend
REM The backend runs inside PowerShell only so its "finally" stops Qdrant on Ctrl+C:
REM a plain batch file skips its remaining lines when Ctrl+C is pressed.
powershell -NoProfile -Command "try { & '%PY%' -m uvicorn app.api.main:app --reload --port %API_PORT% } finally { [Console]::WriteLine('Stopping Qdrant...'); docker compose -f '%~dp0docker-compose.yml' stop qdrant }"
exit /b 0

:fail
pause
exit /b 1
