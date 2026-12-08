@echo off

REM ============================================
REM Customer Support Copilot - Docker Launcher
REM ============================================

cd /d "C:\AI\customer_support_copilot"

echo Starting Customer Support Copilot...

call docker compose up -d

if errorlevel 1 (
    echo Docker startup failed.
    pause
    exit /b 1
)

timeout /t 5 /nobreak

start "" "http://localhost:8502"

REM ============================================
REM PREREQUISITES AND HEALTH CHECKS
REM ============================================

REM 1. Ensure Rancher Desktop is running.
REM    Open Rancher Desktop from Windows Start menu.
REM    Run the following command to verify:
REM    docker info
REM    Expected: Both Client and Server details.

REM 2. Ensure Ollama is running.
REM    Run the following command to verify:
REM    ollama list
REM    Expected: List of installed models, including phi3:mini.

REM    If Ollama is not running, open Ollama from
REM    Windows Start menu or run:
REM    ollama serve

REM 3. Verify Docker container status:
REM    docker compose ps
REM    Expected: Application container is Running or Up.

REM 4. Open the application:
REM    http://localhost:8502

REM No Python virtual environment is required.

REM ============================================
REM USEFUL DOCKER COMMANDS - FOR REFERENCE
REM ============================================

REM Start application:
REM docker compose up -d

REM Stop application:
REM docker compose stop

REM Restart application:
REM docker compose restart

REM Check application status:
REM docker compose ps

REM Rebuild after code or dependency changes:
REM docker compose up -d --build

REM View application logs:
REM docker compose logs -f

REM Stop and remove application containers:
REM docker compose down

REM List running containers:
REM docker ps

REM List all containers:
REM docker ps -a

REM List Docker images:
REM docker images

REM Check Docker Engine status:
REM docker info

REM Verify Ollama models:
REM ollama list

REM ============================================
REM APPLICATION URLS
REM ============================================

REM Docker application:
REM http://localhost:8502

REM Original Streamlit application:
REM http://localhost:8501

REM Ollama API:
REM http://localhost:11434

REM ============================================
REM END
REM ============================================