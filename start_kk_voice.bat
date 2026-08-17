@echo off
chcp 65001 >nul
cd /d "%~dp0"
REM ============================================
REM   KK Voice - See + Hear + Speak (Bailian)
REM   Set your Alibaba Cloud Bailian API key below,
REM   or use the VLM_API_KEY environment variable.
REM   Example: set "VLM_API_KEY=sk-xxxxxxxx"
REM ============================================
if "%VLM_API_KEY%"=="" (
    echo [Error] VLM_API_KEY is not set.
    echo         Edit this file and fill in your key, or set the env var.
    pause
    exit /b 1
)
python kk_voice.py
pause
