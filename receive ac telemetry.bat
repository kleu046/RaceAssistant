@echo off
title RaceAssistant - AC Telemetry Receiver

cd /d "C:\REPLACE\WITH\PROJECT\PATH"

uv run main.py --host 0.0.0.0 --port 20777

echo.
echo Receiver stopped or encountered an error.
echo Press any key to close this window.
pause >nul
