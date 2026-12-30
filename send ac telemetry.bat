@echo off
title RaceAssistant - AC Telemetry Sender

cd /d "C:\Users\kalok\Python Projects\RaceAssistant"

uv run sender.py --target-ip 192.168.4.50 --port 20777

echo.
echo Sender stopped or encountered an error.
echo Press any key to close this window.
pause >nul