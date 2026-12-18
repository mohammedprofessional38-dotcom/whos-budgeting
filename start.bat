@echo off
cd /d "%~dp0"
rem open the browser after the server has had a moment to start
start "" /b cmd /c "timeout /t 2 >nul & start http://localhost:8030"
py -m http.server 8030 --bind 127.0.0.1 2>nul || python -m http.server 8030 --bind 127.0.0.1 2>nul || (echo Python was not found. Install it from python.org, or just double-click index.html. & pause)
