@echo off
rem VoiceGuard launcher: local web server and dashboard in Edge, optionally the live mic demo
rem or the ESP32 bridge.
rem Usage: start_voiceguard.bat        (asks)
rem        start_voiceguard.bat 1      (dashboard only)
rem        start_voiceguard.bat 2      (dashboard and live microphone demo)
rem        start_voiceguard.bat 3      (dashboard and ESP32 bridge; extra words go to the
rem                                     bridge, e.g. 3 --port COM3  or  3 --fake)
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\activate.bat" (
  echo The .venv folder is missing. Follow "Setup" in README.md first.
  pause
  exit /b 1
)
call ".venv\Scripts\activate.bat"

set "OPTION=%~1"
if "%OPTION%"=="1" goto server
if "%OPTION%"=="2" goto server
if "%OPTION%"=="3" goto server
echo.
echo   1  Dashboard only
echo   2  Dashboard and live microphone demo
echo   3  Dashboard and ESP32 device bridge
echo.
choice /c 123 /n /t 15 /d 1 /m "Press 1, 2 or 3 (1 is chosen after 15 seconds): "
set "OPTION=%errorlevel%"

:server
rem Already running from an earlier start?
curl -s -f http://127.0.0.1:8000/dashboard/manifest.json 2>nul | findstr /c:"VoiceGuard" >nul
if not errorlevel 1 goto open
netstat -ano | findstr /r /c:":8000 .*LISTENING" >nul
if not errorlevel 1 (
  echo Port 8000 is used by another program. Close it and run this again.
  pause
  exit /b 1
)
rem Only this computer can reach the server: the project folder holds recordings
start "VoiceGuard server - close this window to stop" /min python -m http.server 8000 --bind 127.0.0.1
ping -n 3 127.0.0.1 >nul

:open
start "" msedge "http://localhost:8000/dashboard/"
if "%OPTION%"=="2" start "VoiceGuard live demo" cmd /k python analysis\live_mic_demo.py --threshold 40
if "%OPTION%"=="3" start "VoiceGuard device bridge" cmd /k python analysis\device_bridge.py %2 %3 %4 %5
endlocal
