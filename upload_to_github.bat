@echo off
chcp 65001 >nul
cd /d "%~dp0"
REM ============================================================
REM  Upload KK robot to GitHub (create repo + push)
REM  You need: GitHub username + a Personal Access Token (PAT)
REM  Token: github.com/settings/tokens (classic, scope: repo)
REM ============================================================

set /p GH_USER=Enter your GitHub username: 
set /p GH_TOKEN=Enter your GitHub token: 

if "%GH_USER%"=="" goto :err
if "%GH_TOKEN%"=="" goto :err

echo.
echo [1/3] Creating repo kk-robot (public)...
curl.exe -s -X POST -H "Authorization: token %GH_TOKEN%" ^
  -H "Accept: application/vnd.github+json" -H "Content-Type: application/json" ^
  -d "{\"name\":\"kk-robot\",\"public\":true,\"description\":\"KK - desktop vision chat robot (see+hear+speak). Python + qwen3-omni-flash + edge-tts.\"}" ^
  https://api.github.com/user/repos >nul
echo       (if it says already exists, that is fine - we continue)

echo [2/3] Adding remote...
git remote remove origin 2>nul
git remote add origin https://github.com/%GH_USER%/kk-robot.git

echo [3/3] Pushing to GitHub...
git push -u https://%GH_TOKEN%@github.com/%GH_USER%/kk-robot.git main

echo.
echo Done! Open: https://github.com/%GH_USER%/kk-robot
pause
exit /b 0

:err
echo [Error] username or token cannot be empty.
pause
exit /b 1
