@echo off
setlocal
cd /d "%~dp0"
title Native16 - Gold, B0 and B2
if exist "%USERPROFILE%\miniconda3\python.exe" (
  "%USERPROFILE%\miniconda3\python.exe" -B -m Question_generation.B2.interview_server --output-dir result/question_generation/native16_live_pilot_6 --port 0 --open-browser
) else (
  python -B -m Question_generation.B2.interview_server --output-dir result/question_generation/native16_live_pilot_6 --port 0 --open-browser
)
pause
