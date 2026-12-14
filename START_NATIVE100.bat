@echo off
cd /d "%~dp0"
title Native100 r3 - B0 B1 B2 results
if exist "%USERPROFILE%\miniconda3\python.exe" (
  "%USERPROFILE%\miniconda3\python.exe" -B -m Question_generation.B2.interview_server --output-dir result/question_generation/native100_r3_mesec56_20261214 --runs-dir result/question_generation --port 8773 --open-browser
) else (
  python -B -m Question_generation.B2.interview_server --output-dir result/question_generation/native100_r3_mesec56_20261214 --runs-dir result/question_generation --port 8773 --open-browser
)
pause
