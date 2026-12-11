@echo off
cd /d "%~dp0"
title Native16 V2 - minimum one answered probe
if exist "%USERPROFILE%\miniconda3\python.exe" (
  "%USERPROFILE%\miniconda3\python.exe" -B -m Question_generation.B2.interview_server --output-dir result/question_generation/native16_v2_min1_20261212 --runs-dir result/question_generation --port 8773 --open-browser
) else (
  python -B -m Question_generation.B2.interview_server --output-dir result/question_generation/native16_v2_min1_20261212 --runs-dir result/question_generation --port 8773 --open-browser
)
pause
