@echo off
cd /d "%~dp0"
title Native16 - All experiment versions
if exist "%USERPROFILE%\miniconda3\python.exe" (
  "%USERPROFILE%\miniconda3\python.exe" -B -m Question_generation.B2.interview_server --output-dir result/question_generation/native16_mesec_matched_20261212 --runs-dir result/question_generation --port 8773 --open-browser
) else (
  python -B -m Question_generation.B2.interview_server --output-dir result/question_generation/native16_mesec_matched_20261212 --runs-dir result/question_generation --port 8773 --open-browser
)
pause
