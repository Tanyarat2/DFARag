@echo off
setlocal
cd /d "%~dp0"
title Native16 - Corpus B2 rerun with fixed Gold and B0
if exist "%USERPROFILE%\miniconda3\python.exe" (
  "%USERPROFILE%\miniconda3\python.exe" -B -m Question_generation.B2.interview_server --output-dir result/question_generation/native16_corpus_rerun_20261211_2305 --runs-dir result/question_generation --port 0 --open-browser
) else (
  python -B -m Question_generation.B2.interview_server --output-dir result/question_generation/native16_corpus_rerun_20261211_2305 --runs-dir result/question_generation --port 0 --open-browser
)
pause
