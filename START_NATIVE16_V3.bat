@echo off
cd /d "%~dp0"
title Native16 V3 - Static B1 and Adaptive B2
start "" http://127.0.0.1:8774/
python -m http.server 8774 --bind 127.0.0.1 --directory result/question_generation/native16_v3_fair_20261212_r3
pause
