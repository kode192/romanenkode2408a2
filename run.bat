@echo off
chcp 65001 > nul
if exist venv\Scripts\activate.bat (
    call venv\Scripts\activate.bat)
start "" http://127.0.0.1:5000
python app.py
pause