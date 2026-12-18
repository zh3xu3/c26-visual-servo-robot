@echo off
:loop
echo [%date% %time%] Starting training attempt >> C:\Users\zzw\c26_isaac\train_loop.log
"C:\Users\zzw\AppData\Local\Programs\Python\Python311\python.exe" -u "C:\Users\zzw\c26_isaac\c26_isaac\scripts\train_nav.py" --timesteps 5000000 --num-rays 180 --initial-difficulty 0.0 --checkpoint-dir "C:\Users\zzw\c26_isaac\c26_isaac\checkpoints_isaac" --log-dir "C:\Users\zzw\c26_isaac\c26_isaac\logs_isaac" >> "C:\Users\zzw\c26_isaac\train_phase1.log" 2>&1
echo [%date% %time%] Training exited with code %ERRORLEVEL% >> C:\Users\zzw\c26_isaac\train_loop.log
timeout /t 10 /nobreak > nul
goto loop
