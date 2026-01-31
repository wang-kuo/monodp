@echo off
cd /d C:\Users\redbleed\Desktop\monodp
call C:\Users\redbleed\anaconda3\condabin\conda.bat activate monodp
python camera_demo.py --trigger --trigger_source 0 --trigger_edge falling > output.log 2>&1
type output.log
