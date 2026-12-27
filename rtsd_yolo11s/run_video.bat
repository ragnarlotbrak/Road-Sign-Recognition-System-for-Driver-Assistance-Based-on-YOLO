@echo off
cd /d "%~dp0"
if "%~1"=="" (echo Drag a video file onto this .bat file & pause & exit /b)
python roadsign_pipeline.py --weights models\best.pt --speed models\speed_cls.pt --source "%~1" --save "output\%~n1_signs.mp4"
pause
