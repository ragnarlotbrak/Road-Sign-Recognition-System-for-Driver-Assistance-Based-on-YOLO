@echo off
cd /d "%~dp0"
python roadsign_pipeline.py --weights models\best.pt --speed models\speed_cls.pt --source 0 --show --save output\trip.mp4
pause
