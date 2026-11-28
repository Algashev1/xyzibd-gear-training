@echo off
rem Full pose pipeline: train on the amodal hi-res dataset, then PnP and OKS evaluation.
cd /d "%~dp0.."
set PYTHONUTF8=1
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
set YOLO_CONFIG_DIR=%CD%\.tmp\ultralytics
set MPLCONFIGDIR=%CD%\.tmp\mpl

.venv\Scripts\python.exe -u tools\train_pose_v2.py --data datasets\gear_hr_amodal ^
    --out runs_hr_amodal --name s_amodal --model yolo11s-pose.pt --epochs 40 --imgsz 256 --batch 48 --amp
if errorlevel 1 exit /b 1

.venv\Scripts\python.exe -u tools\pnp_eval.py --data-root datasets\gear_hr ^
    --weights runs_hr_amodal\pose\s_amodal\weights\best.pt --imgsz 256 --limit 40 --min-conf 0.2
.venv\Scripts\python.exe -u evaluate.py pose --dataset datasets\gear_hr ^
    --weights runs_hr_amodal\pose\s_amodal\weights\best.pt --imgsz 256 --device 0
