# Контрольное обучение регрессора глубины без данных сцены 10 (повторная рецензия, замечание 1).
# Запуск из корня репозитория: powershell -ExecutionPolicy Bypass -File depth_control\train_depth_control.ps1
param(
  [string]$Release = "depth4_release",                 # папка релиза xyzibd-gear-depth-v4 (make_depth_crops.py, train_depth_v4.py)
  [string]$GearV3 = "",                                # корень распакованного Gear v3 (annotations\, detect\) - нужен только для other
  [string]$Data = "xyzibd_gear_depth_v4",              # уже нарезанные окна v4 (для запуска det)
  [string]$DataOther = "xyzibd_gear_depth_v4_other",   # новые окна с ошибками рамок других сцен
  [string]$Out = "runs_depth_control",
  [int]$Batch = 128,
  [int]$Workers = 8,
  [string[]]$Runs = @("fixed_gv3_det", "fixed_gv3_other")
)
$Runs = @($Runs | ForEach-Object { $_ -split "," } | Where-Object { $_ })
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$train = Join-Path $Release "train_depth_v4.py"
$crops = Join-Path $Release "make_depth_crops.py"
foreach ($r in $Runs) {
  Write-Host "=== $r ==="
  if ($r -eq "fixed_gv3_det") {
    # только рамки синтетического детектора, без искажённых рамок: реальные данные не используются совсем
    python $train --data $Data --out "$Out\$r" --mode fixed --sources gv3 --variants det --epochs 15 --lr 1e-3 --batch $Batch --workers $Workers --resume
  } elseif ($r -eq "fixed_gv3_other") {
    if (-not (Test-Path "$DataOther\depth\train.csv")) {
      if (-not $GearV3) { Write-Host "Укажите -GearV3 <папка Gear v3> для нарезки окон"; exit 1 }
      python $crops --out $DataOther --gear-v3 $GearV3 --det $Release --errors (Join-Path $here "box_errors_other_scenes.json")
      if ($LASTEXITCODE -ne 0) { Write-Host "Ошибка нарезки"; exit 1 }
    }
    python $train --data $DataOther --out "$Out\$r" --mode fixed --sources gv3 --variants det,jit --epochs 15 --lr 1e-3 --batch $Batch --workers $Workers --resume
  }
  if ($LASTEXITCODE -ne 0) { Write-Host "Ошибка в запуске $r"; exit 1 }
}
