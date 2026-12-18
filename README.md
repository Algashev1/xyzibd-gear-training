# Обучение детекторов детали XYZ-IBD

Самостоятельный проект для двухэтапной схемы. **YOLO11n** находит рамку детали `obj_000002` на полном кадре. **YOLO11n-pose** находит 16 точек на зубьях внутри отдельного фрагмента. При обучении модели точек допускается один общий циклический сдвиг нумерации для обеих кромок детали.

Код запускается из этой папки. Датасет, внешние веса и результаты обучения лежат в `datasets`, `downloads` и `runs`. Эти каталоги исключены из Git. В `assets/keypoints_3d.json` сохранены координаты и номера 16 точек.

## Установка

Проверенная среда использует Python 3.13, PyTorch 2.14.1 и Ultralytics 8.4.173. В Windows можно создать отдельное окружение без активации PowerShell-скрипта.

```powershell
$env:PYTHONUTF8 = '1'
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --progress-bar off torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install --progress-bar off -r requirements.txt
```

На компьютере с NVIDIA GPU перед установкой `requirements.txt` установите сборку PyTorch с CUDA вместо CPU-команды. В командах ниже `python` означает Python из `.venv`. Если окружение не активировано, замените `python` на `.venv/Scripts/python.exe` в Windows или `.venv/bin/python` в Linux. [Установка PyTorch](https://pytorch.org/get-started/locally/)

## Подготовка данных

Перенесите весь подготовленный ранее `synthetic_xyzibd_gear` в `datasets/gear` или укажите путь к нему через `--dataset`. Для новой генерации выполните следующие команды.

```powershell
python generate_dataset.py --scenes 3000 --width 720 --height 540
python check_data.py
```

Генератор скачивает официальный архив CAD-моделей и проверяет его SHA-256. Готовый архив можно передать через `--models-zip`. Незавершённую генерацию можно продолжить теми же аргументами. Создавать другую выборку в существующем каталоге следует через отдельный `--out`.

Сцены распределены между `train`, `val` и `test`. Все фрагменты одного кадра остаются в его разделе. Разметка рамок записана в `detect/labels`, точки отдельных фрагментов — в `pose/labels`. Полные координаты и состояния видимости сохранены в `annotations`. Значение `2` означает видимую точку, `1` — перекрытую точку внутри кадра, `0` — точку за кадром. В тренировочных TXT координаты и значение `2` получают только видимые точки внутри фрагмента. Для остальных точек сохранено `0 0 0`.

## Обучение

```powershell
python train.py detect --device 0
python train.py pose --device 0
```

По умолчанию используются 40 эпох для детектора рамок и 60 для детектора точек. Размеры входа составляют 512 и 192 соответственно. Можно изменить параметры через `--epochs`, `--imgsz` и `--batch`. `--device auto` выбирает GPU при наличии CUDA, иначе процессор. Начальные веса YOLO11 скачиваются из официального релиза Ultralytics с проверкой SHA-256. Готовые веса можно указать локально через `--weights`.

Для продолжения прерванного запуска используйте `last.pt` этого запуска. Веса завершённого запуска можно использовать для новой серии через `--weights`.

```powershell
python train.py pose --resume runs/pose/fit/weights/last.pt --device 0
```

## Контрольный запуск и оценка

Эти команды проверяют весь путь от CAD до сохранённых весов на небольшой выборке. Они используют отдельный каталог `qa`, поэтому их результаты не смешиваются с основным обучением.

```powershell
python generate_dataset.py --scenes 12 --width 320 --height 240 --out qa/data
python check_data.py --dataset qa/data --decode-all
python train.py detect --dataset qa/data --out qa/runs --epochs 1 --imgsz 160 --device cpu
python train.py pose --dataset qa/data --out qa/runs --epochs 1 --imgsz 160 --device cpu
python evaluate.py detect --dataset qa/data --weights qa/runs/detect/fit/weights/last.pt --imgsz 160 --device cpu
python evaluate.py pose --dataset qa/data --weights qa/runs/pose/fit/weights/last.pt --imgsz 160 --device cpu
```

`evaluate.py` считает стандартные метрики Ultralytics на синтетическом тесте. Для `pose` штатная метрика использует фиксированную нумерацию из TXT. Прикладное качество на реальных кадрах следует измерять после подключения обоих модулей к PnP, с учётом симметрий детали.

## Что проверено

В чистой копии проекта на Windows с CPU выполнены скачивание CAD и начальных весов, генерация 12 сцен и 317 фрагментов, проверка их разметки, одна эпоха обучения каждого модуля и оценка сохранённых весов на тесте. Запуск YOLO11n-pose прерван после сохранения первой эпохи, затем успешно продолжен с `last.pt`. Проверка данных также прошла на полном ранее сгенерированном наборе из 3000 сцен и 83360 фрагментов. Полный цикл обучения и запуск на CUDA в эту проверку не входили.


## Раунды обучения на GPU (декабрь 2026)

Добавлены скрипты обучения/оценки и веса трёх последовательных прогонов: от 24 эпох до 40 эпох
на 5 вариантах кропов, детектор на реальном домене, YOLO11m-pose для шестерни, 320 px для фланца
и ансамбль сетей глубины. Итоговые метрики: детектор mAP50-95 0,667, модели точек 0,738 в среднем,
AP табл. 3 — 85,17 %, KP5 real — 711 точных поз с детектором.

- Отчёты и сводка: [docs/round2/README.md](docs/round2/README.md)
- Веса: models/round2/
- Метрики: docs/results/round2_metrics.json, docs/results/table3_round2.csv
- Скрипты: 	ools/train_kp5_run.py, 	ools/train_detector_run.py, 	ools/kp5_real_improved.py,
  	ools/infer_pipeline.py и др.

## Раунд 3 (декабрь 2026)

Детектор при 960 px и пороги классов подняли KP5 real до 776 точных поз с детектором (табл. 3 — 85,17 %).
Подробности, отрицательные результаты (втулка, рым-болт 320 px) и итоговая конфигурация —
[docs/round3/README.md](docs/round3/README.md).

## Раунд 4 (декабрь 2026)

Проверены детектор 1280 px, ансамбли моделей точек и шестерня при 320 px — все варианты хуже текущей
конфигурации, итог не изменился (KP5 real 776/737, табл. 3 85,17 %). Подробности —
[docs/round4/REPORT_ROUND4.md](docs/round4/REPORT_ROUND4.md).

## Раунд 5 (декабрь 2026)

Проверены альтернативные наборы ключевых точек для втулки и рым-болта (с анализом видимости):
новые наборы оказались хуже, текущая конфигурация не изменилась. Подробности и числа —
[docs/round5/REPORT_ROUND5.md](docs/round5/REPORT_ROUND5.md).

## Раунд 6 (декабрь 2026)

11m-pose для рым-болта и шаровара поднял KP5 real до 796 / 764 точных (было 776 / 737).
Табл. 3 — 85,17 %. Подробности — [docs/round6/REPORT_ROUND6.md](docs/round6/REPORT_ROUND6.md),
геометрия для втулки — [docs/round6/REPORT_GEOMETRY.md](docs/round6/REPORT_GEOMETRY.md).

## Раунд 7 (декабрь 2026)

Уточнение кропа для шаровара подняло KP5 real до 810 / 770 точных (было 796 / 764). Табл. 3 — 85,17 %.
Подробности — [docs/round7/REPORT_ROUND7.md](docs/round7/REPORT_ROUND7.md).

## Раунд 8 (декабрь 2026)

11m-pose для фланца при 320 px поднял KP5 real до 855 / 857 точных (было 810 / 770).
Табл. 3 — 85,17 %. Подробности — [docs/round8/REPORT_ROUND8.md](docs/round8/REPORT_ROUND8.md).
