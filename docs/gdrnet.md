# GDR-Net: окружение и конвертация данных

## Что уже сделано

### Окружение (WSL2 Ubuntu)

| Компонент | Версия |
|---|---|
| Miniconda | установлена в `/home/algashev/miniconda3` |
| env `gdrn` | Python 3.9.23 |
| PyTorch | 2.0.1+cu118, CUDA доступна |
| torchvision | 0.15.2+cu118 |
| detectron2 | 0.6 (сборка из исходников, CPU-операции; nvcc в WSL нет) |
| mmcv | 1.7.2 (MMCV_WITH_OPS=0) |
| fps-расширение | собрано gcc + cffi (`core/csrc/fps`) |
| GDR-Net | исходники в `.tmp/gdrnet_src/GDR-Net-main` |

### Конвертер данных

`tools/make_bop_xyzibd.py` собирает BOP-подобный набор из `dataset-v1`:

- `train_pbr/<scene>/rgb/<im>.png`, `depth/<im>.png` (мм, `depth_scale=1`);
- `mask/` и `mask_visib/` — силуэты, отрендеренные по GT-позе;
- `scene_gt.json`, `scene_gt_info.json` (`bbox_obj`, `bbox_visib`, `visib_fract`), `scene_camera.json`;
- `xyz_crop/<scene>/<im>_<anno>-xyz.pkl` — карты XYZ в метрах, формат `{"xyxy": [...], "xyz_crop": H×W×3}`;
- `models/obj_000002.ply`, `models_eval/models_info.json`.

Проверено на 3 сценах train и 3 test: структура и файлы создаются.

## Что осталось для запуска обучения

1. **`ref/xyzibd.py`** — реестр объектов (`obj2id`, `id2obj`, путь к моделям), регистрация в `ref/__init__.py`.
2. **`core/gdrn_modeling/datasets/xyzibd_pbr.py`** — адаптер на основе `lm_pbr.py`: один объект
   `obj_000002`, сцены из `train_pbr`, `with_depth=False`, маски и `xyz_crop` как в конвертере.
3. **`configs/gdrn/xyzibd/a6_cPnP_xyzibd.py`** — конфиг обучения (backbone ResNet34, вход 480×640
   или 720×540, 1 класс, 40–80 эпох).
4. **Обучение**: `python -m core.gdrn_modeling.train_gdrn --config-file ... --num-gpus 1` в env `gdrn`.
5. **Оценка**: прогон по `pose-test-200`, восстановление 3D-бокса из предсказанной позы,
   метрики `tools/bbox3d_metrics.py`.

Оценка по времени: 2–4 часа на порт адаптера и конфига плюс 3–6 часов обучения; риск — отличия
detectron2 0.6/mmcv 1.7 от версий, под которые писался GDR-Net (CUDA 10.x, torch 1.6–1.9).


## Текущий статус (остановились на отладке загрузчика)

Пайплайн обучения запускается: конфиг читается, датасет регистрируется (300 сцен, 8486
инстансов), Ranger-оптимизатор и модель создаются, движок доходит до чтения данных.
Дальше обнаружены несовместимости, которые пришлось патчить:

1. 
p.float / 
p.bool — удалены в новых NumPy (заменены по всему репозиторию).
2. pytorch_lightning.lite.wrappers — в PL 1.8+ переехал в lightning_lite (добавлен fallback).
3. _precision_plugin — в PL 1.9 переименован (добавлен fallback на precision_plugin).
4. dataset_factory импортировал LM/YCB-V адаптеры, которым нужны отсутствующие датасеты
   (оставлен только xyzibd_pbr).
5. В метаданные датасета добавлены 
ef_key и objs, которые ожидает движок.

Текущая ошибка: в data_loader.py маска после кропа имеет размер 480×640, а mask_visib —
540×720, из-за чего падает умножение mask_trunc * mask_visib. Это следствие того, что
detectron2 ресайзит изображение под MIN_SIZE_TRAIN/MAX_SIZE_TRAIN, а маски/XYZ-кропы в нашем
BOP-наборе остаются в исходном разрешении 720×540. Нужно либо привести все входы к одному
разрешению (пересобрать BOP-набор в 480×640), либо отключить ресайз detectron2 в конфиге.

Патчи сохранены в docs/gdrnet_patch/ (ref, адаптер, конфиг, изменённые dataset_factory.py
и engine.py), чтобы всё можно было воспроизвести.

Оценка оставшейся работы: 2–4 часа отладки загрузчика и обучения; риск — дальнейшие
несовместимости detectron2 0.6 / mmcv 1.7 с кодом GDR-Net, рассчитанным на CUDA 10.x и torch 1.6–1.9.


## Обучение запущено (6 декабря, 13:00)

После серии патчей обучение пошло:

- датасет: 300 сцен train (8174 инстанса), 300 test; изображения 640×480, маски и карты XYZ
  пересобраны под это разрешение;
- модель: ResNet34 + GDR-Net (PBR-конфиг), 1 класс, Ranger lr=1e-4, batch 8;
- models/fps_points.pkl сгенерирован (1024 точки + центр, ключи fps64…fps1024);
- лог: output/xyzibd_smoke/log.txt, ~0.145 с/итерация, 163 360 итераций, ETA ~6.3 ч;
- лоссы на старте: total ~24, loss_PM_R ~0.82, loss_centroid ~0.10, loss_z ~0.10,
  loss_coor_z падает, loss_mask ~0.12.

После завершения: прогон --eval-only по тестовым сценам, восстановление 3D-бокса из позы,
метрики 	ools/bbox3d_metrics.py и сравнение с нашим каскадом и baseline на pose-test-200.

Все патчи и скрипты сборки данных: docs/gdrnet_patch/.


## Перезапуск на полном наборе (6 декабря, 22:10)

- Конвертация: 2400 train + 300 test сцен (5.2 ГБ, 43 мин), 64 538 инстансов.
- NUM_REGIONS=8 (при 1 модель падает: 
egion_out_dim > 2), SOLVER.TOTAL_EPOCHS=20.
- Ключи fps-точек: fps8 … fps1024 (региональной голове нужен fps8).
- Запуск: output/xyzibd_full, 161 340 итераций, ~0.15 с/итерация, ETA ~7.5 ч
  (финиш около 05:50).
- Стартовые лоссы: total ~20.4, loss_region 8.5 (было 13–16 на 300 сценах),
  loss_PM_R 0.82, loss_coord_z 8.2.


## Перезапуск с измеренной видимостью (7 декабря, 07:10)

Конвертер исправлен: видимая маска считается по z-buffer (пиксель принадлежит ближайшему
экземпляру), карты XYZ строятся только по видимым пикселям, box_visib и isib_fract
измеряются (доли 0.51–0.99), индексы масок выровнены с записями scene_gt.

Набор: 2400 train + 300 test сцен, 17 мин конвертации. Обучение запущено заново
(output/xyzibd_full), 161 340 итераций, ETA ~6:50 (финиш около 14:10).
Стартовый total loss 31 (выше прежнего — цели стали корректными), loss_coor_z 16.6,
loss_z 0.99.

## Как воспроизвести

1. Конвертация (Windows, `.venv`): `python tools/make_bop_xyzibd.py --limit 0`.
2. fps-точки (WSL, env `gdrn`): скрипт `docs/gdrnet_patch/make_fps_points.sh`.
3. Обучение (WSL, env `gdrn`): `python core/gdrn_modeling/main_gdrn.py --config-file
   configs/gdrn/xyzibd/a6_cPnP_xyzibd.py --num-gpus 1 --opts OUTPUT_DIR=output/xyzibd_full`.
4. Тест движок выполняет сам после обучения, предсказания пишутся в
   `output/xyzibd_full/inference_/xyzibd_test/`.
5. Метрики против BOP-эталона (Windows, `.venv`):
   `python tools/eval_gdrnet_predictions.py --preds <путь к *_preds.pkl>`.

Патчи, без которых сборка не работает на современном стеке, лежат в `docs/gdrnet_patch/`
(`ref/xyzibd.py`, адаптер датасета, конфиг, а также изменённые `dataset_factory.py` и
`engine.py`). Ограничения среды: `NUM_WORKERS=2` — при 4 воркерах загрузчик отдаёт мусорные
индексы; `ASPECT_RATIO_GROUPING=False`.
