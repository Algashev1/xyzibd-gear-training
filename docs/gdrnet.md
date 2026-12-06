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
