# Раунды 1–2: обучение и улучшение конвейера на GPU

Материалы трёх последовательных прогонов (декабрь 2026, RTX 4080 SUPER, PyTorch 2.11.0+cu128,
Ultralytics 8.4.231). Исходный код генератора и структура релизов не менялись; добавлены скрипты
обучения/оценки и веса.

| Документ | Что внутри |
|---|---|
| [REPORT.md](REPORT.md) | Первый прогон: 24 эпохи, детектор 512, 5 моделей точек, глубина v4, реальные кадры |
| [REPORT_IMPROVED.md](REPORT_IMPROVED.md) | Второй прогон: 40 эпох, 5 вариантов кропов, детектор 640, ансамбль глубины |
| [REPORT_ROUND2.md](REPORT_ROUND2.md) | Третий прогон: детектор на реальном домене, 11m-pose, 320 px, пороги классов |
| [ROUND2.md](ROUND2.md), [IMPROVEMENTS.md](IMPROVEMENTS.md) | Рабочие заметки по ходу экспериментов |

## Итоговые метрики

| Показатель | 1-й прогон | 2-й прогон | 3-й прогон | Опубликовано |
|---|---:|---:|---:|---:|
| Детектор 15 классов, mAP50-95 (синт. тест) | 0,625 | 0,643 | **0,667** | 0,625 |
| Модели точек, mAP50 (среднее по 5) | 0,680 | 0,723 | **0,738** | 0,699 |
| Табл. 3 статьи, AP | 79,41 % | 82,64 % | **85,17 %** | 82,01 % |
| KP5 real, точных поз (детектор / эталон) | 240 / 300 | 585 / 638 | **711 / 736** | 284 / 408 |
| Глубина шестерни, медиана (тест) | 5,93 мм | 5,60 мм | **5,60 мм** | 5,79 мм |

## Веса

`models/round2/`:

- `detect_yolo11s_parts15_realmix.pt` — 15-классовый детектор, дообучен на синтетике и реальных кадрах
  сцен 15–70 (целевые сцены KP5 не использовались);
- `obj_000002_y11s_11m_best.pt` — YOLO11m-pose для шестерни (40 эпох, 5 вариантов кропов);
- `obj_000004_y11s_320_best.pt` — YOLO11s-pose для фланца, вход 320 px (в каскаде тоже 320);
- `obj_000008/16/17_y11s_best.pt` — YOLO11s-pose, 40 эпох, 256 px;
- `depth_fixed_gv3.pt`, `depth_ens_lr7.pt`, `depth_ens_lr15.pt` — ансамбль сетей глубины для шестерни.

## Метрики и рисунки

- `docs/results/final_metrics.json` — синтетика + KP5 real + табл. 3 (3-й прогон).
- `docs/results/round2_metrics.json` — детектор realmix, модели точек, KP5 real, табл. 3.
- `docs/results/table3_round2.csv` — итоговая табл. 3 (AP 85,17 %).
- `docs/figures/pipeline_round2.png`, `pipeline_final_scene10.png` — примеры работы каскада.

## Скрипты

- `tools/train_kp5_run.py`, `tools/train_detector_run.py` — обучение моделей точек и детектора.
- `tools/build_detector_mix.py`, `tools/build_binary_dataset.py` — сборка смешанного/бинарного датасетов.
- `tools/kp5_real_improved.py` — оценка KP5 на реальных кадрах с опциями `--conf-map`, `--kp-imgsz-map`,
  `--extra-det`, слиянием глубины.
- `tools/eval_run.py`, `tools/eval_depth_v4.py`, `tools/eval_depth_ensemble.py` — метрики.
- `tools/infer_pipeline.py` — сквозной инференс детектор → точки → PnP с наложением.
- `tools/download_release.py`, `tools/download_ranges.py`, `tools/download_release.ps1` — загрузка релизов.
- `tools/run_final_evals.py`, `tools/run_final_round2.py`, `tools/run_training_chain.py` — оркестрация.

Данные (`work/datasets`, `work/crops`, `work/depth`, `work/runs`) в репозиторий не входят и исключены
в `.gitignore`; их можно восстановить командами из отчётов.
