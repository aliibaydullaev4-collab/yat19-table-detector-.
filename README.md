# YAT-19: поиск и локализация таблиц

Проект по курсу «Компьютерное зрение. Часть 1» (СФУ, КИ23-12Б). Задача: на сканах страниц набора **YAT-19**
определить, есть ли на странице таблица, и для каждой таблицы получить **четыре угловые точки** (TL, TR, BR, BL).

Пайплайн: `ZIP/папка → разбиение по архивам → предобработка (обрезка рамки, разрезание разворота по корешку) → детектор → 4 угла → порог по val → метрики на test`.
Сканы YAT-19 часто содержат **развороты** (две страницы в кадре): такие кадры режутся по корешку, таблицы ищутся на каждой странице отдельно (`preprocess.split_spreads` в конфиге; в `predictions.json` у таблицы поле `page`: left/right/single, на картинках линия разреза оранжевая).

## Ссылки
- **Датасет YAT-19:** https://huggingface.co/datasets/konstantinkozhin/YAT-19 (лицензия MIT; в репозиторий не загружается; один ZIP-пакет ~5000 страниц кладётся в `data/`)
- **Веса модели:** [microsoft/table-transformer-detection](https://huggingface.co/microsoft/table-transformer-detection)
  (Table Transformer на базе DETR, обучен на PubTables-1M; скачиваются автоматически при первом запуске режима `tatr`).
  Собственные веса в кейсе 2 не обучались.
- Литература: [DETR](https://arxiv.org/abs/2005.12872), [PubTables-1M / Table Transformer](https://arxiv.org/abs/2110.00061).

## Структура
```
configs/exp1.yaml        конфигурация эксперимента (зерно, разбиение, предобработка, модель, пороги)
src/data.py              чтение ZIP/папки, разбиение train/val/test по архивам
src/prepare_data.py      подготовка данных: проверка архива, статистика, splits.json
src/preprocess.py        обрезка чёрной рамки сканера, разрезание разворотов, масштаб, CLAHE
src/detectors.py         GridDetector (бейзлайн) и TATRDetector (Table Transformer)
src/corners.py           4 угла: упорядочивание, IoU четырёхугольников, уточнение рамки
src/metrics.py           P/R/F1, AP@0.5, страничные метрики, ошибка углов, подбор порога
src/run.py               инференс + настройка порога на val + оценка на test
src/detect_all.py        обработка ВСЕГО ZIP: страницы с таблицами + 4 угла каждой таблицы (практическая №2)
src/export_metrics.py    сборка таблицы метрик из results/*/metrics.json
src/synth.py             генератор синтетических страниц для проверки пайплайна
tests/test_smoke.py      сквозной тест на синтетике
tests/test_spread.py     проверка разрезания разворотов
notebooks/run_on_yat19_colab.ipynb   запуск на реальных данных в Google Colab (GPU)
results/                 метрики, предсказания, примеры (без больших файлов)
results/demo6/           5 страниц YAT-19 с отмеченными углами (tables_demo.json, *_corners.jpg, montage.jpg)
```

## Установка
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Для режима `grid` достаточно numpy/opencv/pyyaml/matplotlib. Для `tatr` нужны `torch`, `transformers`, `timm` (лучше GPU).
Фактические версии библиотек записываются в `results/<запуск>/metrics.json` (поле `env`).

## Быстрая проверка (синтетика, без данных и без GPU)
```bash
python tests/test_smoke.py                       # сквозной тест, ~1 мин
python -m src.synth --n 400 --seed 0             # data/synthetic_subset.zip + разметка
python -m src.run --source data/synthetic_subset.zip --annotations data/synthetic_gold.json --tag grid_crop
python -m src.run --source data/synthetic_subset.zip --annotations data/synthetic_gold.json \
                  --tag grid_nocrop --set preprocess.crop_border=false
python -m src.export_metrics > results/metrics_table.md
```

## Запуск на YAT-19
```bash
# 1. данные: положите ZIP в data/yat19_subset.zip, затем
python -m src.prepare_data --source data/yat19_subset.zip          # статистика + results/splits.json

# 2. инференс без разметки (порог из конфига: grid 0.5, tatr 0.7)
python -m src.run --backend grid --tag yat_grid
python -m src.run --backend tatr --tag yat_tatr                     # нужен torch + transformers + интернет

# 3. с ручной разметкой (data/gold_tables.json, формат см. data/README.md): порог подбирается по F1 на val,
#    метрики считаются на test
python -m src.run --backend tatr --annotations data/gold_tables.json --tag yat_tatr_eval
```
Результат каждого запуска в `results/<tag>/`: `predictions.json` (4 угла каждой таблицы), `metrics.json`
(метрики, статистика, конфиг, версии), `montage.jpg` (примеры), `vis/` (картинки; не коммитятся).
Формат предсказания:
```json
"page_0001.jpg": {"has_table": true, "tables": [{"corners": {"TL": [x,y], "TR": [x,y], "BR": [x,y], "BL": [x,y]}, "score": 0.97}]}
```

## «Обучение» и настройка
В кейсе 2 веса **не дообучались**: Table Transformer используется как есть, настраивается порог уверенности
(максимум F1 на валидации, середина плато). Дообучение на размеченных страницах YAT-19 запланировано на следующий этап.

## Результаты
Таблица метрик на **синтетическом** наборе (400 страниц: 317/34/49 train/val/test; в тесте 22 таблицы). Это проверка корректности
пайплайна, а не оценка качества на YAT-19; идеальные значения здесь ожидаемы.

| Запуск | Модель | Порог | Precision | Recall | F1 | AP@0.5 | F1 страницы | Ошибка углов |
|---|---|---|---|---|---|---|---|---|
| grid_crop (с обрезкой рамки) | Grid Detection | 0.75 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.20 % |
| grid_nocrop (без обрезки) | Grid Detection | 0.95 | 0.882 | 0.682 | 0.769 | 0.659 | 0.867 | 1.17 % |

Главный вывод: чёрная граница сканера без обрезки превращается в «таблицу размером со страницу» и поглощает настоящие таблицы.
Метрики на реальных страницах YAT-19 (Grid Detection и Table Transformer) — см. `results/metrics_table.md` после запуска.

Примеры (зелёный контур — таблица, красные точки — четыре угла):

![примеры](results/figures/fig_examples.png)
![эффект обрезки рамки](results/figures/fig_crop.png)
![F1 от порога](results/figures/fig_f1_thr.png)

## Практическая №2: все страницы ZIP → страницы с таблицами и 4 угла

```bash
# весь ZIP (~5000 страниц); можно прервать и запустить снова — продолжит с места остановки
python -m src.detect_all --source data/yat19_subset.zip --backend tatr --tag all_tatr --thr 0.7
python -m src.detect_all --source data/yat19_subset.zip --backend grid --tag all_grid --thr 0.5
# порог можно взять из запуска с разметкой:  --thr_from results/yat_tatr_eval/metrics.json
```

Результат в `results/<tag>/`:

| Файл | Что внутри |
|---|---|
| `tables_all.json` | для каждой страницы: `has_table` и 4 угла (TL, TR, BR, BL) каждой таблицы |
| `pages_with_tables.csv` | список страниц с таблицами: имя, число таблиц, макс. уверенность |
| `labels_prefill.json` | те же таблицы в формате `gold_tables.json` — основа для ручной проверки |
| `summary.json` | число страниц, страниц с таблицами, таблиц, порог, версии, конфиг |
| `vis_tables/`, `montage_tables.jpg` | картинки с нарисованными углами |

Рекомендуемый порядок: `detect_all` → в LabelMe/CVAT исправить таблицы на ~100 страницах из `labels_prefill.json`
→ сохранить как `data/gold_tables.json` → `src.run --annotations ...` для метрик.

### Пример результата на страницах YAT-19
Файл `results/demo6/tables_demo.json` и картинки `results/demo6/*_corners.jpg`: 5 страниц-разворотов, 4 из них с таблицами
(8 таблиц), одна без таблицы. Углы TL, TR, BR, BL поставлены вручную (классический Grid Detection на этих превью
шириной 640 px таблиц не нашёл).

![пример](results/demo6/montage.jpg)

## Воспроизводимость
Зерно 42; разбиение сохраняется в `results/splits.json`; повторный запуск даёт побайтово одинаковый `predictions.json`
(проверено на синтетике). Страницы одного архива всегда попадают в одну выборку (ключ группировки — `data.default_group`;
проверьте его на реальных именах файлов).

## Ограничения
- Table Transformer обучен на печатных научных статьях; на рукописных страницах XIX века возможен сдвиг домена.
- Режим `tatr` реализован по документации `transformers`; его оценка на YAT-19 выполняется отдельно.
- Grid Detection требует линованных таблиц; соседние таблицы вплотную могут сливаться.
- Таблица, идущая через весь разворот, выдаётся как две таблицы (по одной на страницу); линия корешка оценивается эвристически.
- На обложках и страницах с тёмным фоном возможны ложные срабатывания с невысокой уверенностью.
- Метрики в таблице получены на синтетике.

## Авторы и лицензия
А.Г. Ибайдуллаев, С.Р. Вализода (КИ23-12Б). Код — MIT, см. `LICENSE`. Лицензия данных YAT-19 определяется его источником.
