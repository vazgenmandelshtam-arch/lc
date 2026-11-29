# LC Particle-Tracking Pipeline

Пайплайн компьютерного зрения для детекции, трекинга мелких частиц-трейсеров (1–8 мкм) и пространственного картирования вихревых потоков в каплях нематических жидких кристаллов (ЖК) под поляризационным микроскопом (POM).

## Возможности
- **Входные форматы:** видеофайлы (`.avi`, `.mp4`), многостраничные 8/12/16-битные TIFF-стеки (`.tif`, `.tiff`), а также папки с последовательностью кадров (поддержка кириллических путей Windows).
- **Предобработка:** скользящий временной медианный фон, подавление дрейфующих полос поляризатора на знаковом остатке и white Top-Hat.
- **Детекция:** масштабный DoG-детектор (`small_blob`) с отсевом 1D-гребней по Гессиану (защита от мениска капли и доменных стенок) и запасной контурный режим (`contour_morph`) с фильтром округлости.
- **Трекинг и карты потоков:** Hungarian-связывание с гейтингом, скользящие временные окна, карты медианной скорости, SD, среднего направления, круговой дисперсии и розы направлений.

## Структура проекта
- `configs/config.yaml` — единый источник всех параметров пайплайна.
- `main.py` — полный прогон: загрузка -> предобработка -> детекция -> трекинг -> карты потоков (`debug_out/`).
- `src/` — модули пайплайна (`preprocess.py`, `detector.py`, `tracker.py`, `grid_analysis.py`, `visualize.py`).
- `tools/calibrate.py` — перебор порогов `snr_min × tophat_radius` -> `calibration_grid.png`.
- `tools/inspect_frame.py` — диагностика одного кадра (`inspect_prep.png`, `inspect_scores.png`).
- `tools/render_overlay.py` — рендер видео с детекциями, ID треков и 15-кадровыми хвостами.
- `tools/make_synth.py` — генератор синтетического вихревого видео + ground truth (`data/`).

---

## 1. Развёртывание окружения (Windows)

Требуется Python 3.12+. Из корня репозитория выполните:

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Проверка на синтетических данных

```bat
.venv\Scripts\python -m tools.make_synth
.venv\Scripts\python main.py
```

Результаты (`tracks_overlay.png`, `flow_maps.png`, `gt_compare.png`, `grid_stats.npz`) сохранятся в `debug_out/`.

## 3. Работа с новым видео с микроскопа

1. Откройте `configs/config.yaml` и задайте:
   - `paths.video` — путь к вашему видео, `.tif`/`.tiff`-стеку или папке с кадрами;
   - `camera.fps` — реальную частоту съёмки (кадр/с);
   - `camera.um_per_px` — реальный масштаб оптики (мкм/px);
   - `paths.gt_file: null` (или оставьте как есть — при отсутствии файла шаг GT будет пропущен).

2. Подберите параметры детекции на новом видео:
   ```bat
   .venv\Scripts\python -m tools.calibrate
   ```
   Откройте `debug_out/calibration_grid.png`, выберите сочетание `snr_min` и `tophat_radius` с минимумом ложных срабатываний на текстуре ЖК и границах капли, затем перенесите эти значения в `configs/config.yaml` (`detector.small_blob.snr_min` и `preprocess.tophat_radius`).
   При необходимости для детальной диагностики одного кадра используйте:
   ```bat
   .venv\Scripts\python -m tools.inspect_frame
   ```

3. Запустите основной расчёт:
   ```bat
   .venv\Scripts\python main.py
   ```
   И проверьте итоговые карты в `debug_out/tracks_overlay.png` и `debug_out/flow_maps.png`.
   Для крупных частиц (> ~8 px) переключите `detector.mode: "contour_morph"` в `configs/config.yaml`.

4. Для визуального контроля динамики треков отрендерите видео-оверлей:
   ```bat
   .venv\Scripts\python -m tools.render_overlay
   ```
   По умолчанию видео сохраняется в `debug_out_ag/tracks_demo.mp4` (длину хвоста и путь вывода можно задать через `--tail` и `--out`).
