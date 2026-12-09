# Эксперименты с выбором передачи мяча (к обзорной статье по RoboCup SSL)

Три алгоритма из статьи (модели 1–3) + исходный вариант B0, встроенные в свежую заготовку стратегии SPbUnited (StrategyTemplate, коммит `4952524`, 08.07.2026), и инструменты для их сравнения в grSim.

Состояние на 09.12.2026: выполнен основной прогон в grSim (4 варианта × 8 сценариев × 15 seeds), результаты — `runs/main/analysis/`, рисунки для статьи — `experiments/make_figures.py`.

### Изменения 09.12.2026 (по итогам первых прогонов в grSim)
- Удар выполняет собственное действие `KickTo` (выход за мяч на линию удара, разворот, проезд через мяч со взведённым автоударом). Штатный `Actions.BallGrab` заготовки в grSim не захватывал мяч. Изменение в общей оболочке — одинаково для всех вариантов и соперника.
- В HALT стратегии посылают явную нулевую скорость: иначе PAcmaCS повторяет последнюю команду и роботы «доезжают» после расстановки.
- `runner.py` запускает стратегии в отдельной группе процессов и гасит её целиком: strategy_bridge порождает дочерние процессы, которые иначе оставались работать (нагрузка на Mac доходила до load average 100).
- `runner.py`, `calibrate_ball.py`, `analyze.py` запускать Python из `~/RoboCup-SSL/PAcmaCS/venv` (нужен свежий protobuf; в него доустановлен numpy). Стратегии — Python из `StrategyTemplate/venv`.
- Калибровка: `ball_decel = 840` мм/с² (`common/passlib/pass_config.json`).
- Скрипты запуска на Mac — `mac_scripts/*.command` (двойной щелчок в Finder), логи — `logs/`.

## Состав

```
strategies/
  B0_baseline_fixed/              исходный вариант (фиксированная точка и сила удара)
  A1_ZJUNlict_grid_weighted_sum/  модель 1
  A2_TIGERs_sampling_phases/      модель 2
  A3_RoboCIn_grid_FTOPSIS/        модель 3
  Opponent_fixed/                 неизменяемый соперник
common/                           эталон общего кода (копируется в strategies/* скриптом)
  passlib/                        модели времени, признаки, selectors.py (B0, A1, A2, A3), config.py
  strategy_shell/                 strategy.py + pass_tactics.py (одинаковы во всех вариантах)
  opponent_shell/strategy.py
experiments/
  scenarios.json                  8 сценариев
  runner.py                       сценарные опыты в grSim (и --manual для реальных роботов)
  events.py                       исход передачи по кадрам зрения
  analyze.py                      показатели, ДИ, Фишер+Холм, AUC запаса Δ, отчёт и графики
  static_bench.py                 что выбирает каждый алгоритм в расстановках (без симулятора)
  calibrate_ball.py               калибровка модели мяча в grSim
tools/build_strategies.py         собрать/синхронизировать/проверить папки вариантов
tests/                            проверки без симулятора
runs/static/                      результат статического прогона (картинки S1–S8)
МЕТОДИКА-RU.md                    как оцениваем (определения, показатели, статистика)
ALGORITHMS-RU.md                  реализации и отличия от первоисточников
```

Каждая папка варианта — полная заготовка; отличие между вариантами только в `bridge/strategy/variant.py` (`PASS_ALGO`). Проверка: `python3 tools/build_strategies.py --check`.

## Запуск (Mac, рядом с ~/RoboCup-SSL)

Используется Python из `~/RoboCup-SSL/StrategyTemplate/venv`. Новой заготовке нужен `filterpy`; если его нет:
`~/RoboCup-SSL/StrategyTemplate/venv/bin/pip install filterpy`. Для analyze/static_bench достаточно numpy (графики — matplotlib).

1. Запустить инфраструктуру симулятора: `cd ~/RoboCup-SSL && ./Start.command --sim`. Стратегии через Start-strategy **не** запускать — их запускает runner. В grSim по 3 робота на команду (ID 0, 1, 2), поле Division C.
2. Калибровка мяча (один раз): `python3 experiments/calibrate_ball.py --mode roll`, затем `--mode kick`. Значения из «предложения» записать в `common/passlib/pass_config.json`, например `{"ball_decel": 520, "slide_factor": 0.95}`, и выполнить `python3 tools/build_strategies.py --sync`.
3. Пилот: `python3 experiments/runner.py --variants all --seeds 1-5`. Посмотреть в grSim, что передачи и приём вообще исполняются; затем `--opp-mode static` для проверки без помех.
4. Основной прогон: `python3 experiments/runner.py --variants all --seeds 1-30` (≈ 1,5–2 ч). Можно частями: `--variants A1 --scenarios S2_lane_blocked,S7_central_screen`.
5. Анализ: `python3 experiments/analyze.py runs/<папка>` (несколько папок — объединяются). Отчёт: `runs/<папка>/analysis/report.md`.

Полный матч вариантов: в `~/RoboCup-SSL/match.json` указать `directory` на папки из `strategies/` (относительно `~/RoboCup-SSL` или абсолютный путь) и запустить `./Start-match.command`; стратегии понимают тот же `MATCH_CONTROL_FILE`.

Реальные роботы: `runner.py --manual` (расстановка руками по подсказке, `IS_SIMULATOR_USED=False`). Перед этим откалибровать удар (`kick_mm_per_volt`, `ball_decel`) по записям реальных ударов. Режим не проверялся.

## Проверки без симулятора

```
python3 tests/test_events.py
python3 tests/test_analyze_synthetic.py /tmp/syn && python3 experiments/analyze.py /tmp/syn   # исходы случайные!
python3 experiments/runner.py --selftest
cd strategies/A1_ZJUNlict_grid_weighted_sum && <venv>/bin/python ../../tests/test_strategy_integration.py
python3 experiments/static_bench.py --seeds 0-9 --plot
```

## Что уже видно из статического прогона (не результат игры)

`runs/static/static_summary.md`, 8 сценариев × 10 расстановок; исход передачи здесь не моделируется, это только «что выбрано»:
- A1 и A2 отказываются от передачи, когда безопасной нет (S5: передача в 40 % и 10 % расстановок; S2: 80 % и 50 %); B0 и A3 передают почти всегда.
- A3 при опеке и заслоне (S3, S7) выбирает точки с медианой Δ ≈ −1 с: сетка 24×18 не попадает в узкий безопасный коридор, а компенсирующая агрегация FTOPSIS всё равно даёт им класс «оптимальная/приемлемая».
- Время решения (облачная машина): B0 < 1 мс, A2 ≈ 2 мс, A3 ≈ 6 мс, A1 ≈ 15 мс — близко к такту 16–20 мс.
Это гипотезы для проверки в grSim; методика — в МЕТОДИКА-RU.md.
