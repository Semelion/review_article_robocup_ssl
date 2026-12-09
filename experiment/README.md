# Стенд сравнения алгоритмов выбора передачи (к статье)

Копия кода экспериментов из рабочей папки автора (09.12.2026). Подробности: `README-RU.md`, методика: `МЕТОДИКА-RU.md`, реализации: `ALGORITHMS-RU.md`.

- `common/passlib/` — общие модели движения, признаки и алгоритмы B0, A1 (ZJUNlict), A2 (TIGERs), A3 (RobôCIn); калибровка — `pass_config.json`.
- `common/strategy_shell/`, `common/opponent_shell/` — тактическая оболочка и соперник для StrategyTemplate SPbUnited-Junior (коммит 4952524).
- `tools/build_strategies.py --template <путь к StrategyTemplate>` — собрать папки вариантов `strategies/*`.
- `experiments/runner.py` — сценарные опыты в grSim через PAcmaCS; `analyze.py` — показатели; `make_figures.py` — рисунки статьи.
- `results/` — сводные результаты основного прогона (480 розыгрышей): `report.md`, `summary_*.csv`, `pairwise.csv`, `margin_bins.csv`, `per_trial.csv`.

Полные записи кадров системы зрения (~32 МБ) в репозиторий не включены.
