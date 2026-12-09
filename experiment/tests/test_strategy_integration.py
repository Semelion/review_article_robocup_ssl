#!/usr/bin/env python3
"""
Интеграционная проверка без симулятора: настоящий код StrategyTemplate (Field, маршрутизатор,
действия) + стратегия варианта на фиктивном кадре зрения из сценария.

Запуск ИЗ ПАПКИ СТРАТЕГИИ (загрузчик .env берёт относительный путь):
  cd strategies/A1_ZJUNlict_grid_weighted_sum
  python ../../tests/test_strategy_integration.py
Нужен Python с зависимостями StrategyTemplate (strategy_bridge, numpy, filterpy, python-dotenv).

Проверяется: стратегия создаёт действия вратарю/передающему/получателю, действия проходят
через маршрутизатор без исключений, журнал решений пишется, у передающего удар с
«напряжением» из решения. Физика и исход передачи НЕ проверяются.
"""

import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiments"))
sys.path.insert(0, os.getcwd())  # папка стратегии

tmp = Path(tempfile.mkdtemp())
os.environ.setdefault("PASS_LOG_FILE", str(tmp / "decisions.jsonl"))
os.environ.setdefault("COLOR", "BLUE")
os.environ.setdefault("POLARITY", "1")
os.environ.setdefault("GK", "0")
os.environ.setdefault("ENEMY_GK", "0")
os.environ.setdefault("IS_SIMULATOR_USED", "True")
ctrl = tmp / "control.json"
os.environ["MATCH_CONTROL_FILE"] = str(ctrl)

import scenario_lib  # noqa: E402
from bridge import const  # noqa: E402
from bridge.auxiliary import aux, fld  # noqa: E402
from bridge.const import State  # noqa: E402
from bridge.router.actions.action import ActionDomain, ActionValues  # noqa: E402
from bridge.strategy.strategy import Strategy  # noqa: E402
from bridge.strategy.variant import PASS_ALGO  # noqa: E402


def make_field(inst, t):
    field = fld.Field(const.Color.BLUE)
    s = 1 if field.enemy_goal.center.x > 0 else -1
    for team, pos, is_blue in ((field.b_team, inst["ally"], True), (field.y_team, inst["opp"], False)):
        for rid, p in pos.items():
            r = team[rid]
            for k in range(3):  # несколько обновлений, чтобы фильтр «родил» робота
                r.update(aux.Point(p[0] * s, p[1] * s), 0.0 if s == 1 else 3.14159, t + 0.02 * k)
            r.used(1)
    field.update_ball(aux.Point(inst["ball"][0] * s, inst["ball"][1] * s), t)
    field.update_active_allies([r for r in field.allies if r.is_used() and r.r_id != field.gk_id])
    field.update_active_enemies([r for r in field.enemies if r.is_used() and r.r_id != field.enemy_gk_id])
    field.game_state = State.RUN
    field.active_team = const.Color.ALL
    return field


def main():
    import time

    spec = scenario_lib.load()
    strategy = Strategy()
    problems = []
    for name in spec["scenarios"]:
        inst = scenario_lib.instance(spec, name, 1)
        ctrl.write_text(json.dumps({"state": "RUN", "active": "ALL", "mode": "TRIAL", "updated_at": time.time(),
                                    "trial": {"id": f"{name}-1", "passer": 1, "receiver": 2}}))
        field = make_field(inst, time.time())
        for _ in range(3):
            actions = strategy.process(field)
        names = {i: type(a).__name__ for i, a in enumerate(actions) if a is not None}
        for rid in (0, 1, 2):
            if rid not in names:
                problems.append(f"{name}: нет действия у робота {rid}")
                continue
            vals = ActionValues()
            dom = ActionDomain(field, field.game_state, True, field.allies[rid])
            try:
                actions[rid].process(dom, vals)
            except Exception as e:  # noqa: BLE001
                problems.append(f"{name}: исключение в действии робота {rid}: {e!r}")
        dec = strategy.tactics.last_decision
        print(f"{name:20s} {PASS_ALGO}: gk={names.get(0)} passer={names.get(1)} receiver={names.get(2)} "
              f"pass={dec.has_pass} label={dec.label} volt={dec.voltage} Δ={dec.margin:.2f} {dec.compute_ms:.1f} мс")
        if dec.has_pass and names.get(1) != "KickTo":
            problems.append(f"{name}: передача выбрана, но у передающего {names.get(1)}")
        if dec.has_pass and actions[1].voltage != dec.voltage:
            problems.append(f"{name}: напряжение удара {actions[1].voltage} != {dec.voltage}")
    lines = Path(os.environ["PASS_LOG_FILE"]).read_text().splitlines()
    if not lines:
        problems.append("журнал решений пуст")
    print(f"журнал: {len(lines)} строк")
    if problems:
        print("ОШИБКИ:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print("OK")


if __name__ == "__main__":
    main()
