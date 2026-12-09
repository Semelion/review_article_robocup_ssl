"""
Стратегия для экспериментов с передачей мяча (основа — StrategyTemplate SPbUnited-Junior).

Файл одинаков во всех папках strategies/*; вариант алгоритма задаётся в variant.py.
Состояния игры: RUN — тактика передач (pass_tactics.py); остальные — простые расстановки,
достаточные для тренировочного матча (match_runner.py) и сценарных опытов (runner.py).
"""

# !v DEBUG ONLY
import math  # type: ignore  # noqa: F401
from time import time  # type: ignore  # noqa: F401
from typing import Optional

from bridge import const
from bridge.auxiliary import aux, fld, rbt  # type: ignore  # noqa: F401
from bridge.const import State as GameStates
from bridge.router.actions import Action, Actions
from bridge.strategy.pass_tactics import PassTactics
from bridge.strategy.variant import PASS_ALGO


class Strategy:
    """Main class of strategy"""

    def __init__(self) -> None:
        self.we_active = False
        self.tactics = PassTactics(PASS_ALGO)
        print(f"[pass-experiments] variant {PASS_ALGO}, color {const.COLOR.name}")

    def match_mode(self) -> bool:
        return self.tactics.ctrl.get().get("mode", "MATCH") != "TRIAL"

    def process(self, field: fld.Field) -> list[Optional[Action]]:
        """Game State Management"""
        if field.game_state not in [GameStates.KICKOFF, GameStates.PENALTY]:
            self.we_active = field.active_team in [const.Color.ALL, field.ally_color]
        else:
            self.we_active = field.active_team == field.ally_color

        actions: list[Optional[Action]] = [None] * const.TEAM_ROBOTS_MAX_COUNT
        state = field.game_state

        if state == GameStates.HALT:
            # явная нулевая скорость: иначе PAcmaCS повторяет последнюю команду и роботы «доезжают»
            for r in field.active_allies(True):
                actions[r.r_id] = Actions.Velocity(aux.Point(0, 0), 0.0, control_angle_by_speed=True)
            return actions
        if state == GameStates.RUN:
            self.tactics.run(field, actions, self.match_mode())
        elif state in (GameStates.KICKOFF, GameStates.FREE_KICK) and self.we_active:
            self.tactics.run(field, actions, True)
        elif state in (GameStates.PREPARE_KICKOFF, GameStates.KICKOFF):
            self.formation(field, actions, kickoff=True)
        else:  # STOP, FREE_KICK соперника, BALL_PLACEMENT, PENALTY, TIMEOUT
            self.formation(field, actions, kickoff=False)
        return actions

    def formation(self, field: fld.Field, actions: list[Optional[Action]], kickoff: bool) -> None:
        """Расстановка на своей половине; в STOP маршрутизатор сам держит дистанцию до мяча."""
        s = 1 if field.enemy_goal.center.x > 0 else -1
        ball = field.ball.get_pos()
        allies = field.active_allies(True)
        gk = next((r for r in allies if r.r_id == field.gk_id), None)
        if gk is not None:
            actions[gk.r_id] = self.tactics.goalkeeper(field, gk)
        players = sorted([r for r in allies if r.r_id != field.gk_id], key=lambda r: aux.dist(r.get_pos(), ball))
        if kickoff and self.we_active:
            spots = [(-250, 0), (-500, 800)]
        elif kickoff:
            spots = [(-700, 350), (-700, -350)]
        else:
            spots = None
        for i, robot in enumerate(players):
            if spots is not None and i < len(spots):
                target = aux.Point(spots[i][0] * s, spots[i][1] * s)
            else:
                target = robot.get_pos()
            actions[robot.r_id] = Actions.GoToPoint(target, aux.angle_to_point(target, ball))
