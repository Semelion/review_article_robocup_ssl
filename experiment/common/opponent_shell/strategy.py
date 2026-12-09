"""
Неизменяемая стратегия соперника для опытов с передачей (основа — StrategyTemplate SPbUnited-Junior).

Ничего не знает об алгоритмах передачи. Поведение (OPP_MODE, переменная окружения):
  active    (по умолчанию) — вратарь; «прессинг»: ближний к мячу полевой встаёт между мячом
            и своими воротами и забирает свободный мяч; «опека»: второй полевой закрывает
            линию передачи на ближайшего к мячу соперника без мяча; летящий мяч оба
            пытаются перехватить, если успевают;
  static    — роботы стоят на местах расстановки (проверка исполнения передачи без помех);
  press_only — только прессинг, второй полевой стоит.
"""

import os
from time import time  # type: ignore  # noqa: F401
from typing import Optional

from bridge import const
from bridge.auxiliary import aux, fld, rbt  # type: ignore  # noqa: F401
from bridge.const import State as GameStates
from bridge.router.actions import Action, Actions, StrategyActions
from bridge.router.actions.action import ActionDomain, ActionValues
from bridge.router.actions.dumb_actions import DumbActions

MODE = os.getenv("OPP_MODE", "active")
CLEAR_VOLT = 10


class KickTo(Action):
    """
    Удар по цели: выйти за мяч на линию удара (обходя мяч), развернуться,
    затем ехать через мяч со взведённым автоударом (grSim бьёт при касании).
    Замена Actions.BallGrab заготовки, который в grSim не захватывал мяч.
    """

    BEHIND = const.ROBOT_R + const.BALL_R + 60
    FINAL_SPEED = 700.0

    def __init__(self, target: aux.Point, voltage: int) -> None:
        self.target = target
        self.voltage = int(voltage)
        self.final = False

    def use_behavior_of(self, domain: ActionDomain, current_action: ActionValues) -> list[Action]:
        ball = domain.field.ball.get_pos()
        robot = domain.robot.get_pos()
        u = (self.target - ball).unity()
        ang = u.arg()
        rel = ball - robot
        along = aux.scal_mult(rel, u)
        lateral = abs(aux.vec_mult(rel, u))
        head_err = abs(aux.wind_down_angle(domain.robot.get_angle() - ang))
        behind = ball - u * self.BEHIND
        self.final = 0 < along < self.BEHIND + 120 and lateral < 40 and head_err < 0.25
        if self.final:
            return [Actions.GoToPointIgnore(ball + u * 60, ang)]
        if along < 40 or lateral > 2 * const.ROBOT_R:
            return [Actions.GoToPoint(behind, ang)]  # обход мяча (мяч — препятствие)
        return [Actions.GoToPointIgnore(behind, ang)]

    def behavior(self, domain: ActionDomain, current_action: ActionValues) -> None:
        if self.final:
            current_action.auto_kick = 1
            current_action.kicker_voltage = self.voltage
            if current_action.vel.mag() > self.FINAL_SPEED:
                current_action.vel = current_action.vel.unity() * self.FINAL_SPEED


class Strategy:
    def __init__(self) -> None:
        self.we_active = False
        self.home: dict[int, aux.Point] = {}
        self.home_trial = None
        print(f"[opponent] mode {MODE}, color {const.COLOR.name}")

    def process(self, field: fld.Field) -> list[Optional[Action]]:
        if field.game_state not in [GameStates.KICKOFF, GameStates.PENALTY]:
            self.we_active = field.active_team in [const.Color.ALL, field.ally_color]
        else:
            self.we_active = field.active_team == field.ally_color
        actions: list[Optional[Action]] = [None] * const.TEAM_ROBOTS_MAX_COUNT
        if field.game_state == GameStates.HALT:
            self.home = {}
            # явная нулевая скорость: иначе PAcmaCS повторяет последнюю команду и роботы «доезжают»
            for r in field.active_allies(True):
                actions[r.r_id] = Actions.Velocity(aux.Point(0, 0), 0.0, control_angle_by_speed=True)
            return actions
        if field.game_state == GameStates.RUN or (
            field.game_state in (GameStates.KICKOFF, GameStates.FREE_KICK) and self.we_active
        ):
            self.run(field, actions)
        else:
            self.hold(field, actions)
        return actions

    # ------------------------------------------------------------------
    def goalkeeper(self, field: fld.Field, gk: rbt.Robot) -> Action:
        ball = field.ball.get_pos()
        goal = field.ally_goal
        if field.is_ball_moves_to_goal() and field.ball.get_vel().mag() > 400:
            return StrategyActions.CatchBall()
        if aux.is_point_inside_poly(ball, goal.hull) and field.ball.get_vel().mag() < 300:
            return KickTo(aux.Point(0, goal.center.y), CLEAR_VOLT)
        target = goal.center + (ball - goal.center).unity() * 250
        if not aux.is_point_inside_poly(target, goal.hull):
            target = aux.nearest_point_in_poly(target, goal.hull)
        return Actions.GoToPoint(target, aux.angle_to_point(gk.get_pos(), ball))

    def hold(self, field: fld.Field, actions: list[Optional[Action]]) -> None:
        ball = field.ball.get_pos()
        for r in field.active_allies(True):
            if r.r_id == field.gk_id:
                actions[r.r_id] = self.goalkeeper(field, r)
            else:
                actions[r.r_id] = Actions.GoToPoint(r.get_pos(), aux.angle_to_point(r.get_pos(), ball))

    def run(self, field: fld.Field, actions: list[Optional[Action]]) -> None:
        ball = field.ball.get_pos()
        ball_vel = field.ball.get_vel()
        allies = field.active_allies(True)
        players = [r for r in allies if r.r_id != field.gk_id]
        for r in allies:
            if r.r_id == field.gk_id:
                actions[r.r_id] = self.goalkeeper(field, r)
            if r.r_id not in self.home:
                self.home[r.r_id] = r.get_pos()
        if not players:
            return
        if MODE == "static":
            for r in players:
                actions[r.r_id] = Actions.GoToPoint(self.home[r.r_id], aux.angle_to_point(r.get_pos(), ball))
            return

        goal = field.ally_goal.center
        attackers = field.active_enemies(False)  # для соперника «враги» — наша команда
        holder = field.robot_with_ball
        we_have = holder is not None and holder in players
        # мяч свободен, только если рядом нет ни одного робота нашей команды-соперника
        ball_free = holder is None and all(aux.dist(a.get_pos(), ball) > 250 for a in attackers)
        moving = ball_vel.mag() > 600 and not we_have

        ranked = sorted(players, key=lambda r: aux.dist(r.get_pos(), ball))
        presser = ranked[0]
        marker = ranked[1] if len(ranked) > 1 else None

        # ---------- прессинг
        if we_have:
            aim = field.enemy_goal.center
            actions[presser.r_id] = KickTo(aim, CLEAR_VOLT)
        elif moving:
            actions[presser.r_id] = self.intercept_or_wait(field, presser)
        elif ball_free and ball_vel.mag() < 600:
            actions[presser.r_id] = KickTo(field.enemy_goal.center, CLEAR_VOLT)
        else:
            block = ball + (goal - ball).unity() * (2 * const.ROBOT_R + 60)
            actions[presser.r_id] = Actions.GoToPoint(block, aux.angle_to_point(block, ball))

        # ---------- опека / перехват
        if marker is None:
            return
        if MODE == "press_only":
            actions[marker.r_id] = Actions.GoToPoint(self.home[marker.r_id], aux.angle_to_point(marker.get_pos(), ball))
            return
        if moving:
            actions[marker.r_id] = self.intercept_or_wait(field, marker)
            return
        free_att = [a for a in attackers if a != holder]
        if free_att:
            target_att = min(free_att, key=lambda a: aux.dist(a.get_pos(), ball))
            ap = target_att.get_pos()
            # встать на линии мяч -> опекаемый, ближе к опекаемому, со смещением к своим воротам
            spot = ap + (ball - ap).unity() * 350 + (goal - ap).unity() * 120
            actions[marker.r_id] = Actions.GoToPoint(spot, aux.angle_to_point(spot, ball))
        else:
            actions[marker.r_id] = Actions.GoToPoint(self.home[marker.r_id], aux.angle_to_point(marker.get_pos(), ball))

    def intercept_or_wait(self, field: fld.Field, robot: rbt.Robot) -> Action:
        """Перехват катящегося мяча: ближайшая точка его линии, если она впереди мяча."""
        ball = field.ball.get_pos()
        vel = field.ball.get_vel()
        pnt = aux.closest_point_on_line(ball, ball + vel, robot.get_pos(), "R")
        if aux.dist(pnt, robot.get_pos()) < 900:
            return Actions.GoToPointIgnore(pnt, aux.angle_to_point(pnt, ball), ball_catching=True)
        return Actions.GoToPoint(pnt, aux.angle_to_point(robot.get_pos(), ball))
