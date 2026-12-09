"""
Тактическая оболочка для экспериментов с передачей. ОДИНАКОВА во всех вариантах (B0, A1, A2, A3):
меняется только объект выбора передачи (bridge/strategy/variant.py -> PASS_ALGO).

Роли: вратарь (GK), передающий (с мячом), получатель (второй полевой).
Режимы:
  TRIAL — сценарный розыгрыш от experiments/runner.py: роли заданы в управляющем файле,
          передающий только передаёт (не бьёт), получатель после приёма бьёт по воротам;
  MATCH — обычная игра (матч или ручной запуск): владелец мяча бьёт, если шанс удара
          высок, иначе передаёт выбранным алгоритмом.

Журнал решений: переменная окружения PASS_LOG_FILE (JSONL), по строке на такт + события.
"""

from __future__ import annotations

import json
import math
import os
from time import time
from typing import Any, Optional

import numpy as np

from bridge import const
from bridge.auxiliary import aux, fld, rbt
from bridge.const import State as GameStates
from bridge.passlib import load_config, make_selector
from bridge.passlib import models as PM
from bridge.passlib.models import Decision, Snapshot
from bridge.router.actions import Action, Actions, StrategyActions
from bridge.router.actions.action import ActionDomain, ActionValues
from bridge.router.actions.dumb_actions import DumbActions

KICK_SPEED_DETECT = 700.0  # мм/с: мяч считается отправленным
POSSESS_DIST = 170.0  # мм: центр робота — центр мяча


# ======================================================================================
# Действия
# ======================================================================================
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


class OneTouch(Action):
    """Встать на линию мяча так, чтобы ударное устройство смотрело на цель, и бить без остановки."""

    def __init__(self, aim: aux.Point, voltage: int) -> None:
        self.aim = aim
        self.voltage = int(voltage)

    def use_behavior_of(self, domain: ActionDomain, current_action: ActionValues) -> list[Action]:
        ball = domain.field.ball.get_pos()
        start = domain.field.ball_start_point
        robot = domain.robot.get_pos()
        hit = aux.closest_point_on_line(start, ball, robot, "R")
        heading = aux.angle_to_point(hit, self.aim)
        offset = aux.rotate(aux.RIGHT, heading) * (const.ROBOT_R + const.BALL_R - 10)
        return [Actions.GoToPointIgnore(hit - offset, heading, ball_catching=True)]

    def behavior(self, domain: ActionDomain, current_action: ActionValues) -> None:
        current_action.auto_kick = 1
        current_action.kicker_voltage = self.voltage
        current_action.dribbler_speed = 0


# ======================================================================================
# Вспомогательное
# ======================================================================================
class ControlFile:
    """Чтение общего управляющего файла (MATCH_CONTROL_FILE) с кэшем."""

    def __init__(self) -> None:
        self.path = os.getenv("MATCH_CONTROL_FILE")
        self.data: dict[str, Any] = {}
        self.read_at = 0.0

    def get(self) -> dict[str, Any]:
        if self.path and time() - self.read_at > 0.05:
            self.read_at = time()
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    self.data = json.load(f)
            except (OSError, ValueError):
                pass
        return self.data


class DecisionLog:
    def __init__(self) -> None:
        path = os.getenv("PASS_LOG_FILE")
        self.f = open(path, "a", encoding="utf-8", buffering=1) if path else None

    def write(self, rec: dict[str, Any]) -> None:
        if self.f is not None:
            rec["t"] = round(time(), 4)
            self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def np_of(p: aux.Point, s: int) -> np.ndarray:
    return np.array([p.x * s, p.y * s], dtype=float)


def pt_of(a, s: int) -> aux.Point:
    return aux.Point(float(a[0]) * s, float(a[1]) * s)


# ======================================================================================
# Тактика
# ======================================================================================
class PassTactics:
    def __init__(self, algo: str) -> None:
        self.algo = algo
        self.cfg = load_config(os.getenv("PASS_CONFIG"))
        self.selector = make_selector(algo, self.cfg)
        self.ctrl = ControlFile()
        self.log = DecisionLog()
        self.trial_id: Any = None
        self.reset_trial()
        self.passer_id: Optional[int] = None

    # -------------------------------------------------------------- состояние розыгрыша
    def reset_trial(self) -> None:
        self.phase = "PREP"  # PREP -> FLIGHT -> RECEIVED/LOST
        self.last_decision: Optional[Decision] = None
        self.kick_decision: Optional[Decision] = None
        self.hold_start: Optional[float] = None
        self.flight_start = 0.0
        self.selector.reset()

    # -------------------------------------------------------------- геометрия
    def sign(self, field: fld.Field) -> int:
        return 1 if field.enemy_goal.center.x > 0 else -1

    def snapshot(self, field: fld.Field, passer: rbt.Robot, receiver: rbt.Robot) -> Snapshot:
        s = self.sign(field)
        opps = field.active_enemies(True)
        return Snapshot.make(
            ball=np_of(field.ball.get_pos(), s),
            ball_vel=np_of(field.ball.get_vel(), s),
            passer=np_of(passer.get_pos(), s),
            receiver=np_of(receiver.get_pos(), s),
            receiver_vel=np_of(receiver.get_vel(), s),
            opps=[np_of(r.get_pos(), s) for r in opps] if opps else np.zeros((0, 2)),
            opps_vel=[np_of(r.get_vel(), s) for r in opps] if opps else np.zeros((0, 2)),
            t=time(),
        )

    def goal_aim(self, field: fld.Field, frm: aux.Point) -> tuple[aux.Point, float]:
        s = self.sign(field)
        opps = field.active_enemies(True)
        snap = Snapshot.make(ball=np_of(frm, s), passer=np_of(frm, s), receiver=np_of(frm, s),
                             opps=[np_of(r.get_pos(), s) for r in opps] if opps else np.zeros((0, 2)))
        p, open_frac = PM.best_goal_point(np_of(frm, s), snap, self.cfg)
        chance = float(PM.goal_chance(np_of(frm, s)[None], snap, self.cfg)[0])
        return pt_of(p, s), chance

    def support_point(self, field: fld.Field, receiver: rbt.Robot) -> aux.Point:
        """Общая позиция получателя, если алгоритм не вернул точки: впереди мяча, на другом фланге."""
        s = self.sign(field)
        b = np_of(field.ball.get_pos(), s)
        L, W = self.cfg["field_half_length"], self.cfg["field_half_width"]
        x = float(np.clip(b[0] + 1000, -L + 900, L - 900))
        y = -math.copysign(700, b[1]) if abs(b[1]) > 100 else 700
        return pt_of((x, float(np.clip(y, -W + 300, W - 300))), s)

    # -------------------------------------------------------------- вратарь (общий)
    def goalkeeper(self, field: fld.Field, gk: rbt.Robot) -> Action:
        ball = field.ball.get_pos()
        goal = field.ally_goal
        if field.is_ball_moves_to_goal() and field.ball.get_vel().mag() > 400:
            return StrategyActions.CatchBall()
        if aux.is_point_inside_poly(ball, goal.hull) and field.ball.get_vel().mag() < 300:
            return KickTo(aux.Point(0, goal.center.y), self.cfg["shot_volt"])
        target = goal.center + (ball - goal.center).unity() * 250
        if not aux.is_point_inside_poly(target, goal.hull):
            target = aux.nearest_point_in_poly(target, goal.hull)
        return Actions.GoToPoint(target, aux.angle_to_point(gk.get_pos(), ball))

    # -------------------------------------------------------------- основной такт
    def run(self, field: fld.Field, actions: list[Optional[Action]], match_mode: bool) -> None:
        ctrl = self.ctrl.get()
        trial = ctrl.get("trial") if not match_mode else None
        if trial is not None and trial.get("id") != self.trial_id:
            self.trial_id = trial.get("id")
            self.reset_trial()
            self.log.write({"ev": "trial_start", "trial": self.trial_id, "algo": self.algo})

        allies = field.active_allies(True)
        gk = next((r for r in allies if r.r_id == field.gk_id), None)
        if gk is not None:
            actions[gk.r_id] = self.goalkeeper(field, gk)
        players = [r for r in allies if r.r_id != field.gk_id]
        if len(players) == 0:
            return
        if len(players) == 1:
            p = players[0]
            aim, _ = self.goal_aim(field, field.ball.get_pos())
            actions[p.r_id] = KickTo(aim, self.cfg["shot_volt"])
            return

        passer, receiver = self.assign(field, players, trial)
        ball = field.ball.get_pos()
        ball_speed = field.ball.get_vel().mag()
        enemy_has = field.robot_with_ball is not None and field.robot_with_ball in field.enemies

        # ------------------------- переходы фаз
        if self.phase == "PREP":
            away = aux.dist(ball, passer.get_pos()) > 220
            if ball_speed > KICK_SPEED_DETECT and away and self.last_decision is not None:
                self.phase = "FLIGHT"
                self.flight_start = time()
                self.kick_decision = self.last_decision
                self.log.write({"ev": "kick_detected", "trial": self.trial_id, "algo": self.algo,
                                "passer": passer.r_id, "receiver": receiver.r_id,
                                "decision": self.kick_decision.to_log()})
        elif self.phase == "FLIGHT":
            if aux.dist(ball, receiver.get_pos()) < POSSESS_DIST or field.robot_with_ball == receiver:
                self.phase = "RECEIVED"
                self.selector.on_pass_result(True)
                self.log.write({"ev": "received", "trial": self.trial_id})
            elif enemy_has:
                self.phase = "LOST"
                self.selector.on_pass_result(False)
                self.log.write({"ev": "lost", "trial": self.trial_id})
            elif time() - self.flight_start > 4.0 or ball_speed < 50:
                self.phase = "LOOSE"
                self.log.write({"ev": "loose", "trial": self.trial_id})

        if match_mode and self.phase in ("RECEIVED", "LOST", "LOOSE"):
            # в матче розыгрыш непрерывен: новый владелец снова выбирает действие
            if field.robot_with_ball in players or ball_speed < 300:
                self.reset_trial()

        # ------------------------- поведение
        if self.phase == "PREP":
            self.prep_behavior(field, actions, passer, receiver, match_mode)
        elif self.phase == "FLIGHT":
            actions[passer.r_id] = Actions.GoToPoint(passer.get_pos(), aux.angle_to_point(passer.get_pos(), ball))
            dec = self.kick_decision
            if dec is not None and dec.one_touch:
                aim, _ = self.goal_aim(field, receiver.get_pos())
                actions[receiver.r_id] = OneTouch(aim, self.cfg["shot_volt"])
            else:
                actions[receiver.r_id] = StrategyActions.CatchBall()
        elif self.phase == "RECEIVED":
            aim, _ = self.goal_aim(field, ball)
            actions[receiver.r_id] = KickTo(aim, self.cfg["shot_volt"])
            actions[passer.r_id] = Actions.GoToPoint(passer.get_pos(), aux.angle_to_point(passer.get_pos(), ball))
        else:  # LOST / LOOSE: ближайший полевой идёт за мячом
            near = min(players, key=lambda r: aux.dist(r.get_pos(), ball))
            other = receiver if near == passer else passer
            aim, _ = self.goal_aim(field, ball)
            actions[near.r_id] = KickTo(aim, self.cfg["shot_volt"])
            actions[other.r_id] = Actions.GoToPoint(self.support_point(field, other), aux.angle_to_point(other.get_pos(), ball))

    def assign(self, field, players, trial) -> tuple[rbt.Robot, rbt.Robot]:
        if trial is not None:
            byid = {r.r_id: r for r in players}
            p, q = byid.get(trial.get("passer")), byid.get(trial.get("receiver"))
            if p is not None and q is not None:
                return p, q
        ball = field.ball.get_pos()
        ranked = sorted(players, key=lambda r: aux.dist(r.get_pos(), ball))
        cur = next((r for r in players if r.r_id == self.passer_id), None)
        if cur is None or aux.dist(cur.get_pos(), ball) > aux.dist(ranked[0].get_pos(), ball) + 300:
            cur = ranked[0]
        self.passer_id = cur.r_id
        other = next(r for r in ranked if r != cur)
        return cur, other

    def prep_behavior(self, field, actions, passer, receiver, match_mode) -> None:
        s = self.sign(field)
        ball = field.ball.get_pos()
        snap = self.snapshot(field, passer, receiver)
        dec = self.selector.select(snap)
        self.last_decision = dec
        near_ball = aux.dist(passer.get_pos(), ball) < 400
        self.log.write({"ev": "tick", "trial": self.trial_id, "passer": passer.r_id, "receiver": receiver.r_id,
                        "near_ball": near_ball, **dec.to_log()})

        # получатель: в точку приёма (или общая позиция поддержки)
        if dec.target is not None:
            tgt = pt_of(dec.target, s)
            actions[receiver.r_id] = Actions.GoToPoint(tgt, aux.angle_to_point(tgt, ball))
        else:
            sp = self.support_point(field, receiver)
            actions[receiver.r_id] = Actions.GoToPoint(sp, aux.angle_to_point(sp, ball))

        # передающий
        if match_mode:
            aim, chance = self.goal_aim(field, ball)
            if chance >= self.cfg["match_shot_threshold"]:
                actions[passer.r_id] = KickTo(aim, self.cfg["shot_volt"])
                return
        if dec.has_pass and dec.target is not None:
            self.hold_start = None
            actions[passer.r_id] = KickTo(pt_of(dec.target, s), dec.voltage)
            return
        # допустимой передачи нет — держим мяч, повернувшись к получателю
        if near_ball and self.hold_start is None:
            self.hold_start = time()
        if match_mode and self.hold_start is not None and time() - self.hold_start > self.cfg["hold_timeout"]:
            aim, _ = self.goal_aim(field, ball)
            actions[passer.r_id] = KickTo(aim, self.cfg["shot_volt"])
            return
        # держим позицию за мячом на линии к получателю, не нанося удар
        u = (receiver.get_pos() - ball).unity()
        hold = ball - u * KickTo.BEHIND
        actions[passer.r_id] = Actions.GoToPoint(hold, u.arg())
