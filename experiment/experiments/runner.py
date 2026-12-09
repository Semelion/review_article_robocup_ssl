#!/usr/bin/env python3
"""
Сценарные опыты с передачей мяча в grSim (PAcmaCS должен быть уже запущен: ./Start.command --sim).

Для каждого варианта (папки strategies/*) запускает его стратегию и неизменяемого соперника
отдельными процессами, затем для каждого сценария и seed:
  HALT -> расстановка через grSim replacement -> проверка расстановки по зрению -> RUN ->
  запись кадров зрения -> завершение по исходу или таймауту -> HALT.
Кадры, журнал решений и метаданные сохраняются; показатели считает analyze.py
(определения можно менять после опытов без повторных прогонов).

Примеры:
  python3 experiments/runner.py --variants all --seeds 1-20
  python3 experiments/runner.py --variants A1,A3 --scenarios S2_lane_blocked,S7_central_screen --seeds 1-30
  python3 experiments/runner.py --variants A2 --opp-mode static --seeds 1-10
  python3 experiments/runner.py --selftest      # проверка цикла без grSim и стратегий

Реальные роботы: --manual (расстановку делаете руками по подсказке, запуск по Enter).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import events  # noqa: E402
import scenario_lib  # noqa: E402

VARIANT_DIRS = {
    "B0": "B0_baseline_fixed",
    "A1": "A1_ZJUNlict_grid_weighted_sum",
    "A2": "A2_TIGERs_sampling_phases",
    "A3": "A3_RoboCIn_grid_FTOPSIS",
}
OPP_DIR = "Opponent_fixed"
DEFAULT_RCSSL = Path.home() / "RoboCup-SSL"
FIELD = {"half_length": 2250.0, "half_width": 1500.0, "goal_half_width": 400.0}


def parse_seeds(s: str) -> list[int]:
    out: list[int] = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def atomic_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False))
    tmp.replace(path)


# ======================================================================================
# grSim и зрение
# ======================================================================================
class Sim:
    def __init__(self, pacmacs: Path, grsim_addr: tuple[str, int], vision_url: str):
        sys.path.insert(0, str(pacmacs / "transnet"))
        from protopy.grsim.grSim_Packet_pb2 import grSim_Packet  # type: ignore
        from protopy.vision.ssl_vision_wrapper_pb2 import SSL_WrapperPacket  # type: ignore
        import zmq  # type: ignore

        self.Packet = grSim_Packet
        self.Wrapper = SSL_WrapperPacket
        self.addr = grsim_addr
        self.ctx = zmq.Context()
        self.sub = self.ctx.socket(zmq.SUB)
        self.sub.setsockopt(zmq.SUBSCRIBE, b"")
        self.sub.connect(vision_url)
        self.zmq = zmq
        self.state = {"b": None, "B": {}, "Y": {}}
        self.ball_seen = 0.0

    def send(self, packet) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.sendto(packet.SerializeToString(), self.addr)

    def zero(self) -> None:
        for yellow in (False, True):
            p = self.Packet()
            p.commands.timestamp = time.time()
            p.commands.isteamyellow = yellow
            for i in range(16):
                r = p.commands.robot_commands.add()
                r.id = i
                r.kickspeedx = r.kickspeedz = r.veltangent = r.velnormal = r.velangular = 0
                r.spinner = r.wheelsspeed = False
            self.send(p)

    def place(self, world: dict) -> None:
        """world: {"ball": [x,y], "B": {id: [x,y,deg]}, "Y": {...}} в мм и градусах."""
        p = self.Packet()
        p.replacement.ball.x = world["ball"][0] / 1000
        p.replacement.ball.y = world["ball"][1] / 1000
        p.replacement.ball.vx = p.replacement.ball.vy = 0
        for team in ("B", "Y"):
            for rid, (x, y, d) in world[team].items():
                r = p.replacement.robots.add()
                r.id, r.yellowteam = int(rid), team == "Y"
                r.x, r.y, r.dir, r.turnon = x / 1000, y / 1000, d, True
        self.send(p)

    def place_ball(self, x: float, y: float, vx: float = 0.0, vy: float = 0.0) -> None:
        p = self.Packet()
        p.replacement.ball.x, p.replacement.ball.y = x / 1000, y / 1000
        p.replacement.ball.vx, p.replacement.ball.vy = vx / 1000, vy / 1000
        self.send(p)

    def poll(self) -> list[dict]:
        """Прочитать все пакеты; вернуть по кадру на пакет (объединённое состояние, мировые мм)."""
        frames = []
        while True:
            try:
                raw = self.sub.recv(self.zmq.NOBLOCK)
            except self.zmq.Again:
                break
            pk = self.Wrapper.FromString(raw)
            if not pk.HasField("detection"):
                continue
            det = pk.detection
            if det.balls:
                b = max(det.balls, key=lambda q: q.confidence)
                self.state["b"] = [round(b.x, 1), round(b.y, 1)]
                self.ball_seen = time.time()
            for team, lst in (("B", det.robots_blue), ("Y", det.robots_yellow)):
                for r in lst:
                    self.state[team][str(r.robot_id)] = [round(r.x, 1), round(r.y, 1), round(r.orientation, 3)]
            now = round(time.time(), 4)
            fr = {"t": now, "b": self.state["b"], "B": dict(self.state["B"]), "Y": dict(self.state["Y"])}
            # несколько камер grSim дают ~240 пакетов/с; храним не чаще 100 Гц (последнее состояние)
            if frames and now - frames[-1]["t"] < 0.01:
                frames[-1] = fr
            else:
                frames.append(fr)
        return frames


class MockSim:
    """Для --selftest: синтетическая передача без grSim (проверка цикла, записи, анализа)."""

    def __init__(self):
        sys.path.insert(0, str(ROOT / "tests"))
        import test_events  # type: ignore

        self.make = test_events.make_frames
        self.frames: list[dict] = []
        self.t0 = 0.0
        self.k = 0
        self.ball_seen = time.time()

    def zero(self):
        pass

    def place(self, world):
        self.world = world
        self.frames = []

    def start(self, inst, sign):
        p, r = inst["ally"][1], inst["ally"][2]
        o = inst["opp"][1]
        _, fr = self.make(p, r, o, sign=sign, duration=4.0)
        self.t0 = time.time()
        shift = self.t0 - fr[0]["t"]
        self.frames = [dict(f, t=f["t"] + shift) for f in fr]
        self.k = 0

    def poll(self):
        out = []
        now = time.time()
        while self.k < len(self.frames) and self.frames[self.k]["t"] <= now:
            out.append(self.frames[self.k])
            self.k += 1
        if not self.frames:
            w = getattr(self, "world", None)
            if w:
                out.append({"t": now, "b": w["ball"], "B": {k: v for k, v in w["B"].items()},
                            "Y": {k: v for k, v in w["Y"].items()}})
        self.ball_seen = now
        return out


# ======================================================================================
# Процессы стратегий
# ======================================================================================
def start_strategy(directory: Path, python: str, env_extra: dict, log_path: Path) -> subprocess.Popen:
    env = os.environ.copy()
    for k in ("CTRL", "STRAT"):
        env.pop(k, None)
    env.update({k: str(v) for k, v in env_extra.items()})
    log = log_path.open("w")
    # отдельная группа процессов: strategy_bridge порождает дочерние процессы, их надо гасить вместе
    return subprocess.Popen([python, "-u", "main.py"], cwd=directory, env=env, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)


def stop_strategy(p: subprocess.Popen) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(p.pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        try:
            p.wait(timeout=3)
            time.sleep(0.5)
        except subprocess.TimeoutExpired:
            pass


def wait_ready(ctrl_dir: Path, colors: list[str], timeout: float, writer) -> bool:
    t_end = time.time() + timeout
    while time.time() < t_end:
        writer()
        ok = True
        for c in colors:
            try:
                d = json.loads((ctrl_dir / f"ready-{c}.json").read_text())
                ok &= time.time() - d["updated_at"] < 2 and time.time() - d["vision_at"] < 2
            except (OSError, ValueError, KeyError):
                ok = False
        if ok:
            return True
        time.sleep(0.2)
    return False


# ======================================================================================
# Розыгрыш
# ======================================================================================
def world_layout(inst: dict, ally: str, sign: int) -> dict:
    opp = "Y" if ally == "B" else "B"
    w = {"ball": scenario_lib.to_world(inst["ball"], sign), ally: {}, opp: {}}
    for rid, p in inst["ally"].items():
        d = inst["passer_dir"] if rid == 1 else 0.0
        x, y = scenario_lib.to_world(p, sign)
        w[ally][str(rid)] = [x, y, scenario_lib.world_dir(d, sign)]
    for rid, p in inst["opp"].items():
        x, y = scenario_lib.to_world(p, sign)
        w[opp][str(rid)] = [x, y, scenario_lib.world_dir(180.0, sign)]
    return w


def layout_error(world: dict, frame: dict) -> float:
    err = 0.0
    if frame.get("b") is None:
        return 1e9
    err = max(err, math.dist(world["ball"], frame["b"]))
    for team in ("B", "Y"):
        for rid, p in world[team].items():
            q = frame.get(team, {}).get(rid)
            if q is None:
                return 1e9
            err = max(err, math.dist(p[:2], q[:2]))
    return err


def run_trial(sim, args, ctrl, inst, meta, trial_dir: Path) -> dict:
    sign, ally = meta["attack_sign"], meta["ally"]
    world = world_layout(inst, ally, sign)
    ctrl(state="HALT", trial=None)
    sim.zero()
    placed_err = None
    if args.manual:
        print(f"\n[{meta['trial_id']}] расставьте роботов и мяч (мировые мм):")
        print(json.dumps(world, ensure_ascii=False))
        input("Enter — начать розыгрыш...")
    else:
        for _ in range(4):
            sim.place(world)
            t_end = time.time() + args.settle
            last = None
            while time.time() < t_end:
                ctrl(state="HALT", trial=None)
                sim.zero()  # PAcmaCS повторяет последнюю команду: обнуляем каждый цикл, как match_runner.py
                fr = sim.poll()
                if fr:
                    last = fr[-1]
                time.sleep(0.02)
            if last is None and isinstance(sim, MockSim):
                break
            placed_err = layout_error(world, last) if last else 1e9
            if placed_err <= args.place_tol:
                break
    meta["placement_error_mm"] = None if placed_err is None else round(placed_err, 1)
    sim.poll()  # сбросить накопленное
    trial = {"id": meta["trial_id"], "passer": 1, "receiver": 2, "scenario": inst["name"], "seed": inst["seed"]}
    meta["t_start"] = time.time()
    ctrl(state="RUN", trial=trial)
    if isinstance(sim, MockSim):
        sim.start(inst, sign)
    frames: list[dict] = []
    resolved_at = None
    last_check = 0.0
    end_reason = "timeout"
    while True:
        now = time.time()
        ctrl(state="RUN", trial=trial)
        frames.extend(sim.poll())
        el = now - meta["t_start"]
        if now - sim.ball_seen > 1.0 and el > 1.0:
            end_reason = "no_vision"
            break
        if now - last_check > 0.3 and len(frames) > 10:
            last_check = now
            st = events.quick_status(meta, frames)
            oc = st["outcome"]
            if oc not in (None, "no_pass", "unresolved", "no_data") and resolved_at is None:
                resolved_at = now
            if resolved_at is not None:
                follow = args.followup if oc == "received" else 0.5
                if now - resolved_at > follow:
                    end_reason = "resolved"
                    break
            if oc == "no_pass" and el > args.hold_limit:
                end_reason = "no_pass_timeout"
                break
        if el > args.trial_time:
            break
        time.sleep(0.005)
    ctrl(state="HALT", trial=None)
    sim.zero()
    meta["t_end"] = time.time()
    meta["end_reason"] = end_reason
    path = trial_dir / f"{meta['trial_id']}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"meta": meta}, ensure_ascii=False) + "\n")
        for fr in frames:
            f.write(json.dumps(fr) + "\n")
    res = events.analyze_trial(meta, frames, None)
    return {"trial_id": meta["trial_id"], "file": path.name, "outcome": res.get("outcome"), "end_reason": end_reason,
            "placement_error_mm": meta["placement_error_mm"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", default="all", help="all или список B0,A1,A2,A3")
    ap.add_argument("--scenarios", default="all")
    ap.add_argument("--seeds", default="1-20")
    ap.add_argument("--opp-mode", default="active", choices=["active", "static", "press_only"])
    ap.add_argument("--color", default="BLUE", choices=["BLUE", "YELLOW"], help="цвет исследуемой команды")
    ap.add_argument("--polarity", type=int, default=1)
    ap.add_argument("--trial-time", type=float, default=10.0)
    ap.add_argument("--hold-limit", type=float, default=6.0, help="без передачи дольше — розыгрыш завершается")
    ap.add_argument("--followup", type=float, default=3.0, help="наблюдение после приёма (удар/гол)")
    ap.add_argument("--settle", type=float, default=0.6)
    ap.add_argument("--place-tol", type=float, default=80.0)
    ap.add_argument("--rcssl", default=str(DEFAULT_RCSSL), help="корень RoboCup-SSL (PAcmaCS, venv)")
    ap.add_argument("--python", default=None, help="интерпретатор стратегий (по умолчанию <rcssl>/StrategyTemplate/venv/bin/python)")
    ap.add_argument("--grsim", default="127.0.0.1:20011")
    ap.add_argument("--vision", default="tcp://127.0.0.1:4242")
    ap.add_argument("--pass-config", default=None, help="общий pass_config.json для всех вариантов")
    ap.add_argument("--out", default=None)
    ap.add_argument("--manual", action="store_true", help="реальные роботы: ручная расстановка")
    ap.add_argument("--selftest", action="store_true", help="без grSim и стратегий")
    args = ap.parse_args()

    spec = scenario_lib.load()
    variants = list(VARIANT_DIRS) if args.variants == "all" else args.variants.split(",")
    names = list(spec["scenarios"]) if args.scenarios == "all" else args.scenarios.split(",")
    seeds = parse_seeds(args.seeds)
    if args.selftest:
        variants, names, seeds = ["A1"], names[:2], [1]
        args.trial_time, args.settle, args.followup = 5.0, 0.05, 0.5
    rcssl = Path(args.rcssl).expanduser()
    python = args.python or str(rcssl / "StrategyTemplate" / "venv" / "bin" / "python")
    run_dir = Path(args.out).resolve() if args.out else ROOT / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    ctrl_path = run_dir / "control" / "control.json"
    ctrl_path.parent.mkdir(exist_ok=True)

    ally = "B" if args.color == "BLUE" else "Y"
    opp_color = "YELLOW" if args.color == "BLUE" else "BLUE"
    # ворота BLUE на -x при POLARITY=1 -> BLUE атакует +x
    sign = 1 if (args.color == "BLUE") == (args.polarity == 1) else -1

    if args.selftest:
        sim = MockSim()
    else:
        host, port = args.grsim.split(":")
        sim = Sim(rcssl / "PAcmaCS", (host, int(port)), args.vision)

    def ctrl(state: str, trial: dict | None) -> None:
        atomic_json(ctrl_path, {"state": state, "active": "ALL", "mode": "TRIAL", "trial": trial,
                                "updated_at": time.time()})

    run_info = {"started": datetime.now().isoformat(timespec="seconds"), "args": vars(args), "variants": variants,
                "scenarios": names, "seeds": seeds, "attack_sign": sign, "ally": ally, "field": FIELD}
    (run_dir / "run.json").write_text(json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8")
    index = (run_dir / "trials_index.jsonl").open("a", encoding="utf-8")
    stopping = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stopping.update(flag=True))

    total = len(variants) * len(names) * len(seeds)
    done = 0
    for var in variants:
        vdir = ROOT / "strategies" / VARIANT_DIRS[var]
        trial_dir = run_dir / "trials" / var
        trial_dir.mkdir(parents=True, exist_ok=True)
        dec_log = run_dir / f"decisions_{var}.jsonl"
        procs = []
        if not args.selftest:
            common_env = {"POLARITY": args.polarity, "GK": 0, "ENEMY_GK": 0, "IS_SIMULATOR_USED": "False" if args.manual else "True",
                          "DIVISION": "C", "DEBUG_MODE": "True", "DEBUG_GAME_STATE": "RUN", "TWO_TEAMS_PLAYING": "False",
                          "MATCH_CONTROL_FILE": ctrl_path, "PYTHONUNBUFFERED": "1"}
            env_a = dict(common_env, COLOR=args.color, PASS_LOG_FILE=dec_log)
            if args.pass_config:
                env_a["PASS_CONFIG"] = Path(args.pass_config).resolve()
            env_o = dict(common_env, COLOR=opp_color, OPP_MODE=args.opp_mode)
            procs.append(start_strategy(vdir, python, env_a, run_dir / f"strategy_{var}.log"))
            procs.append(start_strategy(ROOT / "strategies" / OPP_DIR, python, env_o, run_dir / f"opponent_{var}.log"))
            print(f"[{var}] запуск стратегий, ожидание зрения...")
            if not wait_ready(ctrl_path.parent, [args.color, opp_color], 120.0, lambda: (ctrl("HALT", None), sim.poll())):
                for p in procs:
                    stop_strategy(p)
                raise SystemExit("Стратегии не готовы за 120 с: запущены ли PAcmaCS и grSim? См. strategy_*.log")
        try:
            for name in names:
                for seed in seeds:
                    if stopping["flag"]:
                        raise KeyboardInterrupt
                    if any(p.poll() is not None for p in procs):
                        raise SystemExit(f"Процесс стратегии завершился, см. {run_dir}/strategy_{var}.log")
                    inst = scenario_lib.instance(spec, name, seed)
                    meta = {"trial_id": f"{var}_{name}_s{seed:03d}", "variant": VARIANT_DIRS[var], "algo": var,
                            "scenario": name, "seed": seed, "ally": ally, "attack_sign": sign, "field": FIELD,
                            "roles": {"gk": 0, "passer": 1, "receiver": 2}, "opp_mode": args.opp_mode,
                            "layout": inst}
                    res = run_trial(sim, args, ctrl, inst, meta, trial_dir)
                    index.write(json.dumps(dict(res, variant=var), ensure_ascii=False) + "\n")
                    index.flush()
                    done += 1
                    print(f"[{done}/{total}] {res['trial_id']}: {res['outcome']} ({res['end_reason']}, "
                          f"расстановка ±{res['placement_error_mm']} мм)")
        except KeyboardInterrupt:
            print("остановлено пользователем")
            break
        finally:
            ctrl("HALT", None)
            sim.zero()
            for p in procs:
                stop_strategy(p)
            time.sleep(0.5)
    index.close()
    print(f"\nГотово. Данные: {run_dir}\nАнализ: python3 experiments/analyze.py {run_dir}")


if __name__ == "__main__":
    main()
