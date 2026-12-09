#!/usr/bin/env python3
"""
Сборка папок strategies/* из свежего StrategyTemplate и синхронизация общего кода.

  python3 tools/build_strategies.py --template /path/to/StrategyTemplate   # пересоздать всё
  python3 tools/build_strategies.py --sync                                   # только обновить общий код
  python3 tools/build_strategies.py --check                                  # проверить идентичность

Каждая папка варианта = StrategyTemplate (upstream, коммит в UPSTREAM.txt) +
  bridge/strategy/strategy.py      (общий, common/strategy_shell)
  bridge/strategy/pass_tactics.py  (общий)
  bridge/strategy/variant.py       (ЕДИНСТВЕННОЕ отличие: PASS_ALGO)
  bridge/passlib/                  (общий, common/passlib)
  bridge/processors/referee_state_processor.py — + чтение MATCH_CONTROL_FILE (совместимо с match_runner.py)
"""

from __future__ import annotations

import argparse
import filecmp
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMMON = ROOT / "common"
STRAT = ROOT / "strategies"

VARIANTS = {
    "B0_baseline_fixed": "B0",
    "A1_ZJUNlict_grid_weighted_sum": "A1",
    "A2_TIGERs_sampling_phases": "A2",
    "A3_RoboCIn_grid_FTOPSIS": "A3",
}
OPPONENT = "Opponent_fixed"

REFEREE_MARK = "# [pass-experiments] MATCH_CONTROL_FILE"
REFEREE_PATCH = '''        # [pass-experiments] MATCH_CONTROL_FILE
        # Общий управляющий файл (experiments/runner.py или match_runner.py) важнее DEBUG_* из .env.
        # Если управляющий процесс пропал (файл не обновлялся > 2 с) — HALT.
        match_file = os.getenv("MATCH_CONTROL_FILE")
        if match_file:
            try:
                data = json.loads(Path(match_file).read_text())
                if time() - data["updated_at"] > 2 or data["updated_at"] > time() + 1:
                    raise ValueError("stale local referee")
                state = State[data["state"]]
                active = const.Color[data["active"]]
            except (OSError, ValueError, KeyError):
                state, active = State.HALT, const.Color.ALL
            self.state_machine.set_state(state)
            self.state_machine.active_team(active.value)
            if time() - getattr(self, "match_heartbeat", 0) > 0.25:
                self.match_heartbeat = time()
                target = Path(match_file).parent / f"ready-{const.COLOR.name}.json"
                tmp = target.with_suffix(".tmp" + const.COLOR.name)
                tmp.write_text(json.dumps({"updated_at": time(), "state": state.name,
                                           "vision_at": field.ball_real_update_time}))
                tmp.replace(target)
            return state, active

'''
REFEREE_ANCHOR = "        message = self.receiver.next_message()\n"


def patch_referee(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    if REFEREE_MARK in text:
        return
    if REFEREE_ANCHOR not in text:
        raise SystemExit(f"не найдено место для вставки в {path}")
    text = text.replace(REFEREE_ANCHOR, REFEREE_PATCH + REFEREE_ANCHOR, 1)
    head = "import json\n"
    text = text.replace(head, "import json\nimport os\nfrom pathlib import Path\n", 1)
    path.write_text(text, encoding="utf-8")


def copy_common(dst: Path, algo: str | None) -> None:
    strat = dst / "bridge" / "strategy"
    if algo is None:
        shutil.copy2(COMMON / "opponent_shell" / "strategy.py", strat / "strategy.py")
        return
    shutil.copy2(COMMON / "strategy_shell" / "strategy.py", strat / "strategy.py")
    shutil.copy2(COMMON / "strategy_shell" / "pass_tactics.py", strat / "pass_tactics.py")
    (strat / "variant.py").write_text(
        '"""Вариант алгоритма выбора передачи в этой папке (единственное отличие папок)."""\n\n'
        f'PASS_ALGO = "{algo}"\n',
        encoding="utf-8",
    )
    lib = dst / "bridge" / "passlib"
    if lib.exists():
        shutil.rmtree(lib)
    shutil.copytree(COMMON / "passlib", lib, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def build(template: Path) -> None:
    commit = "unknown"
    try:
        commit = subprocess.check_output(["git", "-C", str(template), "log", "-1", "--format=%H %ad %s", "--date=short"],
                                         text=True).strip()
    except Exception:  # noqa: BLE001
        pass
    STRAT.mkdir(exist_ok=True)
    for name, algo in list(VARIANTS.items()) + [(OPPONENT, None)]:
        dst = STRAT / name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(template, dst, ignore=shutil.ignore_patterns(".git", "__pycache__", "venv", ".env", "*.pyc"))
        patch_referee(dst / "bridge" / "processors" / "referee_state_processor.py")
        copy_common(dst, algo)
        (dst / "UPSTREAM.txt").write_text(
            f"Основа: https://github.com/SPBUnited-Junior/StrategyTemplate\nКоммит: {commit}\n"
            f"Изменённые/добавленные файлы: bridge/strategy/strategy.py"
            + (", bridge/strategy/pass_tactics.py, bridge/strategy/variant.py, bridge/passlib/" if algo else "")
            + ", bridge/processors/referee_state_processor.py (блок MATCH_CONTROL_FILE)\n",
            encoding="utf-8",
        )
        print(f"собрано: {dst.relative_to(ROOT)}  ({algo or 'соперник'})")


def sync() -> None:
    for name, algo in VARIANTS.items():
        copy_common(STRAT / name, algo)
    copy_common(STRAT / OPPONENT, None)
    print("общий код обновлён во всех папках")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(path.rglob("*.py")) if path.is_dir() else [path]:
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def check() -> bool:
    ok = True
    ref = {
        "bridge/strategy/strategy.py": digest(COMMON / "strategy_shell" / "strategy.py"),
        "bridge/strategy/pass_tactics.py": digest(COMMON / "strategy_shell" / "pass_tactics.py"),
        "bridge/passlib": digest(COMMON / "passlib"),
    }
    for name, algo in VARIANTS.items():
        d = STRAT / name
        for rel, h in ref.items():
            got = digest(d / rel)
            if got != h:
                ok = False
                print(f"РАСХОЖДЕНИЕ {name}/{rel}: {got} != {h}  (запустите --sync)")
        v = (d / "bridge/strategy/variant.py").read_text(encoding="utf-8")
        if f'PASS_ALGO = "{algo}"' not in v:
            ok = False
            print(f"РАСХОЖДЕНИЕ {name}: variant.py не {algo}")
    names = list(VARIANTS)
    base = STRAT / names[0]
    for other in names[1:]:
        cmp = filecmp.dircmp(base / "bridge", STRAT / other / "bridge", ignore=["__pycache__"])
        diffs = []

        def walk(c, prefix=""):
            diffs.extend(prefix + f for f in c.diff_files)
            for sub, cc in c.subdirs.items():
                walk(cc, prefix + sub + "/")

        walk(cmp)
        if set(diffs) - {"strategy/variant.py"}:
            ok = False
            print(f"{other}: отличается от {names[0]} не только variant.py: {diffs}")
    print("проверка: OK — папки различаются только variant.py" if ok else "проверка: ЕСТЬ РАСХОЖДЕНИЯ")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--template")
    ap.add_argument("--sync", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.template:
        build(Path(a.template).resolve())
    if a.sync:
        sync()
    if a.check or a.template or a.sync:
        sys.exit(0 if check() else 1)
    ap.print_help()
