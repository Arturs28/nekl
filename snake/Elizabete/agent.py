"""Turnīra aģents: darbības izvēlas tikai apmācītā Q tabula."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snake_env import ACTIONS, DIRECTIONS, basic_features, is_deadly, next_cell

AGENT_NAME = "Elizabete Q Sensors"
TABLE_PATH = Path(__file__).resolve().parent / "q_table.json"
MODE = "rays_length"


def _sign(value):
    return (value > 0) - (value < 0)


def _safe_exits(view, action):
    target = next_cell(view, action)
    if is_deadly(view, target):
        return 0

    turn = (0, 1, -1)[action]
    direction = (view.direction + turn) % 4
    ate_food = target == view.food
    body = (target,) + (view.snake if ate_food else view.snake[:-1])
    blocked = set(view.walls)
    blocked.update(body[:-1])
    exits = 0
    for next_action in ACTIONS:
        next_turn = (0, 1, -1)[next_action]
        next_direction = DIRECTIONS[(direction + next_turn) % 4]
        cell = target[0] + next_direction[0], target[1] + next_direction[1]
        if (
            0 <= cell[0] < view.height
            and 0 <= cell[1] < view.width
            and cell not in blocked
        ):
            exits += 1
    return exits


def _ray_clearance(view, action):
    turn = (0, 1, -1)[action]
    direction = DIRECTIONS[(view.direction + turn) % 4]
    row, column = view.snake[0]
    blocked = set(view.walls)
    blocked.update(view.snake[:-1])
    distance = 0
    for _ in range(max(view.height, view.width)):
        row += direction[0]
        column += direction[1]
        cell = row, column
        if not (0 <= row < view.height and 0 <= column < view.width):
            break
        if cell in blocked:
            break
        distance += 1
    return 0 if distance == 0 else 1 if distance <= 2 else 2 if distance <= 4 else 3


def state_key(view, mode=MODE):
    """Kompakts lokāls stāvoklis; attāluma sensori neveic ceļa meklēšanu."""
    basic = basic_features(view)
    if mode == "basic":
        return "".join(map(str, basic))

    (head_row, head_column) = view.snake[0]
    food_row, food_column = view.food or view.snake[0]
    forward = DIRECTIONS[view.direction]
    right = DIRECTIONS[(view.direction + 1) % 4]
    ahead = _sign((food_row - head_row) * forward[0] + (food_column - head_column) * forward[1]) + 1
    side = _sign((food_row - head_row) * right[0] + (food_column - head_column) * right[1]) + 1
    key = "".join(map(str, basic[:3])) + str(ahead) + str(side)
    if mode == "relative":
        return key

    if mode in {"rays", "rays_length"}:
        key = str(ahead) + str(side)
        key += "".join(str(_ray_clearance(view, action)) for action in ACTIONS)
    elif mode in {"exits", "exits_length"}:
        key += "".join(str(_safe_exits(view, action)) for action in ACTIONS)
    elif mode in {"exit_risk", "exit_risk_length"}:
        key += "".join(str(int(_safe_exits(view, action) < 2)) for action in ACTIONS)
    else:
        blocked = set(view.walls)
        blocked.update(view.snake[:-1])
        ray_bins = []
        for action in ACTIONS:
            turn = (0, 1, -1)[action]
            direction = DIRECTIONS[(view.direction + turn) % 4]
            row, column = head_row, head_column
            distance = 0
            for _ in range(max(view.height, view.width)):
                row += direction[0]
                column += direction[1]
                if not (0 <= row < view.height and 0 <= column < view.width):
                    break
                if (row, column) in blocked:
                    break
                distance += 1
            ray_bins.append(min(3, distance // 2))
        key += "".join(map(str, ray_bins))
    if mode in {"sensors", "exits", "exit_risk", "rays"}:
        return key

    free_cells = view.height * view.width - len(view.walls)
    length_ratio = len(view.snake) / max(1, free_cells)
    length_bin = 0 if length_ratio < 0.15 else 1 if length_ratio < 0.35 else 2 if length_ratio < 0.65 else 3
    return key + str(length_bin)


def best_action(values):
    return max(ACTIONS, key=lambda action: values[action])


def load_table(path=TABLE_PATH):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("version") != 1 or data.get("mode") not in {
        "relative", "sensors", "sensors_length", "exits", "exits_length",
        "exit_risk", "exit_risk_length", "rays", "rays_length",
    }:
        raise ValueError("Neatbalstīta Q tabulas versija vai pazīmju kopa")
    q_table = data.get("q")
    if not isinstance(q_table, dict):
        raise ValueError("Q tabulā nav derīgas stāvokļu vārdnīcas")
    return data["mode"], q_table


try:
    MODE, Q = load_table()
except FileNotFoundError:
    Q = {}


def act(view):
    return best_action(Q.get(state_key(view, MODE), (0.0, 0.0, 0.0)))