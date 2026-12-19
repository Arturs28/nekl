"""Martas Q-learning aģents turnīram."""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snake_env import ACTIONS, SEED, basic_features, is_deadly, next_cell

AGENT_NAME: str = "Marta"
TABLE_PATH = Path(__file__).with_name("q_table.json")
_rng = random.Random(SEED)

# Pirms pirmā treniņa tabulas fails vēl neeksistē.
if TABLE_PATH.exists():
    Q_TABLE = json.loads(TABLE_PATH.read_text(encoding="utf-8"))
else:
    Q_TABLE = {}


def state_key(view) -> str:
    """11 pamata pazīmes un šķēršļi divu šūnu attālumā."""
    row, col = view.snake[0]
    features = list(basic_features(view))
    for action in ACTIONS:
        r, c = next_cell(view, action)
        # Turpinām vēl vienu šūnu tajā pašā virzienā.
        second_cell = (r + (r - row), c + (c - col))
        features.append(int(is_deadly(view, second_cell)))
    return "".join(map(str, features))


def best_action(values, rng) -> int:
    """Ja vairākām darbībām ir vienāda labākā vērtība, izlozē vienu."""
    best = max(values)
    return rng.choice([a for a in ACTIONS if values[a] == best])


def body_key(view, action):
    """Lokālās pazīmes izvēlētajā virzienā. Astes gals atbrīvojas."""
    row, col = view.snake[0]
    r, c = next_cell(view, action)
    dr, dc = r - row, c - col
    body = view.snake[1:-1]
    if is_deadly(view, (r, c)):
        return "collision"
    front = (r + dr, c + dc)
    sides = ((r - dc, c + dr), (r + dc, c - dr))
    nearby = sum(abs(y-r) + abs(x-c) <= 2 for y, x in body)
    return (f"{int(is_deadly(view, front))}"
            f"{sum(is_deadly(view, p) for p in sides)}"
            f"{sum(p in body for p in (front, *sides))}{min(nearby, 5)}")


def choose(view, table, rng):
    values = table.get(state_key(view), (0.0, 0.0, 0.0))
    if "body" in table:
        losses = table["body"]
        values = [values[a] + losses.get(body_key(view, a), 0.0) for a in ACTIONS]
    return best_action(values, rng)


def act(view) -> int:
    return choose(view, Q_TABLE, _rng)
