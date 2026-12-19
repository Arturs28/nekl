"""Salīdzina Q tabulas un reģistrē spēles beigu vietu."""
import json
import random
from collections import Counter
from agent import best_action, state_key, choose
from experiments import ROOT, OUT, basic_key, perimeter
from snake_env import SEED, SnakeEnv, next_cell, map_names
from tournament import MAX_STEPS, GAMES_PER_MAP, load_agent, play

MAPS = map_names() + [str(ROOT / "karte")]
NAMES = ["Nejaušais", "Bāzes aģents", "Trīs kartes", "Mainīgs ε",
         "14 pazīmes · 30 000", "14 pazīmes · 100 000", "Attālums un atlīdzība", "Malu sadursmes"]
IDS = ["random", "base", "three_maps", "epsilon", "30000", "100000", "edges", "border"]
IDS.append("body")
NAMES.append("Ķermeņa tuvums")


def policy(name):
    if name == "random":
        return load_agent(ROOT.parent / "test_random" / "agent.py")[1]
    table = json.loads((ROOT / f"q_table_{name}.json").read_bytes())
    key = basic_key if name in IDS[1:4] else state_key
    rng = random.Random(SEED)
    if name == "body":
        return lambda v: choose(v, table, rng)
    return lambda v: best_action(table.get(key(v), (0, 0, 0)), rng)


def evaluate(name):
    results = []
    for i, m in enumerate(MAPS):
        if i == 0 or i >= 3:
            act, check = policy(name), policy(name)
        games = []
        for seed in range(SEED, SEED + GAMES_PER_MAP):
            env = SnakeEnv(m, seed)
            for _ in range(MAX_STEPS):
                view = env.view()
                move = act(view)
                _, _, done = env.step(move)
                if done:
                    cell = next_cell(view, move)
                    if env.food is None:
                        cause = "Uzvara"
                    elif env.hunger > len(env.free):
                        cause = "Riņķošana"
                    elif perimeter(env, cell):
                        cause = "Mala"
                    elif cell in env.walls:
                        cause = "Iekšsiena"
                    else:
                        cause = "Ķermenis"
                    break
            else:
                cause, cell = "Soļu limits", env.snake[0]
            assert play(check, m, seed) == (env.score, None)
            games.append((env.score, cause, cell))
        results.append(games)
    return results


if __name__ == "__main__":
    data = {}
    for name in IDS:
        data[name] = evaluate(name)
        print(name, [sum(s for s, _, _ in games) for games in data[name]],
              Counter(c for games in data[name][:3] for _, c, _ in games))
    (OUT / "evaluation.json").write_text(json.dumps(data), encoding="utf-8")
