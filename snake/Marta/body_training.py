"""Apgūst atsevišķu novērtējumu sadursmēm ar ķermeni."""
import json
import random
from collections import defaultdict, deque

from agent import body_key, best_action, state_key, TABLE_PATH
from snake_env import SEED, SnakeEnv, next_cell, ACTIONS, is_deadly

BODY_GAMES = 3000


def learn_body(table, maps, games=BODY_GAMES, proximity=1.5):
    rng = random.Random(SEED)
    visits, loss = defaultdict(int), defaultdict(float)
    scores = []
    for i in range(games):
        env = SnakeEnv(maps[i % len(maps)], 110000+i)
        history = deque(maxlen=6)
        while not env.done:
            v = env.view()
            values = table.get(state_key(v), (0, 0, 0))
            action = rng.choice(ACTIONS) if rng.random() < 0.02 else best_action(values, rng)
            key = body_key(v, action)
            visits[key] += 1
            history.append(key)
            _, reward, done = env.step(action)
            if not done and proximity:
                r, c = env.snake[0]
                if any(abs(y-r) + abs(x-c) == 1 for y, x in env.snake[2:-1]):
                    loss[key] -= proximity
            if done and is_deadly(v, next_cell(v, action)):
                # Arī iepriekšējo gājienu pazīmes saņem daļu no sadursmes soda.
                for age, past in enumerate(reversed(history)):
                    loss[past] += reward * 0.85 ** age
        scores.append(env.score)
    # Vidējais diskontētais zaudējums, ieskaitot soļus bez sadursmes.
    return {k: 6 * loss[k] / n for k, n in visits.items()}, scores


if __name__ == "__main__":
    from train import MAPS
    table = json.loads(TABLE_PATH.with_name("q_table_border.json").read_bytes())
    table["body"], scores = learn_body(table, MAPS)
    TABLE_PATH.with_name("q_table_body.json").write_text(json.dumps(table, indent=2), encoding="utf-8")
    (TABLE_PATH.parent / "report" / "body.json").write_text(json.dumps(dict(scores=scores)), encoding="utf-8")
    print(len(scores), sum(scores), len(table["body"]))
