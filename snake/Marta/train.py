"""Vienas Q tabulas treniņš, pārmaiņus spēlējot trīs kartēs."""

import json
import random

from agent import TABLE_PATH, best_action, state_key
from body_training import learn_body
from snake_env import ACTIONS, SEED, SnakeEnv, basic_features, next_cell

MAPS = ("karte_1", "karte_2", "karte_3")
GAMES = 100_000
ALPHA = 0.1     # Mācīšanās ātrums
GAMMA = 0.9     # Nākotnes atalgojuma svars
EPSILON = 0.1
FIRST_TRAIN_SEED = 62  # Vērtēšanai rezervētas vērtības 42–61.


def basic_key(view):
    return "".join(map(str, basic_features(view)))


def edge_distances(view):
    """Attālumi līdz ārējai rindai vai kolonnai. 3 nozīmē vismaz trīs."""
    r, c = view.snake[0]
    distances = (r, view.width - 1 - c, view.height - 1 - r, c)
    return tuple(min(3, distances[(view.direction + turn) % 4]) for turn in (0, 1, -1))


def perimeter(env, cell):
    r, c = cell
    return r <= 0 or r >= env.height-1 or c <= 0 or c >= env.width-1


def training_steps(table, maps=MAPS, games=GAMES, *, key=state_key,
                   decay=False, edges=False, on_end=None):
    """Pēc katra Q atjauninājuma atdod vidi arī animācijai."""
    rng = random.Random(SEED)
    # Jauna stāvokļa sākumvērtības mācāmies no iepriekš saņemtajām atlīdzībām.
    estimates = [0.0] * 4
    counts = [0] * 4

    def values_for(state, view):
        if state not in table:
            table[state] = ([estimates[d] for d in edge_distances(view)]
                            if edges else [0.0] * len(ACTIONS))
        return table[state]

    for game in range(games):
        map_name = maps[game % len(maps)]
        env = SnakeEnv(map_name, seed=FIRST_TRAIN_SEED + game)
        progress = game / max(1, games - 1)
        epsilon = (1 - progress) + progress * 0.01 if decay else EPSILON
        view = env.view()
        values = values_for(key(view), view)

        while not env.done:
            if rng.random() < epsilon:
                action = rng.choice(ACTIONS)
            else:
                action = best_action(values, rng)

            before = view
            view, reward, done = env.step(action)
            if edges:
                d = edge_distances(before)[action]
                counts[d] += 1
                sample = reward
                if edges == "border":
                    # Apkopojam tikai zaudējumus no reālām sadursmēm ar malu.
                    sample = reward if done and perimeter(env, next_cell(before, action)) else 0
                estimates[d] += (sample - estimates[d]) / counts[d]
            if done and on_end:
                on_end(env, next_cell(before, action))

            # Pēc spēles beigām nākotnes atalgojuma vairs nav.
            target = reward
            if not done:
                next_values = values_for(key(view), view)
                target += GAMMA * max(next_values)
            values[action] += ALPHA * (target - values[action])
            if not done:
                values = next_values
            yield env


def train():
    table = {}
    scores = []
    for env in training_steps(table, edges="border"):
        if env.done:
            scores.append(env.score)
            if len(scores) % 5000 == 0:
                average = sum(scores[-5000:]) / 5000
                print(f"Pēc {len(scores)} spēlēm vidēji pēdējās 5000 spēlēs: {average:.2f} āboli")

    table["body"], extra = learn_body(table, MAPS)
    return table, scores + extra


if __name__ == "__main__":
    table, scores = train()
    TABLE_PATH.write_text(json.dumps(table, indent=2), encoding="utf-8")
    print(f"Labākais rezultāts: {max(scores)}. Tabula saglabāta failā {TABLE_PATH.name}.")
