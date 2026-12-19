"""Q-learning vide Elizabetes treniņam un eksperimentiem."""

import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import snake_env
from snake_env import ACTIONS, REWARD_DEATH, SnakeEnv, is_deadly, next_cell, map_names
from agent import best_action, state_key

TRAIN_SEED_START = 1000
VALIDATION_SEEDS = range(3000, 3010)
TOURNAMENT_SEEDS = range(42, 62)
OWN_MAP = HERE / "karte.txt"
OWN_MAP_NAME = "karte (Elizabetes)"


def training_maps():
    return map_names()


def all_maps():
    return map_names() + [OWN_MAP_NAME]


def make_env(map_name, seed):
    if map_name != OWN_MAP_NAME:
        return SnakeEnv(map_name, seed)
    original_dir = snake_env.MAPS_DIR
    snake_env.MAPS_DIR = OWN_MAP.parent
    try:
        return SnakeEnv(OWN_MAP.stem, seed)
    finally:
        snake_env.MAPS_DIR = original_dir


def death_reason(view, action):
    cell = next_cell(view, action)
    if is_deadly(view, cell):
        if cell in view.snake[:-1] and 0 <= cell[0] < view.height and 0 <= cell[1] < view.width:
            return "ķermenis", cell
        return "siena", cell
    return "riņķošana", view.snake[0]


class QLearner:
    def __init__(
        self,
        mode="rays_length",
        alpha=0.1,
        gamma=0.95,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.9994,
        seed=42,
    ):
        self.mode = mode
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.epsilon = epsilon_start
        self.rng = random.Random(seed)
        self.q = {}
        self.games = 0

    def values(self, key):
        return self.q.setdefault(key, [0.0, 0.0, 0.0])

    def choose(self, key, explore=True):
        values = self.q.get(key, (0.0, 0.0, 0.0))
        if not explore:
            return best_action(values)
        if explore and self.rng.random() < self.epsilon:
            return self.rng.choice(ACTIONS)
        highest = max(values)
        choices = [action for action in ACTIONS if values[action] == highest]
        return self.rng.choice(choices)

    def update(self, key, action, reward, next_key, done):
        values = self.values(key)
        future = 0.0 if done else self.gamma * max(self.values(next_key))
        target = reward + future
        values[action] += self.alpha * (target - values[action])

    def end_game(self):
        self.games += 1
        self.epsilon = max(
            self.epsilon_end,
            self.epsilon_start * self.epsilon_decay ** self.games,
        )

    def snapshot(self):
        return {key: values[:] for key, values in self.q.items()}

    def table(self):
        return {key: [round(value, 5) for value in values] for key, values in self.q.items()}


def play_game(learner, map_name, seed, train=True, frames=None, max_steps=5000):
    env = make_env(map_name, seed)
    view = env.view()
    key = state_key(view, learner.mode)
    reason, death_cell = "uzvara", None

    for _ in range(max_steps):
        if frames is not None:
            frames.append((view.snake, view.food))
        action = learner.choose(key, explore=train)
        next_view, reward, done = env.step(action)
        next_key = None if done else state_key(next_view, learner.mode)
        if train:
            learner.update(key, action, reward, next_key, done)
        if done:
            if reward == REWARD_DEATH:
                reason, death_cell = death_reason(view, action)
            break
        view, key = next_view, next_key
    else:
        reason, death_cell = "soļu limits", view.snake[0]

    if frames is not None:
        final_view = env.view()
        frames.append((final_view.snake, final_view.food))
    if train:
        learner.end_game()
    return {"score": env.score, "reason": reason, "cell": death_cell}


def evaluate_table(table, mode, maps, seeds):
    learner = QLearner(mode=mode)
    learner.q = {key: list(values) for key, values in table.items()}
    results = {}
    for map_name in maps:
        games = [play_game(learner, map_name, seed, train=False) for seed in seeds]
        results[map_name] = {
            "mean": sum(game["score"] for game in games) / len(games),
            "scores": [game["score"] for game in games],
            "deaths": [game["reason"] for game in games],
            "cells": [game["cell"] for game in games if game["cell"] is not None],
        }
    return results


def greedy_action(table, mode, view):
    key = state_key(view, mode)
    return best_action(table.get(key, (0.0, 0.0, 0.0)))
