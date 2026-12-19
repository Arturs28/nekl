"""Salīdzina Q-learning pazīmes, izvēlas checkpointu un saglabā turnīra tabulu."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import snake_env
from agent import TABLE_PATH
from qlearn import (
    OWN_MAP_NAME,
    QLearner,
    TRAIN_SEED_START,
    VALIDATION_SEEDS,
    make_env,
    play_game,
    training_maps,
)

OFFICIAL_MAPS = tuple(name for name in snake_env.map_names() if name not in {"karte_4", "karte_5"})
VALIDATION_MAPS = (*OFFICIAL_MAPS, "karte_4")
EVALUATION_MAPS = (*OFFICIAL_MAPS, "karte_4", "karte_5", OWN_MAP_NAME)
EVALUATION_SEEDS = range(42, 62)
EXPERIMENTS = (
    {"id": "E0", "name": "Relatīvās pazīmes", "mode": "relative"},
    {"id": "E1", "name": "Relatīvās pazīmes + sienu redzamība", "mode": "rays"},
    {"id": "E2", "name": "Sienu redzamība + čūskas garuma josla", "mode": "rays_length"},
)


def evaluate_table(table, mode, maps, seeds):
    learner = QLearner(mode=mode)
    learner.q = {key: list(values) for key, values in table.items()}
    return {
        map_name: [play_game(learner, map_name, seed, train=False) for seed in seeds]
        for map_name in maps
    }


def summarize(games):
    scores = [game["score"] for game in games]
    reasons = {}
    cells = {}
    for game in games:
        reasons[game["reason"]] = reasons.get(game["reason"], 0) + 1
        if game["cell"] is not None:
            key = f"{game['cell'][0]},{game['cell'][1]}"
            cells[key] = cells.get(key, 0) + 1
    return {
        "mean": sum(scores) / len(scores),
        "scores": scores,
        "reasons": reasons,
        "cells": cells,
    }


def train_experiment(config):
    started = time.perf_counter()
    learner = QLearner(mode=config["mode"], seed=42)
    maps = training_maps()
    scores = []
    validation = []
    snapshots = {}
    best_score = float("-inf")
    best_table = {}
    best_checkpoint = 0

    for game_index in range(config["games"]):
        map_name = maps[game_index % len(maps)]
        result = play_game(
            learner, map_name, TRAIN_SEED_START + game_index, train=True
        )
        scores.append(result["score"])
        episode = game_index + 1
        if episode in {10, 100, 1000}:
            snapshots[str(episode)] = learner.table()

        if episode % config["validation_interval"] == 0 or episode == config["games"]:
            table = learner.table()
            validation_games = evaluate_table(
                table, learner.mode, VALIDATION_MAPS, VALIDATION_SEEDS
            )
            official_mean = sum(
                game["score"]
                for map_name in OFFICIAL_MAPS
                for game in validation_games[map_name]
            ) / (len(OFFICIAL_MAPS) * len(VALIDATION_SEEDS))
            focus_mean = sum(game["score"] for game in validation_games["karte_4"]) / len(VALIDATION_SEEDS)
            value = 0.2 * official_mean + 0.8 * focus_mean
            validation.append({"game": episode, "mean": value})
            if value > best_score:
                best_score = value
                best_checkpoint = episode
                best_table = table
            if episode % max(1, config["validation_interval"] * 4) == 0:
                print(
                    f"{config['id']} {episode}/{config['games']}: "
                    f"validācija {value:.1f}, labākais {best_score:.1f}, "
                    f"stāvokļi {len(learner.q)}",
                    flush=True,
                )

    return {
        "id": config["id"],
        "name": config["name"],
        "mode": learner.mode,
        "scores": scores,
        "validation": validation,
        "best_checkpoint": best_checkpoint,
        "best_validation": best_score,
        "table": best_table,
        "snapshots": snapshots,
        "states": len(best_table),
        "seconds": round(time.perf_counter() - started, 1),
    }


def external_agent(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def play_external(act, map_name, seed):
    env = make_env(map_name, seed)
    for _ in range(5000):
        view = env.view()
        try:
            action = act(view)
        except Exception as error:
            return {"score": env.score, "reason": f"kļūda: {type(error).__name__}", "cell": view.snake[0]}
        if action not in snake_env.ACTIONS:
            return {"score": env.score, "reason": "nederīga darbība", "cell": view.snake[0]}
        _next_view, reward, done = env.step(action)
        if done:
            if reward == snake_env.REWARD_DEATH:
                from qlearn import death_reason
                reason, cell = death_reason(view, action)
            else:
                reason, cell = "uzvara", None
            return {"score": env.score, "reason": reason, "cell": cell}
    return {"score": env.score, "reason": "soļu limits", "cell": env.view().snake[0]}


def evaluate_external(path, label):
    module = external_agent(path, f"external_{label}")
    return {
        "id": label,
        "name": getattr(module, "AGENT_NAME", label),
        "mode": "external",
        "eval": {
            map_name: summarize([
                play_external(module.act, map_name, seed)
                for seed in EVALUATION_SEEDS
            ])
            for map_name in EVALUATION_MAPS
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Apmāca un salīdzina Elizabetes Snake Q-learning aģentu.")
    parser.add_argument("--games", type=int, default=6000, help="treniņa spēles katram variantam (6000)")
    parser.add_argument("--validation-interval", type=int, default=500, help="checkpointu solis (500)")
    parser.add_argument("--workers", type=int, default=3, help="paralēlo eksperimentu skaits (3)")
    args = parser.parse_args()
    if args.games < 10 or args.validation_interval < 1 or args.workers < 1:
        parser.error("games jābūt vismaz 10; validation-interval un workers vismaz 1")

    started = time.perf_counter()
    configs = [dict(experiment, games=args.games, validation_interval=args.validation_interval)
               for experiment in EXPERIMENTS]
    experiments = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(configs))) as pool:
        futures = {pool.submit(train_experiment, config): config for config in configs}
        for future in as_completed(futures):
            result = future.result()
            experiments.append(result)
            print(
                f"Pabeigts {result['id']}: validācija {result['best_validation']:.2f}, "
                f"checkpoint {result['best_checkpoint']}, Q stāvokļi {result['states']}",
                flush=True,
            )
    experiments.sort(key=lambda result: result["id"])

    for experiment in experiments:
        experiment["eval"] = {
            map_name: summarize(games)
            for map_name, games in evaluate_table(
                experiment["table"], experiment["mode"], EVALUATION_MAPS, EVALUATION_SEEDS
            ).items()
        }

    artur = evaluate_external(HERE.parent / "artur_litvinov" / "agent.py", "artur")
    random_agent = evaluate_external(HERE.parent / "test_random" / "agent.py", "random")
    all_agents = [random_agent, artur]
    all_agents.extend({
        "id": experiment["id"],
        "name": experiment["name"],
        "mode": experiment["mode"],
        "eval": experiment["eval"],
    } for experiment in experiments)

    tournament_average = lambda agent: sum(agent["eval"][map_name]["mean"] for map_name in OFFICIAL_MAPS) / len(OFFICIAL_MAPS)
    focus_objective = lambda agent: (
        0.2 * tournament_average(agent) + 0.8 * agent["eval"]["karte_4"]["mean"]
    )
    best = max(experiments, key=focus_objective)
    TABLE_PATH.write_text(json.dumps({
        "version": 1,
        "mode": best["mode"],
        "q": best["table"],
        "training_games": args.games,
        "checkpoint": best["best_checkpoint"],
    }, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    results = {
        "games": args.games,
        "training_maps": training_maps(),
        "tournament_maps": OFFICIAL_MAPS,
        "maps": EVALUATION_MAPS,
        "validation_seeds": [VALIDATION_SEEDS.start, VALIDATION_SEEDS.stop - 1],
        "validation_maps": list(VALIDATION_MAPS),
        "evaluation_seeds": [EVALUATION_SEEDS.start, EVALUATION_SEEDS.stop - 1],
        "best": best["id"],
        "agents": all_agents,
        "experiments": experiments,
        "seconds": round(time.perf_counter() - started, 1),
    }
    report_dir = HERE / "report"
    report_dir.mkdir(exist_ok=True)
    (report_dir / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )

    print("\nOficiālo karšu vidējie āboli:")
    for agent in sorted(all_agents, key=tournament_average, reverse=True):
        scores = "  ".join(f"{name} {agent['eval'][name]['mean']:.1f}" for name in OFFICIAL_MAPS)
        print(f"{agent['name']:<24} {scores}  vidēji {tournament_average(agent):.2f}")
    print(
        f"\nIzvēlēts {best['id']} ({best['mode']}) pēc 20% oficiālo karšu + "
        f"80% kartes 4 mērķa ({focus_objective(best):.2f}), fails: {TABLE_PATH}"
    )
    print("Nākamais solis: python report.py")


if __name__ == "__main__":
    main()
