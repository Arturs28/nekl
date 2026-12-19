"""Atkārto treniņus un saglabā skaitļus atskaitei."""
import json
import sys
from train import MAPS, TABLE_PATH, basic_key, training_steps, perimeter

ROOT = TABLE_PATH.parent
OUT = ROOT / "report"
RUNS = {
    "base": (11000, dict(key=basic_key, maps=MAPS[:1])),
    "three_maps": (30000, dict(key=basic_key)),
    "epsilon": (30000, dict(key=basic_key, decay=True)),
    "100000": (100000, {}),
    "edges": (100000, dict(edges=True)),
    "border": (100000, dict(edges="border")),
}


def run(name):
    games, options = RUNS[name]
    table, scores, deaths, pictures = {}, [], [], {}

    def record(env, cell):
        deaths.append(int(env.food is not None and env.hunger <= len(env.free)
                          and perimeter(env, cell)))

    for env in training_steps(table, games=games, on_end=record, **options):
        if not env.done:
            continue
        scores.append(env.score)
        n = len(scores)
        if n in (10, 100, 1000):
            pictures[n] = [env.snake, env.food]
        if n == 30000 and name == "100000":
            assert table == json.loads((ROOT / "q_table_30000.json").read_bytes())
        if n % 10000 == 0:
            print(name, n, sum(scores), flush=True)
    path = ROOT / f"q_table_{name}.json"
    if name in ("edges", "border"):
        path.write_text(json.dumps(table, indent=2, allow_nan=False), encoding="utf-8")
    else:
        assert table == json.loads(path.read_bytes()), name
    OUT.mkdir(exist_ok=True)
    data = dict(scores=scores, deaths=deaths, pictures=pictures)
    (OUT / f"{name}.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(name, len(table), [sum(deaths[:k]) for k in (100,1000,10000,games)], flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or RUNS:
        run(name)
