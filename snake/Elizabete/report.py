"""Izveido report/report.html un relatīvos SVG grafikus no train.py rezultātiem."""

import html
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
OUT = HERE / "report"
sys.path.insert(0, str(HERE))
from qlearn import QLearner, make_env, play_game

INK = "#172524"
MUTED = "#657875"
GRID = "#d8e2df"
SURFACE = "#ffffff"
COLORS = {"random": "#d59b48", "artur": "#5673c5", "E0": "#77a68e", "E1": "#2d9a77", "E2": "#ed7c57"}
REASONS = {
    "siena": ("Siena", "#e17854"),
    "ķermenis": ("Ķermenis", "#5c72bd"),
    "riņķošana": ("Riņķošana", "#d5a548"),
    "uzvara": ("Uzvara", "#43a987"),
    "soļu limits": ("Soļu limits", "#919e9a"),
}


def esc(value):
    return html.escape(str(value), quote=True)


def svg(width, height, body, label):
    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' "
        f"viewBox='0 0 {width} {height}' role='img' aria-label='{esc(label)}' "
        "font-family='Segoe UI, Arial, sans-serif'>"
        f"<rect width='100%' height='100%' fill='{SURFACE}'/>{body}</svg>"
    )


def save_svg(name, content):
    (OUT / name).write_text(content, encoding="utf-8")
    return name


def rolling_mean(values, window=100):
    result = []
    total = 0.0
    for index, value in enumerate(values):
        total += value
        if index >= window:
            total -= values[index - window]
        result.append(total / min(index + 1, window))
    return result


def learning_chart(experiments):
    width, height, left, top, right, bottom = 920, 420, 58, 34, 20, 42
    plot_width, plot_height = width - left - right, height - top - bottom
    peak = max((max(e["scores"], default=0) for e in experiments), default=1)
    ymax = max(10, ((int(peak) + 9) // 10) * 10)
    body = []
    for value in range(0, ymax + 1, max(1, ymax // 5)):
        y = top + plot_height * (1 - value / ymax)
        body.append(f"<line x1='{left}' x2='{width-right}' y1='{y:.1f}' y2='{y:.1f}' stroke='{GRID}'/>")
        body.append(f"<text x='{left-10}' y='{y+4:.1f}' fill='{MUTED}' font-size='11' text-anchor='end'>{value}</text>")
    for experiment in experiments:
        values = rolling_mean(experiment["scores"])
        step = max(1, len(values) // 500)
        raw_points = []
        for index in range(0, len(experiment["scores"]), step):
            x = left + plot_width * index / max(1, len(values) - 1)
            y = top + plot_height * (1 - experiment["scores"][index] / ymax)
            raw_points.append(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='1' fill='#526964' opacity='0.25'/>")
        body.extend(raw_points)
        points = []
        for index in range(0, len(values), step):
            x = left + plot_width * index / max(1, len(values) - 1)
            y = top + plot_height * (1 - values[index] / ymax)
            points.append(f"{x:.1f},{y:.1f}")
        color = COLORS[experiment["id"]]
        body.append(f"<polyline points='{' '.join(points)}' fill='none' stroke='{color}' stroke-width='2'/>" )
    for index, experiment in enumerate(experiments):
        x = left + index * 205
        color = COLORS[experiment["id"]]
        body.append(f"<line x1='{x}' x2='{x+20}' y1='16' y2='16' stroke='{color}' stroke-width='3'/>")
        body.append(f"<text x='{x+27}' y='20' fill='{INK}' font-size='11'>{esc(experiment['id'] + ' ' + experiment['name'])}</text>")
    body.append(f"<text x='{width/2}' y='{height-8}' fill='{MUTED}' font-size='11' text-anchor='middle'>Treniņa spēle (slīdošais vidējais 100 spēlēm)</text>")
    return save_svg("fig1_learning.svg", svg(width, height, "".join(body), "Q-learning mācīšanās līknes"))


def board_snapshot(table, mode, label, seed):
    learner = QLearner(mode=mode)
    learner.q = {key: list(values) for key, values in table.items()}
    frames = []
    result = play_game(learner, "karte_1", seed, train=False, frames=frames)
    env = make_env("karte_1", seed)
    cell = 17
    width, height = env.width * cell, env.height * cell + 30
    snake, food = frames[-1]
    body = []
    for row, column in env.walls:
        body.append(f"<rect x='{column*cell}' y='{row*cell}' width='{cell}' height='{cell}' fill='#394a48'/>")
    if food is not None:
        row, column = food
        body.append(f"<circle cx='{column*cell+cell/2}' cy='{row*cell+cell/2}' r='5' fill='#e17854'/>")
    for index, (row, column) in enumerate(snake):
        inset = 2
        color = "#143f37" if index == 0 else "#60bd96"
        body.append(f"<rect x='{column*cell+inset}' y='{row*cell+inset}' width='{cell-2*inset}' height='{cell-2*inset}' rx='3' fill='{color}'/>")
    for row in range(env.height + 1):
        body.append(f"<line x1='0' x2='{width}' y1='{row*cell}' y2='{row*cell}' stroke='#e0e8e5' stroke-width='0.5'/>")
    for column in range(env.width + 1):
        body.append(f"<line x1='{column*cell}' x2='{column*cell}' y1='0' y2='{env.height*cell}' stroke='#e0e8e5' stroke-width='0.5'/>")
    body.append(f"<text x='2' y='{height-7}' fill='{INK}' font-size='12'>{esc(label)} · {result['score']} āboli · {esc(result['reason'])}</text>")
    return svg(width, height, "".join(body), f"Čūskas stāvoklis {label}")


def progress_charts(best):
    made = []
    for episode in ("10", "100", "1000"):
        table = best["snapshots"].get(episode, {})
        made.append(save_svg(
            f"fig2_{episode}.svg",
            board_snapshot(table, best["mode"], f"Pēc {episode} spēlēm", 7000),
        ))
    made.append(save_svg(
        "fig2_best.svg",
        board_snapshot(best["table"], best["mode"], f"Labākais checkpoint: {best['best_checkpoint']}", 7000),
    ))
    return made


def comparison_chart(agents, maps):
    width, height = 1000, 460
    left, top, bottom = 70, 50, 58
    plot_height = height - top - bottom
    peak = max(agent["eval"][map_name]["mean"] for agent in agents for map_name in maps)
    ymax = max(10, ((int(peak) + 9) // 10) * 10)
    body = []
    for value in range(0, ymax + 1, max(1, ymax // 5)):
        y = top + plot_height * (1 - value / ymax)
        body.append(f"<line x1='{left}' x2='{width-18}' y1='{y:.1f}' y2='{y:.1f}' stroke='{GRID}'/>")
        body.append(f"<text x='{left-9}' y='{y+4:.1f}' fill='{MUTED}' font-size='10' text-anchor='end'>{value}</text>")
    group_width = (width - left - 18) / len(maps)
    bar_width = min(27, group_width / (len(agents) + 1))
    for map_index, map_name in enumerate(maps):
        gx = left + map_index * group_width
        for agent_index, agent in enumerate(agents):
            value = agent["eval"][map_name]["mean"]
            x = gx + 8 + agent_index * (bar_width + 3)
            y = top + plot_height * (1 - value / ymax)
            bar_height = top + plot_height - y
            color = COLORS.get(agent["id"], "#888888")
            body.append(f"<rect x='{x:.1f}' y='{y:.1f}' width='{bar_width:.1f}' height='{bar_height:.1f}' rx='3' fill='{color}'><title>{esc(agent['name'])}: {value:.1f}</title></rect>")
        body.append(f"<text x='{gx+group_width/2:.1f}' y='{height-35}' fill='{INK}' font-size='10' text-anchor='middle'>{esc(map_name)}</text>")
    for index, agent in enumerate(agents):
        x = left + index * 180
        color = COLORS.get(agent["id"], "#888888")
        body.append(f"<rect x='{x}' y='15' width='12' height='12' rx='2' fill='{color}'/><text x='{x+18}' y='25' fill='{INK}' font-size='11'>{esc(agent['name'])}</text>")
    body.append(f"<text x='{width/2}' y='{height-8}' fill='{MUTED}' font-size='11' text-anchor='middle'>Vidējie āboli 20 spēlēs katrā kartē</text>")
    return save_svg("fig3_comparison.svg", svg(width, height, "".join(body), "Aģentu salīdzinājums kartēs"))


def death_chart(agents, maps):
    width, height = 920, 430
    left, top, row_height, label_width, bar_width = 170, 45, 28, 155, 650
    body = []
    legends = list(REASONS.items())
    for index, (reason, (label, color)) in enumerate(legends):
        x = left + index * 140
        body.append(f"<rect x='{x}' y='15' width='12' height='12' rx='2' fill='{color}'/><text x='{x+18}' y='25' fill='{INK}' font-size='10'>{esc(label)}</text>")
    y = top
    for map_name in maps:
        body.append(f"<text x='8' y='{y+13}' fill='{INK}' font-size='12' font-weight='bold'>{esc(map_name)}</text>")
        y += 8
        for agent in agents:
            body.append(f"<text x='{left-8}' y='{y+14}' fill='{MUTED}' font-size='10' text-anchor='end'>{esc(agent['name'][:20])}</text>")
            reasons = agent["eval"][map_name]["reasons"]
            total = max(1, sum(reasons.values()))
            x = left
            for reason, (_label, color) in legends:
                count = reasons.get(reason, 0)
                segment = bar_width * count / total
                if segment:
                    body.append(f"<rect x='{x:.1f}' y='{y}' width='{segment:.1f}' height='18' fill='{color}'><title>{esc(reason)}: {count}</title></rect>")
                    if segment > 34:
                        body.append(f"<text x='{x+segment/2:.1f}' y='{y+13}' fill='white' font-size='9' text-anchor='middle'>{count}</text>")
                x += segment
            y += row_height
        y += 14
    return save_svg("fig4_deaths.svg", svg(width, height, "".join(body), "Nāves iemesli katrā kartē"))


def heatmap_chart(agents, maps):
    cell = 11
    gap_x, gap_y = 18, 30
    envs = {name: make_env(name, 42) for name in maps}
    map_width = max(env.width for env in envs.values()) * cell
    map_height = max(env.height for env in envs.values()) * cell
    label_width, top = 120, 34
    width = label_width + len(maps) * (map_width + gap_x) + 10
    height = top + len(agents) * (map_height + gap_y) + 20
    peak = max((count for agent in agents for name in maps for count in agent["eval"][name]["cells"].values()), default=1)
    body = []
    for map_index, name in enumerate(maps):
        x = label_width + map_index * (map_width + gap_x)
        body.append(f"<text x='{x+map_width/2}' y='20' fill='{INK}' font-size='10' text-anchor='middle'>{esc(name)}</text>")
    for agent_index, agent in enumerate(agents):
        y = top + agent_index * (map_height + gap_y)
        body.append(f"<text x='{label_width-8}' y='{y+map_height/2}' fill='{INK}' font-size='10' text-anchor='end'>{esc(agent['name'][:18])}</text>")
        for map_index, name in enumerate(maps):
            env = envs[name]
            x = label_width + map_index * (map_width + gap_x)
            counts = agent["eval"][name]["cells"]
            for row in range(env.height):
                for column in range(env.width):
                    count = counts.get(f"{row},{column}", 0)
                    if (row, column) in env.walls:
                        color = "#465855"
                    elif count:
                        intensity = count / peak
                        color = f"rgb({int(238 - 108*intensity)}, {int(244 - 62*intensity)}, {int(239 - 102*intensity)})"
                    else:
                        color = "#edf1ee"
                    body.append(f"<rect x='{x+column*cell}' y='{y+row*cell}' width='{cell-1}' height='{cell-1}' fill='{color}'><title>{row},{column}: {count} nāves</title></rect>")
    return save_svg("fig5_heatmap.svg", svg(width, height, "".join(body), "Nāves vietu siltumkarte"))


def main():
    OUT.mkdir(exist_ok=True)
    result_path = OUT / "results.json"
    if not result_path.exists():
        raise SystemExit("Vispirms palaid train.py, lai izveidotu report/results.json")
    results = json.loads(result_path.read_text(encoding="utf-8"))
    experiments = results["experiments"]
    best = next(experiment for experiment in experiments if experiment["id"] == results["best"])
    agents = [agent for agent in results["agents"] if agent["id"] in {"random", "artur", "E0", best["id"]}]
    maps = results["maps"]

    names = [
        learning_chart(experiments),
        *progress_charts(best),
        comparison_chart(agents, maps),
        death_chart(agents, results["tournament_maps"]),
        heatmap_chart(agents, results["tournament_maps"]),
    ]
    averages = {
        agent["id"]: sum(agent["eval"][name]["mean"] for name in results["tournament_maps"]) / len(results["tournament_maps"])
        for agent in results["agents"]
    }
    image_sections = []
    captions = [
        ("1. attēls. Mācīšanās līknes", "Punkti rāda ābolus katrā spēlē, līnijas — 100 spēļu slīdošo vidējo. Checkpointu izvēlei izmantotas atsevišķas validācijas sēklas."),
        ("2. attēls. Pēc 10 spēlēm", "Agrīnā Q tabula vēl ir gandrīz neapmācīta; šī pati testa sēkla ļauj salīdzināt apmācības posmus."),
        ("2. attēls. Pēc 100 spēlēm", "Pirmie atkārtotie stāvokļi sāk uzlabot darbību izvēli."),
        ("2. attēls. Pēc 1000 spēlēm", "Aģents ir redzējis dažādas sienu un atvērtā lauka situācijas visās oficiālajās kartēs."),
        ("2. attēls. Labākais checkpoints", f"Tabula izvēlēta pēc validācijas, nevis turnīra rezultāta: spēle {best['best_checkpoint']}."),
        ("3. attēls. Aģentu salīdzinājums", "Salīdzināti nejaušais, bāzes Q, Artūra aģents un labākais Elizabetes variants; sēklas 42–61."),
        ("4. attēls. Nāves iemesli", "Stabiņi parāda, vai aģents mirst pie sienas, savā ķermenī vai riņķojot."),
        ("5. attēls. Nāves vietu siltumkarte", "Krāsainie punkti parāda galvas pēdējo pozīciju; tumšās šūnas ir sienas."),
    ]
    for name, (title, description) in zip(names, captions):
        image_sections.append(
            f"<section><h2>{esc(title)}</h2><img src='{esc(name)}' alt='{esc(title)}'>"
            f"<p>{esc(description)}</p></section>"
        )

    score_rows = []
    for agent in sorted(results["agents"], key=lambda item: averages[item["id"]], reverse=True):
        columns = "".join(f"<td>{agent['eval'][name]['mean']:.1f}</td>" for name in results["maps"])
        score_rows.append(f"<tr><th>{esc(agent['name'])}</th>{columns}<td><b>{averages[agent['id']]:.1f}</b></td></tr>")
    table = "".join(score_rows)
    page = f"""<!doctype html>
<html lang="lv"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Čūska, kas mācās — Elizabete</title><style>
:root{{color-scheme:light;--ink:#172524;--muted:#657875;--line:#d8e2df;--paper:#f2f6f3;--green:#2d9a77}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:15px/1.55 'Segoe UI',Arial,sans-serif}}
main{{max-width:1120px;margin:0 auto;padding:32px 22px 60px}}header{{border-bottom:1px solid var(--line);padding-bottom:20px}}
h1{{font-size:30px;margin:0 0 6px}}h2{{font-size:19px;margin:0 0 14px}}p{{color:var(--muted)}}section{{background:#fff;border:1px solid var(--line);border-radius:8px;padding:18px;margin:18px 0}}
img{{display:block;max-width:100%;height:auto;margin:8px auto}}table{{border-collapse:collapse;width:100%;font-size:13px;display:block;overflow-x:auto;white-space:nowrap}}
th,td{{border-bottom:1px solid var(--line);padding:8px 10px;text-align:right}}th:first-child,td:first-child{{text-align:left}}
th{{color:var(--muted)}}.note{{border-left:3px solid var(--green);padding:8px 14px;background:#e6f4ed}}
</style></head><body><main><header><h1>Čūska, kas mācās</h1>
<p>Elizabetes Q-learning aģents · {results['games']} treniņa spēles katram variantam · turnīra sēklas 42–61 netika izmantotas treniņā vai checkpointu izvēlē.</p>
</header><section><h2>Eksperimentu rezultāti</h2><p class="note">Labākais variants: {esc(best['id'])} ({esc(best['mode'])}), checkpoints {best['best_checkpoint']}, validācijas vidējais {best['best_validation']:.1f}. Oficiālo karšu vidējais ir norādīts pēdējā kolonnā.</p>
<p>Checkpointa validācijas mērķis: 20% oficiālo karšu vidējais + 80% kartes 4 vidējais; izmantotas sēklas 3000–3009, nevis turnīra sēklas.</p>
<table><thead><tr><th>Aģents</th>{''.join(f'<th>{esc(name)}</th>' for name in maps)}<th>Oficiālo karšu vid.</th></tr></thead><tbody>{table}</tbody></table></section>
{''.join(image_sections)}
<section><h2>Secinājumi</h2><p>Salīdzinot relatīvās pazīmes ar taisnvirziena brīvās telpas sensoriem, var redzēt, vai lokālā informācija palīdz izvairīties no šauriem koridoriem. Garuma joslas eksperiments pārbauda, vai Q tabula pielāgojas čūskas pieaugošajam izmēram. Aģents pats izvēlas darbību pēc iemācītajām Q vērtībām; kodā nav BFS, A* vai ar roku rakstītas ābola ķeršanas stratēģijas.</p>
<p>Artūra aģents ir salīdzinājuma etalons. Tā implementācija izmanto sasniedzamās telpas BFS pazīmi, kas noteikumos aģentam nav atļauta; Elizabetes versija izmanto tikai lokālus taisnvirziena sensorus un Q-learning.</p></section></main></body></html>"""
    (OUT / "report.html").write_text(page, encoding="utf-8")
    print(f"Izveidota {OUT / 'report.html'} ar {len(names)} relatīviem SVG attēliem.")


if __name__ == "__main__":
    main()
