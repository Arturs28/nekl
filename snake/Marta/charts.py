"""SVG grafiki bez ārējām bibliotēkām."""
from collections import Counter
from html import escape
from experiments import OUT
from evaluate import MAPS
from snake_env import load_map

INK, TEAL, ORANGE, GRAY = "#18353b", "#007669", "#ba4925", "#60767c"
COLORS = ["#a84732", "#df9340", "#6a5694", "#29788f", TEAL, GRAY]
CAUSES = ["Mala", "Iekšsiena", "Ķermenis", "Riņķošana", "Uzvara", "Soļu limits"]
LABELS = ["Karte 1", "Karte 2", "Karte 3", "Karte 4", "Karte 5", "Martas karte"]


def fmt(x):
    return f"{x:.2f}".replace(".", ",")


class SVG:
    def __init__(self, h):
        self.items = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 {h}" '
                      'font-family="Segoe UI, sans-serif" font-size="16">']

    def text(self, x, y, value, color=INK, anchor="start", size=16):
        self.items.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" '
                          f'fill="{color}" font-size="{size}">{escape(str(value))}</text>')

    def rect(self, x, y, w, h, color, radius=0):
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
                          f'fill="{color}" rx="{radius}"/>')

    def save(self, file):
        (OUT / file).write_text("".join(self.items) + "</svg>", encoding="utf-8")


def curve(file, scores):
    svg = SVG(292)
    n = len(scores)
    svg.text(52, 23, "Āboli katrā spēlē", GRAY)
    svg.text(904, 23, "Slīdošais vidējais · 100 spēles", TEAL, "end")
    top = max(10, (max(scores)+9)//10*10)
    for k in range(6):
        svg.text(38, 244-40*k, k*top//5, GRAY, "end", 14)
        svg.rect(50, 239-40*k, 855, 1, "#dce6e6")
        svg.text(50+171*k, 264, max(1, k*n//5), GRAY, "middle", 14)
    svg.text(478, 288, "Spēle", GRAY, "middle", 14)
    # Katrs punkts tiek zīmēts, arī tad, ja ekrānā vairāki pārklājas.
    points, line, total = [], [], 0
    for i, score in enumerate(scores):
        total += score
        if i >= 100:
            total -= scores[i-100]
        x = 50+855*i/(n-1)
        points.append(f"M{x:.2f} {239-200*score/top:.1f}h.1")
        line.append(f"{x:.2f},{239-200*total/min(i+1,100)/top:.2f}")
    svg.items.append(f'<path d="{"".join(points)}" stroke="#adbfcc" stroke-width="2" stroke-linecap="round"/>')
    svg.items.append(f'<polyline points="{" ".join(line)}" stroke="{TEAL}" stroke-width="1.8" fill="none"/>')
    svg.save(file)


def board(svg, x, y, name, counts=None, picture=None):
    rows, cols, walls, _ = load_map(name)
    step = 264 / max(rows, cols)
    svg.rect(x-3, y-3, step*cols+6, step*rows+6, INK, 5)
    body, apple = picture or ([], None)
    for r in range(rows):
        for c in range(cols):
            a, b = x+c*step, y+r*step
            wall = (r,c) in walls
            color = "#52676f" if wall else "#eef4f3"
            if [r,c] in body:
                color = "#00564d" if [r,c] == body[0] else "#36bd91"
            if [r,c] == apple:
                color = "#ed5035"
            v = counts.get((r,c), 0) if counts else 0
            if v:
                color = ["#ffd883", "#f39648", "#dc5326", "#9d271c"][min(v,4)-1]
            svg.rect(a, b, step-.6, step-.6, color, 1.5 if wall else 3)
            if v:
                svg.text(a+step/2, b+step*.77, v, "white" if v>2 else INK, "middle", 12)


def pictures(data):
    svg = SVG(346)
    for i, n in enumerate((10,100,1000)):
        pic = data[str(n)]
        x = 28+320*i
        board(svg, x, 44, MAPS[0], picture=pic)
        svg.text(x+132, 25, f"Pēc {n} spēlēm", INK, "middle", 19)
        svg.text(x+132, 336, f"Āboli šajā spēlē · {len(pic[0])-3}", GRAY, "middle")
    svg.save("posmi.svg")


def heat(games):
    svg = SVG(682)
    for i, group in enumerate(games):
        x, y = 28+320*(i%3), 44+335*(i//3)
        counts = Counter(tuple(pos) for _, cause, pos in group if cause in CAUSES[:4])
        board(svg, x, y, MAPS[i], counts=counts)
        svg.text(x+132, y-18, LABELS[i], INK, "middle", 19)
    svg.text(480, 676, "Skaitlis šūnā rāda nāvju skaitu. Tumšāka oranžā krāsa nozīmē vairāk nāvju.", GRAY, "middle")
    svg.save("vietas.svg")


def comparison(rows):
    svg = SVG(540)
    scale = 745 / max(max(values) for _, values in rows)
    colors = ("#788a9c", "#ce7743", TEAL)
    for j, (name, values) in enumerate(rows):
        svg.rect(120+265*j, 8, 14, 14, colors[j], 3)
        svg.text(142+265*j, 21, name)
        for i, v in enumerate(values):
            y = 42+i*83+j*22
            if j == 1:
                svg.text(8, y+13, LABELS[i])
            svg.rect(130, y, scale*v, 15, colors[j], 3)
            svg.text(137+scale*v, y+13, fmt(v), INK, "start", 14)
    svg.save("salidzinajums.svg")


def causes(games):
    svg = SVG(340)
    for j, name in enumerate(CAUSES[:4]):
        svg.rect(138+j*188, 8, 14, 14, COLORS[j], 3)
        svg.text(162+j*188, 21, name)
    for i, group in enumerate(games):
        counts = Counter(c for _, c, _ in group)
        x, y = 138, 45+i*50
        svg.text(8, y+22, LABELS[i])
        for j, name in enumerate(CAUSES):
            count = counts[name]
            if count:
                svg.rect(x, y, count*40-2, 32, COLORS[j], 4)
                svg.text(x+count*20, y+22, count, INK if j==1 else "white", "middle")
                x += count*40
    svg.save("iemesli.svg")
