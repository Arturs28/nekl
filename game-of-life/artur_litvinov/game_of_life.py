"""
Konveja "Game of Life" ar grafisko saskarni (tkinter).

Papildinājumi:
  * zīmēšana ar peli (kreisā poga – zīmē, labā – dzēš);
  * gatavas figūras (glider, LWSS, pulsar, Gosper gun, ...), novieto ar klikšķi,
    figūru var pagriezt ar taustiņu R;
  * citi dzimšanas/izdzīvošanas noteikumi (HighLife, Seeds, Day & Night, ...)
    vai paša ievadīts noteikums formā B3/S23;
  * krāsas pēc šūnas vecuma un krāsu tēmas;
  * toroidāls (aptinošs) laukums vai laukums ar malām;
  * saglabāšana / ielāde (JSON);
  * statistika: paaudze, populācija, populācijas grafiks, stabilizācijas noteikšana.

Palaišana:  python life-arturs.py
Papildu bibliotēkas nav vajadzīgas (tikai standarta tkinter).
"""

import json
import random
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

COLS, ROWS = 90, 60
CELL = 11

RULES = {
    "Conway (B3/S23)": "B3/S23",
    "HighLife (B36/S23)": "B36/S23",
    "Seeds (B2/S)": "B2/S",
    "Day & Night (B3678/S34678)": "B3678/S34678",
    "Maze (B3/S12345)": "B3/S12345",
    "Life without Death (B3/S012345678)": "B3/S012345678",
    "2x2 (B36/S125)": "B36/S125",
}

# Figūras: rindu saraksts, "O" = dzīva šūna
PATTERNS = {
    "Viena šūna": ["O"],
    "Glider": [".O.", "..O", "OOO"],
    "LWSS": [".O..O", "O....", "O...O", "OOOO."],
    "Blinker": ["OOO"],
    "Toad": [".OOO", "OOO."],
    "Beacon": ["OO..", "OO..", "..OO", "..OO"],
    "Pulsar": [
        "..OOO...OOO..",
        ".............",
        "O....O.O....O",
        "O....O.O....O",
        "O....O.O....O",
        "..OOO...OOO..",
        ".............",
        "..OOO...OOO..",
        "O....O.O....O",
        "O....O.O....O",
        "O....O.O....O",
        ".............",
        "..OOO...OOO..",
    ],
    "Pentadecathlon": ["..O....O..", "OO.OOOO.OO", "..O....O.."],
    "R-pentomino": [".OO", "OO.", ".O."],
    "Diehard": ["......O.", "OO......", ".O...OOO"],
    "Acorn": [".O.....", "...O...", "OO..OOO"],
    "Gosper glider gun": [
        "........................O...........",
        "......................O.O...........",
        "............OO......OO............OO",
        "...........O...O....OO............OO",
        "OO........O.....O...OO..............",
        "OO........O...O.OO....O.O...........",
        "..........O.....O.......O...........",
        "...........O...O....................",
        "............OO......................",
    ],
}

THEMES = {
    "Neons": {"bg": "#0d1117", "grid": "#161b22",
              "ages": ["#39ff14", "#2ee6a6", "#1fb6ff", "#7b61ff", "#ff4fd8"]},
    "Uguns": {"bg": "#120a06", "grid": "#1e120b",
              "ages": ["#fff3b0", "#ffd166", "#f8961e", "#f3722c", "#c1121f"]},
    "Klasisks": {"bg": "#ffffff", "grid": "#e6e6e6",
                 "ages": ["#000000", "#222222", "#444444", "#555555", "#666666"]},
}


def parse_rule(text):
    """'B36/S23' -> ({3, 6}, {2, 3}). Izmet ValueError, ja formāts nav pareizs."""
    text = text.upper().replace(" ", "")
    parts = text.split("/")
    if len(parts) != 2:
        raise ValueError
    born = survive = None
    for p in parts:
        if not p or not all(c.isdigit() for c in p[1:]) or "9" in p:
            raise ValueError
        digits = {int(c) for c in p[1:]}
        if p[0] == "B":
            born = digits
        elif p[0] == "S":
            survive = digits
        else:
            raise ValueError
    if born is None or survive is None:
        raise ValueError
    return born, survive


class Life:
    """Simulācijas loģika: dzīvās šūnas glabājas vārdnīcā {(x, y): vecums}."""

    def __init__(self, cols, rows):
        self.cols, self.rows = cols, rows
        self.cells = {}
        self.born, self.survive = {3}, {2, 3}
        self.wrap = True
        self.generation = 0

    def neighbours(self, x, y):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if self.wrap:
                    yield nx % self.cols, ny % self.rows
                elif 0 <= nx < self.cols and 0 <= ny < self.rows:
                    yield nx, ny

    def step(self):
        counts = {}
        for (x, y) in self.cells:
            for n in self.neighbours(x, y):
                counts[n] = counts.get(n, 0) + 1
        new = {}
        for pos, c in counts.items():
            if pos in self.cells:
                if c in self.survive:
                    new[pos] = self.cells[pos] + 1
            elif c in self.born:
                new[pos] = 0
        # B0 nav atbalstīts (citādi bezgalīgs laukums uzreiz piepildītos)
        if 0 in self.survive:
            for pos, age in self.cells.items():
                if pos not in counts:
                    new[pos] = age + 1
        self.cells = new
        self.generation += 1

    def randomize(self, density=0.25):
        self.cells = {(x, y): 0 for x in range(self.cols) for y in range(self.rows)
                      if random.random() < density}
        self.generation = 0


class App:
    def __init__(self, root):
        self.root = root
        root.title("Game of Life – Artūrs")
        self.life = Life(COLS, ROWS)
        self.running = False
        self.theme = "Neons"
        self.drawn = {}          # (x, y) -> krāsa, kas pašlaik uz ekrāna
        self.history = []        # populācijas vēsture grafikam
        self.seen_states = {}    # stāvokļa hash -> paaudze (cikla noteikšanai)
        self.pattern_rot = 0
        self.hover = None
        self._build_ui()
        self._bind_keys()
        self.load_pattern_centered("Gosper glider gun")
        self.redraw_all()

    # ---------- saskarne ----------
    def _build_ui(self):
        side = ttk.Frame(self.root, padding=8)
        side.pack(side=tk.RIGHT, fill=tk.Y)

        self.canvas = tk.Canvas(self.root, width=COLS * CELL, height=ROWS * CELL,
                                highlightthickness=0)
        self.canvas.pack(side=tk.LEFT, padx=8, pady=8)
        self.rects = {}
        for x in range(COLS):
            for y in range(ROWS):
                self.rects[(x, y)] = self.canvas.create_rectangle(
                    x * CELL, y * CELL, (x + 1) * CELL, (y + 1) * CELL, width=1)

        self.canvas.bind("<Button-1>", lambda e: self.on_mouse(e, True))
        self.canvas.bind("<B1-Motion>", lambda e: self.on_mouse(e, True, drag=True))
        self.canvas.bind("<Button-3>", lambda e: self.on_mouse(e, False))
        self.canvas.bind("<B3-Motion>", lambda e: self.on_mouse(e, False, drag=True))
        self.canvas.bind("<Motion>", self.on_hover)
        self.canvas.bind("<Leave>", lambda e: self.set_hover(None))

        row = ttk.Frame(side)
        row.pack(fill=tk.X)
        self.btn_run = ttk.Button(row, text="▶ Sākt", command=self.toggle_run, width=10)
        self.btn_run.pack(side=tk.LEFT)
        ttk.Button(row, text="Solis", command=self.single_step, width=8).pack(side=tk.LEFT, padx=4)

        row = ttk.Frame(side)
        row.pack(fill=tk.X, pady=4)
        ttk.Button(row, text="Nejauši", command=self.randomize, width=10).pack(side=tk.LEFT)
        ttk.Button(row, text="Notīrīt", command=self.clear, width=8).pack(side=tk.LEFT, padx=4)

        ttk.Label(side, text="Ātrums (paaudzes/s)").pack(anchor=tk.W, pady=(8, 0))
        self.speed = tk.IntVar(value=15)
        ttk.Scale(side, from_=1, to=60, variable=self.speed, orient=tk.HORIZONTAL).pack(fill=tk.X)

        ttk.Label(side, text="Figūra (klikšķis novieto, R pagriež)").pack(anchor=tk.W, pady=(10, 0))
        self.pattern = tk.StringVar(value="Viena šūna")
        cb = ttk.Combobox(side, textvariable=self.pattern, values=list(PATTERNS),
                          state="readonly")
        cb.pack(fill=tk.X)
        cb.bind("<<ComboboxSelected>>", lambda e: (self.root.focus_set(), self.draw_preview()))

        ttk.Label(side, text="Noteikumi").pack(anchor=tk.W, pady=(10, 0))
        self.rule_name = tk.StringVar(value="Conway (B3/S23)")
        cb = ttk.Combobox(side, textvariable=self.rule_name, values=list(RULES), state="readonly")
        cb.pack(fill=tk.X)
        cb.bind("<<ComboboxSelected>>", self.on_rule_preset)
        row = ttk.Frame(side)
        row.pack(fill=tk.X, pady=2)
        self.rule_text = tk.StringVar(value="B3/S23")
        ent = ttk.Entry(row, textvariable=self.rule_text, width=16)
        ent.pack(side=tk.LEFT)
        ent.bind("<Return>", lambda e: self.apply_rule())
        ttk.Button(row, text="Lietot", command=self.apply_rule).pack(side=tk.LEFT, padx=4)

        ttk.Label(side, text="Krāsu tēma").pack(anchor=tk.W, pady=(10, 0))
        self.theme_var = tk.StringVar(value=self.theme)
        cb = ttk.Combobox(side, textvariable=self.theme_var, values=list(THEMES), state="readonly")
        cb.pack(fill=tk.X)
        cb.bind("<<ComboboxSelected>>", self.on_theme)

        self.wrap_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(side, text="Aptinošas malas (torus)", variable=self.wrap_var,
                        command=lambda: setattr(self.life, "wrap", self.wrap_var.get())
                        ).pack(anchor=tk.W, pady=(10, 0))
        self.age_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(side, text="Krāsot pēc vecuma", variable=self.age_var,
                        command=self.redraw_all).pack(anchor=tk.W)

        row = ttk.Frame(side)
        row.pack(fill=tk.X, pady=(10, 0))
        ttk.Button(row, text="Saglabāt", command=self.save, width=10).pack(side=tk.LEFT)
        ttk.Button(row, text="Ielādēt", command=self.load, width=8).pack(side=tk.LEFT, padx=4)

        self.stats = tk.StringVar()
        ttk.Label(side, textvariable=self.stats, justify=tk.LEFT,
                  font=("Consolas", 10)).pack(anchor=tk.W, pady=(12, 4))
        self.graph = tk.Canvas(side, width=200, height=70, bg="#111", highlightthickness=0)
        self.graph.pack()

        ttk.Label(side, justify=tk.LEFT, foreground="#666", text=(
            "\nTaustiņi:\n"
            "  Space – sākt/apturēt\n"
            "  N – viens solis\n"
            "  C – notīrīt, X – nejauši\n"
            "  R – pagriezt figūru\n"
            "  Kreisā poga – zīmēt\n"
            "  Labā poga – dzēst")).pack(anchor=tk.W)

    def _bind_keys(self):
        self.root.bind("<space>", lambda e: self.toggle_run())
        for k, f in (("n", self.single_step), ("c", self.clear),
                     ("x", self.randomize), ("r", self.rotate_pattern)):
            self.root.bind(k, lambda e, f=f: f())
            self.root.bind(k.upper(), lambda e, f=f: f())

    # ---------- zīmēšana ----------
    def color_for(self, age):
        ages = THEMES[self.theme]["ages"]
        if not self.age_var.get():
            return ages[0]
        return ages[min(age // 3, len(ages) - 1)] if age < 15 else ages[-1]

    def redraw_all(self):
        t = THEMES[self.theme]
        self.canvas.configure(bg=t["bg"])
        self.drawn = {}
        for pos, r in self.rects.items():
            self.canvas.itemconfigure(r, fill=t["bg"], outline=t["grid"])
        self.update_cells()

    def update_cells(self):
        bg = THEMES[self.theme]["bg"]
        new = {pos: self.color_for(a) for pos, a in self.life.cells.items()}
        for pos in list(self.drawn):
            if pos not in new:
                self.canvas.itemconfigure(self.rects[pos], fill=bg)
                del self.drawn[pos]
        for pos, col in new.items():
            if self.drawn.get(pos) != col:
                self.canvas.itemconfigure(self.rects[pos], fill=col)
                self.drawn[pos] = col
        self.draw_preview()
        self.update_stats()

    def pattern_cells(self):
        rows = PATTERNS[self.pattern.get()]
        pts = [(x, y) for y, line in enumerate(rows) for x, ch in enumerate(line) if ch == "O"]
        for _ in range(self.pattern_rot % 4):
            pts = [(-y, x) for x, y in pts]
        minx = min(p[0] for p in pts)
        miny = min(p[1] for p in pts)
        return [(x - minx, y - miny) for x, y in pts]

    def draw_preview(self):
        self.canvas.delete("preview")
        if self.hover is None or self.pattern.get() == "Viena šūna":
            return
        hx, hy = self.hover
        for dx, dy in self.pattern_cells():
            x, y = (hx + dx) % COLS, (hy + dy) % ROWS
            self.canvas.create_rectangle(x * CELL + 2, y * CELL + 2, (x + 1) * CELL - 2,
                                         (y + 1) * CELL - 2, outline="#ffcc00", tags="preview")

    # ---------- notikumi ----------
    def cell_at(self, e):
        x, y = e.x // CELL, e.y // CELL
        return (x, y) if 0 <= x < COLS and 0 <= y < ROWS else None

    def set_hover(self, pos):
        if pos != self.hover:
            self.hover = pos
            self.draw_preview()

    def on_hover(self, e):
        self.set_hover(self.cell_at(e))

    def on_mouse(self, e, alive, drag=False):
        pos = self.cell_at(e)
        if pos is None:
            return
        self.hover = pos
        if alive and not drag and self.pattern.get() != "Viena šūna":
            for dx, dy in self.pattern_cells():
                self.life.cells[((pos[0] + dx) % COLS, (pos[1] + dy) % ROWS)] = 0
        elif alive:
            self.life.cells.setdefault(pos, 0)
        else:
            self.life.cells.pop(pos, None)
        self.reset_tracking()
        self.update_cells()

    def rotate_pattern(self):
        self.pattern_rot += 1
        self.draw_preview()

    def on_rule_preset(self, _e=None):
        self.rule_text.set(RULES[self.rule_name.get()])
        self.apply_rule()
        self.root.focus_set()

    def apply_rule(self):
        try:
            born, survive = parse_rule(self.rule_text.get())
        except ValueError:
            messagebox.showerror("Kļūda", "Noteikumam jābūt formā B<cipari>/S<cipari>, piem. B36/S23")
            return
        if 0 in born:
            messagebox.showerror("Kļūda", "B0 noteikumi netiek atbalstīti.")
            return
        self.life.born, self.life.survive = born, survive
        self.reset_tracking()
        self.update_stats()
        self.root.focus_set()

    def on_theme(self, _e=None):
        self.theme = self.theme_var.get()
        self.redraw_all()
        self.root.focus_set()

    # ---------- vadība ----------
    def toggle_run(self):
        self.running = not self.running
        self.btn_run.configure(text="⏸ Pauze" if self.running else "▶ Sākt")
        if self.running:
            self.tick()

    def tick(self):
        if not self.running:
            return
        self.single_step()
        self.root.after(max(1, int(1000 / self.speed.get())), self.tick)

    def single_step(self):
        self.life.step()
        self.history.append(len(self.life.cells))
        self.history = self.history[-200:]
        key = hash(frozenset(self.life.cells))
        self.cycle = None
        if key in self.seen_states:
            self.cycle = self.life.generation - self.seen_states[key]
        self.seen_states[key] = self.life.generation
        if len(self.seen_states) > 500:
            self.seen_states.clear()
        self.update_cells()
        self.draw_graph()

    def reset_tracking(self):
        self.seen_states.clear()
        self.cycle = None

    def clear(self):
        self.life.cells = {}
        self.life.generation = 0
        self.history = []
        self.reset_tracking()
        self.update_cells()
        self.draw_graph()

    def randomize(self):
        self.life.randomize()
        self.history = []
        self.reset_tracking()
        self.update_cells()
        self.draw_graph()

    def load_pattern_centered(self, name):
        self.pattern.set(name)
        pts = self.pattern_cells()
        w = max(p[0] for p in pts) + 1
        h = max(p[1] for p in pts) + 1
        ox, oy = (COLS - w) // 2, (ROWS - h) // 3
        self.life.cells = {(ox + x, oy + y): 0 for x, y in pts}
        self.pattern.set("Viena šūna")

    # ---------- statistika ----------
    def update_stats(self):
        b = "".join(map(str, sorted(self.life.born)))
        s = "".join(map(str, sorted(self.life.survive)))
        status = ""
        cyc = getattr(self, "cycle", None)
        if not self.life.cells:
            status = "Visas šūnas mirušas"
        elif cyc == 1:
            status = "Stabils stāvoklis"
        elif cyc:
            status = f"Cikls, periods {cyc}"
        self.stats.set(f"Paaudze:    {self.life.generation}\n"
                       f"Populācija: {len(self.life.cells)}\n"
                       f"Noteikums:  B{b}/S{s}\n"
                       f"{status}")

    def draw_graph(self):
        g = self.graph
        g.delete("all")
        if len(self.history) < 2:
            return
        w, h = int(g["width"]), int(g["height"])
        top = max(self.history) or 1
        n = len(self.history)
        pts = []
        for i, v in enumerate(self.history):
            pts += [i * (w - 1) / (n - 1), h - 3 - v / top * (h - 6)]
        g.create_line(*pts, fill=THEMES[self.theme]["ages"][0])
        g.create_text(4, 4, text=str(top), anchor=tk.NW, fill="#888", font=("Consolas", 8))

    # ---------- saglabāšana ----------
    def save(self):
        path = filedialog.asksaveasfilename(defaultextension=".json",
                                            filetypes=[("JSON", "*.json")])
        if not path:
            return
        data = {"cols": COLS, "rows": ROWS, "rule": self.rule_text.get(),
                "wrap": self.life.wrap, "generation": self.life.generation,
                "cells": sorted(self.life.cells)}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    def load(self):
        path = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            cells = {(int(x) % COLS, int(y) % ROWS): 0 for x, y in data["cells"]}
        except (OSError, ValueError, KeyError, TypeError) as err:
            messagebox.showerror("Kļūda", f"Neizdevās ielādēt failu:\n{err}")
            return
        self.life.cells = cells
        self.life.generation = int(data.get("generation", 0))
        self.wrap_var.set(bool(data.get("wrap", True)))
        self.life.wrap = self.wrap_var.get()
        if "rule" in data:
            self.rule_text.set(data["rule"])
            self.apply_rule()
        self.history = []
        self.reset_tracking()
        self.update_cells()
        self.draw_graph()


if __name__ == "__main__":
    root = tk.Tk()
    root.resizable(False, False)
    App(root)
    root.mainloop()
