"""Animēts Q-learning treniņš. Palaiž ar python live.py."""
import time
import tkinter as tk
from tkinter import ttk

from train import EPSILON, MAPS, training_steps
from snake_env import DIRECTIONS, map_names

GAMES = 30_000
WINDOW = 100
BG, PANEL, TEXT, MUTED = "#0c1720", "#142633", "#f0f7fa", "#aac1ce"
MINT, GOLD, BLUE = "#65e4ae", "#ffcb68", "#5185af"


class Live:
    def __init__(self, root):
        self.root = root
        root.title("Marta · Čūska mācās")
        root.configure(bg=BG, padx=20, pady=16)
        root.minsize(820, 520)
        root.geometry("1000x620")
        self.label(root, "Čūska mācās", 21).pack(anchor="w")
        controls = tk.Frame(root, bg=BG)
        controls.pack(fill="x", pady=12)
        self.label(controls, "Karte", 10, MUTED).pack(side="left")
        self.choices = {"Pirmās trīs": MAPS, **{m: (m,) for m in map_names()}}
        self.choice = ttk.Combobox(controls, values=list(self.choices),
                                   state="readonly", width=16)
        self.choice.current(0)
        self.choice.pack(side="left", padx=10)
        self.choice.bind("<<ComboboxSelected>>", self.restart)
        self.fast = tk.BooleanVar(value=False)
        for label, value in [("Lēni", False), ("Ātri", True)]:
            tk.Radiobutton(controls, text=label, variable=self.fast, value=value,
                           bg=BG, fg=TEXT, selectcolor=PANEL, activebackground=BG,
                           activeforeground=MINT, font=("Segoe UI", 11)).pack(side="left")
        ttk.Button(controls, text="Sākt no jauna", command=self.restart).pack(side="right")
        self.pause = ttk.Button(controls, command=self.toggle)
        self.pause.pack(side="right", padx=8)
        self.stats = self.label(root, "", 12, MINT)
        self.stats.pack(anchor="w", pady=(0, 12))
        area = tk.Frame(root, bg=BG)
        area.pack(fill="both", expand=True)
        for i in range(2):
            area.columnconfigure(i, weight=1, uniform="half")
        area.rowconfigure(0, weight=1)
        self.board = tk.Canvas(area, width=1, height=1, bg=PANEL, highlightthickness=0)
        self.board.grid(row=0, column=0, sticky="nsew", padx=(0, 7))
        chart = tk.Frame(area, bg=PANEL, padx=14, pady=12)
        chart.grid(row=0, column=1, sticky="nsew", padx=(7, 0))
        self.label(chart, "Āboli spēlē", 15).pack(anchor="w")
        self.label(chart, "Zils — katra spēle", 10, "#91c5ee").pack(anchor="w")
        self.mean = self.label(chart, "", 10, GOLD)
        self.mean.pack(anchor="w")
        self.plot = tk.Canvas(chart, width=1, height=1, bg=PANEL, highlightthickness=0)
        self.plot.pack(fill="both", expand=True)
        self.status = self.label(root, "", 10, MUTED)
        self.status.pack(anchor="w", pady=(10, 0))
        self.restart()
        root.bind("<Configure>", self.resize)
        root.after(30, self.tick)

    @staticmethod
    def label(parent, text, size, color=TEXT):
        return tk.Label(parent, text=text, bg=parent["bg"], fg=color,
                        font=("Segoe UI", size, "bold" if size >= 12 else "normal"))

    def resize(self, event):
        if event.widget in (self.board, self.plot):
            self.draw()

    def restart(self, event=None):
        self.maps = self.choices[self.choice.get()]
        self.steps = training_steps({}, self.maps, GAMES, edges="border")
        self.scores, self.means = [], []
        self.best = 0
        self.paused = False
        self.pause.config(text="Pauze", state="normal")
        self.advance()
        self.draw()

    def toggle(self):
        self.paused = not self.paused
        self.pause.config(text="Turpināt" if self.paused else "Pauze")
        self.draw()

    def advance(self):
        self.env = next(self.steps)
        if self.env.done:
            self.scores.append(self.env.score)
            recent = self.scores[-WINDOW:]
            self.means.append(sum(recent) / len(recent))
            self.best = max(self.best, self.env.score)

    def tick(self):
        fast = self.fast.get()
        if not self.paused and len(self.scores) < GAMES:
            start = time.perf_counter()
            # Ātrajā režīmā ap 90 sekundēm, saglabājot loga atsaucību.
            target = min(GAMES, len(self.scores) + 15)
            while len(self.scores) < target:
                self.advance()
                if not fast or time.perf_counter() - start >= 0.035:
                    break
            self.draw()
            delay = max(1, 45 - int((time.perf_counter() - start) * 1000)) if fast else 115
        else:
            delay = 80
        self.root.after(delay, self.tick)

    def draw(self):
        n = len(self.scores)
        game = n if self.env.done else n + 1
        name = self.maps[(game - 1) % len(self.maps)]
        self.stats.config(text=f"{name}     Spēle {game} / {GAMES}     ε = {EPSILON:.2f}"
                          f"     Āboli {self.env.score}     Rekords {max(self.best, self.env.score)}")
        state = "Pauze" if self.paused else "Treniņš"
        if n == GAMES:
            state = "Treniņš pabeigts"
            self.pause.config(state="disabled")
        self.status.config(text=f"{state}   ·   Kartes maiņa sāk jaunu treniņu. "
                           "Turnīra tabula paliek nemainīta.")
        self.draw_board()
        self.draw_plot()

    def draw_board(self):
        c, env = self.board, self.env
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        size = min((w - 18) / env.width, (h - 18) / env.height)
        if size < 2:
            return
        left, top = (w - size * env.width) / 2, (h - size * env.height) / 2

        def box(cell, inset):
            r, col = cell
            x, y = left + col * size, top + r * size
            pad = inset * size
            return x + pad, y + pad, x + size - pad, y + size - pad

        c.create_rectangle(left, top, w-left, h-top, fill=BG, outline="")
        for wall in env.walls:
            c.create_rectangle(*box(wall, .035), fill="#39556a", outline="")
        for cell in env.snake[1:]:
            c.create_rectangle(*box(cell, .055), fill="#28b78b", outline="")
        head = env.snake[0]
        c.create_oval(*box(head, .01), fill=MINT, outline="")
        x, y, _, _ = box(head, .5)
        dr, dc = DIRECTIONS[env.direction]
        for side in (-1, 1):
            ex = x + size * (.19 * dc + side * .17 * dr)
            ey = y + size * (.19 * dr + side * .17 * dc)
            radius = size * .075
            c.create_oval(ex-radius, ey-radius, ex+radius, ey+radius, fill=BG, outline="")
        if env.food:
            c.create_oval(*box(env.food, .12), fill="#ff6866", outline="")
            x, y, _, _ = box(env.food, .5)
            c.create_line(x, y-.3*size, x+.17*size, y-.47*size, fill=MINT, width=3)

    def draw_plot(self):
        c = self.plot
        c.delete("all")
        w, h = c.winfo_width()-12, c.winfo_height()-30
        n = len(self.scores)
        avg = f"{self.means[-1]:.2f}" if n else "—"
        self.mean.config(text=f"Slīdošais vidējais (līdz {WINDOW} spēlēm)   {avg}")
        if w < 80 or h < 50:
            return
        ceiling = max(10, ((self.best + 9) // 10) * 10)

        def y(value):
            return h - (h-14) * value / ceiling

        for value in range(0, ceiling+1, ceiling//5):
            c.create_line(32, y(value), w, y(value), fill="#304758")
            c.create_text(24, y(value), text=value, anchor="e", fill=MUTED)
        # Parādām pēdējās 300 spēles, lai katrs rezultāts būtu salasāms.
        first = max(0, n-300)
        span = max(30, n-first)
        points = []
        for i in range(first, n):
            x = 33 + (i-first) * (w-35) / (span-1)
            c.create_line(x, h, x, y(self.scores[i]), fill=BLUE, width=2)
            points.extend((x, y(self.means[i])))
        if len(points) >= 4:
            c.create_line(*points, fill=GOLD, width=2)
        c.create_text(32, h+15, text=first+1, anchor="w", fill=MUTED)
        c.create_text((w+32)/2, h+15, text="Spēle", fill=MUTED)
        c.create_text(w, h+15, text=first+span, anchor="e", fill=MUTED)


if __name__ == "__main__":
    root = tk.Tk()
    Live(root)
    root.mainloop()
