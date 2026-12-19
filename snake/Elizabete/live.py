"""Animēts Q-learning treniņš: python live.py."""

import time
import tkinter as tk
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from qlearn import TRAIN_SEED_START, QLearner, all_maps, make_env
from agent import state_key

TOTAL_GAMES = 1500
MOVING_WINDOW = 50
CELL_SIZE = 24
SPEEDS = {
    "Lēni": (180, True),
    "Vidēji": (45, True),
    "Ātri": (8, True),
    "Turbo": (0, False),
}
COLORS = {
    "background": "#101b1c",
    "panel": "#192728",
    "board": "#122021",
    "grid": "#294041",
    "wall": "#395153",
    "body": "#48b985",
    "head": "#b0f2cd",
    "food": "#f2c66d",
    "text": "#e8f0e9",
    "muted": "#a4b7b2",
    "line": "#71e0b0",
}


class LiveApp:
    def __init__(self, root):
        self.root = root
        root.title("Čūska, kas mācās | Q-learning")
        root.configure(bg=COLORS["background"])
        root.minsize(940, 620)

        self.paused = False
        self.last_curve_draw = 0.0
        self._build_ui()
        self.restart()
        self.tick()

    def _build_ui(self):
        toolbar = tk.Frame(self.root, bg=COLORS["background"], padx=12, pady=10)
        toolbar.pack(fill="x")
        tk.Label(toolbar, text="KARTE", fg=COLORS["muted"], bg=COLORS["background"], font=("Segoe UI", 9, "bold")).pack(side="left")
        self.map_var = tk.StringVar(value=all_maps()[0])
        tk.OptionMenu(toolbar, self.map_var, *all_maps(), command=lambda _value: self.restart()).pack(side="left", padx=(6, 16))
        tk.Label(toolbar, text="ĀTRUMS", fg=COLORS["muted"], bg=COLORS["background"], font=("Segoe UI", 9, "bold")).pack(side="left")
        self.speed_var = tk.StringVar(value="Vidēji")
        for name in SPEEDS:
            tk.Radiobutton(
                toolbar, text=name, value=name, variable=self.speed_var,
                fg=COLORS["text"], bg=COLORS["background"], selectcolor=COLORS["panel"],
                activebackground=COLORS["background"],
            ).pack(side="left", padx=3)
        self.pause_button = tk.Button(toolbar, text="Pauze", command=self.toggle_pause, relief="flat", padx=12)
        self.pause_button.pack(side="right", padx=(6, 0))
        tk.Button(toolbar, text="No jauna", command=self.restart, relief="flat", padx=12).pack(side="right")

        content = tk.Frame(self.root, bg=COLORS["background"], padx=12, pady=4)
        content.pack(fill="both", expand=True)
        self.board = tk.Canvas(content, width=16 * CELL_SIZE, height=16 * CELL_SIZE, bg=COLORS["board"], highlightthickness=0)
        self.board.grid(row=0, column=0, rowspan=2, sticky="nw", padx=(0, 16))
        self.stats = tk.Label(
            content, justify="left", anchor="nw", bg=COLORS["background"],
            fg=COLORS["text"], font=("Consolas", 11), width=27,
        )
        self.stats.grid(row=0, column=1, sticky="nw")
        self.curve = tk.Canvas(content, width=540, height=330, bg=COLORS["panel"], highlightthickness=0)
        self.curve.grid(row=1, column=1, sticky="sw", pady=(18, 0))
        content.columnconfigure(1, weight=1)
        content.rowconfigure(1, weight=1)

    def restart(self):
        self.paused = False
        self.pause_button.configure(text="Pauze")
        self.learner = QLearner(mode="rays_length", seed=42)
        self.scores = []
        self.averages = []
        self.best_score = 0
        self._new_game()
        self._draw_board(force_walls=True)
        self._draw_curve()

    def _new_game(self):
        self.env = make_env(self.map_var.get(), TRAIN_SEED_START + self.learner.games)
        self.view = self.env.view()
        self.key = state_key(self.view, self.learner.mode)

    def _step(self):
        action = self.learner.choose(self.key, explore=True)
        new_view, reward, done = self.env.step(action)
        new_key = None if done else state_key(new_view, self.learner.mode)
        self.learner.update(self.key, action, reward, new_key, done)
        self.view, self.key = new_view, new_key
        if done:
            self.scores.append(self.env.score)
            self.averages.append(sum(self.scores[-MOVING_WINDOW:]) / min(len(self.scores), MOVING_WINDOW))
            self.best_score = max(self.best_score, self.env.score)
            self.learner.end_game()
            if self.learner.games < TOTAL_GAMES:
                self._new_game()
            return True
        return False

    def toggle_pause(self):
        self.paused = not self.paused
        self.pause_button.configure(text="Turpināt" if self.paused else "Pauze")

    def tick(self):
        delay, draw_each = SPEEDS[self.speed_var.get()]
        finished = self.learner.games >= TOTAL_GAMES
        if not self.paused and not finished:
            if draw_each:
                ended = self._step()
                if ended:
                    self._draw_curve()
                self._draw_board()
            else:
                deadline = time.perf_counter() + 0.035
                while time.perf_counter() < deadline and self.learner.games < TOTAL_GAMES:
                    self._step()
                self._draw_board()
                now = time.perf_counter()
                if now - self.last_curve_draw > 0.35 or self.learner.games >= TOTAL_GAMES:
                    self._draw_curve()
                    self.last_curve_draw = now
        self._draw_stats()
        self.root.after(max(1, delay), self.tick)

    def _draw_board(self, force_walls=False):
        view = self.view
        self.board.configure(width=view.width * CELL_SIZE, height=view.height * CELL_SIZE)
        if force_walls:
            self.board.delete("all")
            for row in range(view.height):
                for column in range(view.width):
                    fill = COLORS["wall"] if (row, column) in view.walls else COLORS["board"]
                    x, y = column * CELL_SIZE, row * CELL_SIZE
                    self.board.create_rectangle(x, y, x + CELL_SIZE, y + CELL_SIZE, fill=fill, outline=COLORS["grid"], tags="static")
        self.board.delete("dynamic")
        if view.food is not None:
            row, column = view.food
            inset = CELL_SIZE * 0.22
            self.board.create_oval(
                column * CELL_SIZE + inset, row * CELL_SIZE + inset,
                (column + 1) * CELL_SIZE - inset, (row + 1) * CELL_SIZE - inset,
                fill=COLORS["food"], outline="", tags="dynamic",
            )
        for index, (row, column) in enumerate(view.snake):
            inset = 2
            self.board.create_rectangle(
                column * CELL_SIZE + inset, row * CELL_SIZE + inset,
                (column + 1) * CELL_SIZE - inset, (row + 1) * CELL_SIZE - inset,
                fill=COLORS["head"] if index == 0 else COLORS["body"],
                outline="", tags="dynamic",
            )

    def _draw_curve(self):
        canvas = self.curve
        canvas.delete("all")
        width, height, left, bottom, top = 540, 330, 42, 30, 30
        canvas.create_text(left, 14, text="Āboli spēlē · slīdošais vidējais (50)", anchor="w", fill=COLORS["text"], font=("Segoe UI", 10))
        ymax = max(10, ((max(self.scores, default=0) + 9) // 10) * 10)
        scale_x = lambda index: left + (width - left - 12) * index / TOTAL_GAMES
        scale_y = lambda value: height - bottom - (height - bottom - top) * value / ymax
        for value in range(0, ymax + 1, max(1, ymax // 5)):
            y = scale_y(value)
            canvas.create_line(left, y, width - 12, y, fill=COLORS["grid"])
            canvas.create_text(left - 8, y, text=str(value), anchor="e", fill=COLORS["muted"], font=("Segoe UI", 8))
        for index in range(0, TOTAL_GAMES + 1, 250):
            canvas.create_text(scale_x(index), height - bottom + 12, text=str(index), fill=COLORS["muted"], font=("Segoe UI", 8))
        for index, score in enumerate(self.scores):
            x, y = scale_x(index), scale_y(score)
            canvas.create_rectangle(x, y - 1, x + 1, y + 1, fill="#72928a", outline="")
        if len(self.averages) > 1:
            points = [coordinate for index, average in enumerate(self.averages) for coordinate in (scale_x(index), scale_y(average))]
            canvas.create_line(*points, fill=COLORS["line"], width=2)

    def _draw_stats(self):
        last = self.scores[-1] if self.scores else 0
        average = self.averages[-1] if self.averages else 0
        finished = self.learner.games >= TOTAL_GAMES
        status = "pabeigts" if finished else "pauze" if self.paused else "mācās"
        self.stats.configure(text=(
            f"Spēle:       {min(TOTAL_GAMES, self.learner.games + 1):>5} / {TOTAL_GAMES}\n"
            f"ε:           {self.learner.epsilon:>8.3f}\n"
            f"Āboli tagad: {self.env.score:>5}\n"
            f"Iepriekšējā: {last:>5}\n"
            f"Labākais:    {self.best_score:>5}\n"
            f"Vidēji (50): {average:>8.1f}\n"
            f"Q stāvokļi:  {len(self.learner.q):>5}\n"
            f"Statuss:     {status}"
        ))


if __name__ == "__main__":
    root = tk.Tk()
    LiveApp(root)
    root.mainloop()
