"""Konveja Dzīvības spēles grafiskā programma.

Programma parāda 30 × 50 šūnu laukumu. Zaļa šūna ir dzīva, bet tumša
šūna ir tukša. Katru paaudzi programma vienlaikus aprēķina visām šūnām
to astoņu kaimiņu skaitu. Dzīva šūna paliek dzīva ar 2 vai 3 kaimiņiem,
bet tukša šūna atdzimst ar tieši 3 kaimiņiem. Pārējās šūnas nomirst.

Kreisais peles klikšķis pievieno vai dzēš šūnas, bet labais klikšķis
dzēš šūnu. Poga "Sākt" sāk automātisku paaudžu maiņu, "Pauze" to
aptur, bet "Nākamais solis" aprēķina vienu paaudzi. "Izlases" aizpilda
laukumu nejauši, "Glišera pistole" ievieto kustīgu figūru, bet "Notīrīt"
dzēš visas šūnas.
"""

import random
import tkinter as tk


ROWS = 30
COLS = 50
CELL_SIZE = 16
STEP_DELAY_MS = 120


def next_generation(grid):
    """Aprēķina nākamo paaudzi pēc Konveja noteikumiem."""
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    next_grid = [[False for _ in range(cols)] for _ in range(rows)]

    for row in range(rows):
        for col in range(cols):
            neighbors = 0
            for row_offset in (-1, 0, 1):
                for col_offset in (-1, 0, 1):
                    if row_offset == 0 and col_offset == 0:
                        continue
                    neighbor_row = row + row_offset
                    neighbor_col = col + col_offset
                    if (
                        0 <= neighbor_row < rows
                        and 0 <= neighbor_col < cols
                        and grid[neighbor_row][neighbor_col]
                    ):
                        neighbors += 1

            alive = grid[row][col]
            next_grid[row][col] = neighbors == 3 or (
                alive and neighbors == 2
            )

    return next_grid


class GameOfLife:
    def __init__(self, root):
        self.root = root
        self.root.title("Game of Life - kb25207")
        self.root.resizable(False, False)

        self.grid = [[False for _ in range(COLS)] for _ in range(ROWS)]
        self.running = False
        self.after_id = None
        self.generation = 0
        self.paint_value = True

        self.canvas = tk.Canvas(
            root,
            width=COLS * CELL_SIZE,
            height=ROWS * CELL_SIZE,
            bg="#151922",
            highlightthickness=1,
            highlightbackground="#404858",
            cursor="crosshair",
        )
        self.canvas.pack(padx=12, pady=(12, 8))

        controls = tk.Frame(root)
        controls.pack(padx=12, pady=(0, 12), fill="x")

        self.run_button = tk.Button(
            controls, text="Sākt", width=10, command=self.toggle_running
        )
        self.run_button.pack(side="left", padx=(0, 6))
        tk.Button(controls, text="Nākamais solis", command=self.step).pack(
            side="left", padx=6
        )
        tk.Button(controls, text="Izlases", command=self.randomize).pack(
            side="left", padx=6
        )
        tk.Button(controls, text="Glišera pistole", command=self.add_glider).pack(
            side="left", padx=6
        )
        tk.Button(controls, text="Notīrīt", command=self.clear).pack(
            side="left", padx=6
        )

        self.status = tk.StringVar()
        tk.Label(controls, textvariable=self.status).pack(side="right")

        self.canvas.bind("<Button-1>", self.begin_paint)
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", self.end_paint)
        self.canvas.bind("<Button-3>", self.erase)

        self.draw()

    def cell_from_event(self, event):
        col = max(0, min(COLS - 1, event.x // CELL_SIZE))
        row = max(0, min(ROWS - 1, event.y // CELL_SIZE))
        return row, col

    def begin_paint(self, event):
        self.stop()
        row, col = self.cell_from_event(event)
        self.paint_value = not self.grid[row][col]
        self.grid[row][col] = self.paint_value
        self.draw()

    def paint(self, event):
        row, col = self.cell_from_event(event)
        self.grid[row][col] = self.paint_value
        self.draw()

    def end_paint(self, event):
        return

    def erase(self, event):
        self.stop()
        row, col = self.cell_from_event(event)
        self.grid[row][col] = False
        self.draw()

    def toggle_running(self):
        if self.running:
            self.stop()
        else:
            self.running = True
            self.run_button.config(text="Pauze")
            self.schedule_step()

    def schedule_step(self):
        self.after_id = self.root.after(STEP_DELAY_MS, self.run)

    def run(self):
        if not self.running:
            return
        self.advance()
        self.schedule_step()

    def step(self):
        self.stop()
        self.advance()

    def advance(self):
        self.grid = next_generation(self.grid)
        self.generation += 1
        self.draw()

    def stop(self):
        self.running = False
        self.run_button.config(text="Sākt")
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None

    def randomize(self):
        self.stop()
        self.generation = 0
        self.grid = [
            [random.random() < 0.28 for _ in range(COLS)] for _ in range(ROWS)
        ]
        self.draw()

    def clear(self):
        self.stop()
        self.generation = 0
        self.grid = [[False for _ in range(COLS)] for _ in range(ROWS)]
        self.draw()

    def add_glider(self):
        self.stop()
        self.generation = 0
        pattern = ((1, 0), (2, 1), (0, 2), (1, 2), (2, 2))
        self.grid = [[False for _ in range(COLS)] for _ in range(ROWS)]
        for row, col in pattern:
            self.grid[row + 2][col + 2] = True
        self.draw()

    def draw(self):
        self.canvas.delete("all")
        for row in range(ROWS):
            for col in range(COLS):
                left = col * CELL_SIZE
                top = row * CELL_SIZE
                right = left + CELL_SIZE
                bottom = top + CELL_SIZE
                fill = "#65d89b" if self.grid[row][col] else "#151922"
                self.canvas.create_rectangle(
                    left,
                    top,
                    right,
                    bottom,
                    fill=fill,
                    outline="#272d38",
                    width=1,
                )

        live_cells = sum(sum(row) for row in self.grid)
        state = "Darbojas" if self.running else "Apturēts"
        self.status.set(
            f"{state} | Paaudze: {self.generation} | Dzīvas šūnas: {live_cells}"
        )


if __name__ == "__main__":
    window = tk.Tk()
    app = GameOfLife(window)
    window.mainloop()
