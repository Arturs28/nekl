from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns
import argparse


SCRIPT_DIRECTORY = Path(__file__).resolve().parent
DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))
Position = tuple[int, int]


@dataclass(frozen=True)
class Maze:
    rows: tuple[str, ...]
    start: Position
    end: Position

    @property
    def height(self) -> int:
        return len(self.rows)

    @property
    def width(self) -> int:
        return len(self.rows[0])


def load_maze(path: Path) -> Maze:
    rows = tuple(path.read_text(encoding="utf-8").splitlines())
    if not rows:
        raise ValueError(f"{path.name}: labirinta fails ir tukšs.")

    width = len(rows[0])
    if width == 0 or any(len(row) != width for row in rows):
        raise ValueError(f"{path.name}: visām rindām jābūt vienāda garuma.")

    allowed_characters = {"#", " ", "A", "B"}
    invalid_characters = {
        character
        for row in rows
        for character in row
        if character not in allowed_characters
    }
    if invalid_characters:
        invalid = ", ".join(sorted(invalid_characters))
        raise ValueError(f"{path.name}: nederīgi simboli: {invalid}.")

    start: Position | None = None
    end: Position | None = None
    for row_index, row in enumerate(rows):
        for column_index, character in enumerate(row):
            position = (row_index, column_index)
            if character == "A":
                if start is not None:
                    raise ValueError(f"{path.name}: jābūt tieši vienam A simbolam.")
                start = position
            elif character == "B":
                if end is not None:
                    raise ValueError(f"{path.name}: jābūt tieši vienam B simbolam.")
                end = position

    if start is None or end is None:
        raise ValueError(f"{path.name}: jābūt vienam A un vienam B simbolam.")
    return Maze(rows, start, end)


def find_maze_files(directory: Path) -> list[Path]:
    return sorted(
        (path for path in directory.glob("*.txt") if path.is_file()),
        key=lambda path: path.name.casefold(),
    )


def solve_maze(maze: Maze, algorithm: str) -> list[Position] | None:
    if algorithm not in {"bfs", "dfs"}:
        raise ValueError(f"Nederīgs algoritms: {algorithm}.")

    pending: deque[Position] | list[Position]
    if algorithm == "bfs":
        pending = deque([maze.start])
    else:
        pending = [maze.start]

    previous: dict[Position, Position | None] = {maze.start: None}
    while pending:
        current = pending.popleft() if algorithm == "bfs" else pending.pop()
        if current == maze.end:
            break

        row, column = current
        for row_offset, column_offset in DIRECTIONS:
            neighbor = (row + row_offset, column + column_offset)
            neighbor_row, neighbor_column = neighbor
            if not (
                0 <= neighbor_row < maze.height
                and 0 <= neighbor_column < maze.width
            ):
                continue
            if maze.rows[neighbor_row][neighbor_column] == "#":
                continue
            if neighbor in previous:
                continue

            previous[neighbor] = current
            pending.append(neighbor)

    if maze.end not in previous:
        return None

    path: list[Position] = []
    current: Position | None = maze.end
    while current is not None:
        path.append(current)
        current = previous[current]
    path.reverse()
    return path


def solve_with_timing(
    maze: Maze, algorithm: str
) -> tuple[list[Position] | None, int]:
    started_at = perf_counter_ns()
    path = solve_maze(maze, algorithm)
    elapsed_ns = perf_counter_ns() - started_at
    return path, elapsed_ns


def print_maze(maze: Maze, path: list[Position]) -> None:
    path_cells = set(path)
    for row_index, row in enumerate(maze.rows):
        output: list[str] = []
        for column_index, character in enumerate(row):
            position = (row_index, column_index)
            if position in path_cells and character not in {"A", "B"}:
                output.append(".")
            else:
                output.append(character)
        print("".join(output))


def print_comparison(maze_path: Path, maze: Maze, algorithms: list[str]) -> None:
    print(f"\nKarte: {maze_path.name}")
    for algorithm in algorithms:
        path, elapsed_ns = solve_with_timing(maze, algorithm)
        if path is None:
            print(f"{algorithm.upper()}: ceļš nav atrodams; {elapsed_ns / 1000:.3f} µs")
            continue

        print(
            f"{algorithm.upper()}: {len(path) - 1} soļi; "
            f"{elapsed_ns / 1000:.3f} µs"
        )
        print_maze(maze, path)


def show_gui(maze: Maze, path: list[Position], algorithm: str) -> None:
    try:
        import tkinter as tk
    except ImportError as error:
        raise RuntimeError("Tkinter nav pieejams.") from error

    try:
        root = tk.Tk()
    except tk.TclError as error:
        raise RuntimeError(
            "Grafiskā vide nav pieejama; izmantojiet programmu bez --gui."
        ) from error

    cell_size = max(18, min(32, 800 // maze.width, 800 // maze.height))
    canvas_width = maze.width * cell_size
    canvas_height = maze.height * cell_size
    root.title(f"Labirints - {algorithm.upper()}")
    canvas = tk.Canvas(
        root,
        width=canvas_width,
        height=canvas_height,
        bg="#ffffff",
        highlightthickness=0,
    )
    canvas.pack(padx=10, pady=10)

    path_cells = set(path)
    for row_index, row in enumerate(maze.rows):
        for column_index, character in enumerate(row):
            x1 = column_index * cell_size
            y1 = row_index * cell_size
            x2 = x1 + cell_size
            y2 = y1 + cell_size
            position = (row_index, column_index)

            if character == "#":
                color = "#1f2937"
            elif position in path_cells:
                color = "#4ade80"
            else:
                color = "#ffffff"

            canvas.create_rectangle(
                x1, y1, x2, y2, fill=color, outline="#d1d5db"
            )
            if character in {"A", "B"}:
                canvas.create_text(
                    (x1 + x2) / 2,
                    (y1 + y2) / 2,
                    text=character,
                    fill="#111827",
                    font=("Arial", 12, "bold"),
                )

    status = tk.Label(
        root,
        text=f"{algorithm.upper()} - {len(path) - 1} soļi",
        font=("Arial", 11, "bold"),
    )
    status.pack(pady=(0, 10))
    root.mainloop()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Atrod ceļu labirintā ar BFS vai DFS."
    )
    parser.add_argument(
        "--map",
        type=Path,
        help="konkrēts .txt labirinta fails",
    )
    parser.add_argument(
        "--algorithm",
        choices=("bfs", "dfs", "both"),
        default="both",
        help="algoritms (noklusējums: both)",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="parāda pirmo karti grafiski",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    algorithms = (
        ["bfs", "dfs"] if args.algorithm == "both" else [args.algorithm]
    )

    try:
        if args.map is not None:
            maze_paths = [args.map]
        else:
            maze_paths = find_maze_files(SCRIPT_DIRECTORY)
        if not maze_paths:
            raise FileNotFoundError(
                f"Mapē {SCRIPT_DIRECTORY} nav atrasts neviens .txt fails."
            )

        selected_maze_path = maze_paths[0]
        for maze_path in maze_paths:
            maze = load_maze(maze_path)
            print_comparison(maze_path, maze, algorithms)

            if args.gui and maze_path == selected_maze_path:
                gui_algorithm = "bfs" if args.algorithm == "both" else args.algorithm
                path = solve_maze(maze, gui_algorithm)
                if path is None:
                    raise ValueError(
                        f"{maze_path.name}: no A līdz B nav iespējams nokļūt."
                    )
                show_gui(maze, path, gui_algorithm)
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Kļūda: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
