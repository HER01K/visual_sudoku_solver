"""
main.py - Visual Sudoku Solver, start to finish.

    photo -> preprocessing (find grid, cut 81 cells) -> CNN (digit probabilities) -> CSP solver -> printed solution

Usage:
    python main.py photo.jpg

Assumes dark digits on light paper and a roughly upright photo.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "preprocessing"))
sys.path.insert(0, str(ROOT / "csp"))
sys.path.insert(0, str(ROOT / "cnn"))

import cnn
from sudoku_cells import extract_cells
from csp_solver import solve_sudoku
from cnn_input import cell_to_cnn_input

MODEL_PATH = ROOT / "cnn" / "model.bin"


def print_solution(result):
    sep = "+-------+-------+-------+"
    for r in range(9):
        if r % 3 == 0:
            print(sep)
        row = [str(result[9 * r + c][0]) for c in range(9)]
        print("| " + " | ".join(" ".join(row[i:i + 3]) for i in (0, 3, 6)) + " |")
    print(sep)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python main.py photo.jpg")

    try:
        cells = extract_cells(sys.argv[1])
    except FileNotFoundError as e:
        raise SystemExit(str(e))
    if not cells:
        raise SystemExit(f"No sudoku grid found in {sys.argv[1]}")

    inputs = [cell_to_cnn_input(jpg) for row in cells for jpg in row]
    probs = [list(p) for p in cnn.load(str(MODEL_PATH)).predict(inputs)]

    result = solve_sudoku(probs)
    if result is None:
        raise SystemExit("Found the grid, but cannot build valid solution based on CNN read.")
    print_solution(result)


if __name__ == "__main__":
    main()