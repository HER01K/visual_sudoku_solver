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
from sudoku_cells import extract_cell_candidates
from csp_solver import solve_sudoku
from cnn_input import cell_to_cnn_input

MODEL_PATH = ROOT / "cnn" / "model.bin"


def solve_photo(model, path):
    first_probs = None
    for cells in extract_cell_candidates(path):
        inputs = [cell_to_cnn_input(jpg) for row in cells for jpg in row]
        probs = [list(p) for p in model.predict(inputs)]
        result = solve_sudoku(probs)

        if result is not None:
            return probs, result

        if first_probs is None:
            first_probs = probs

    return first_probs, None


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
        probs, result = solve_photo(cnn.load(str(MODEL_PATH)), sys.argv[1])
    except FileNotFoundError as e:
        raise SystemExit(str(e))
    if probs is None:
        raise SystemExit(f"No sudoku grid found in {sys.argv[1]}")
    if result is None:
        raise SystemExit("Found the grid, but cannot build valid solution based on CNN read.")

    print_solution(result)


if __name__ == "__main__":
    main()