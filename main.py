"""
main.py - Visual Sudoku Solver, start to finish.

    photo -> preprocessing (find grid, cut 81 cells) -> CNN (digit probabilities) -> CSP solver -> printed solution

Usage:
    python main.py photo.jpg

Assumes dark digits on light paper and a roughly upright photo.
"""

import importlib.util
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "preprocessing"))
sys.path.insert(0, str(ROOT / "csp"))

import cnn
from sudoku_cells import extract_cells
from csp_solver import solve_sudoku

MODEL_PATH = ROOT / "cnn" / "model.bin"
TRAINING_SCRIPT = ROOT / "cnn" / "parse_chars74k_dataset.py"

# Cell -> CNN input settings (the preprocessor returns whole cells, grid lines included)
CELL_TRIM = 0.14           # fraction trimmed off each side of a cell to drop grid lines
MIN_CONTRAST = 30          # ink must beat the paper by this much (0-255) or the cell is empty
INK_FRACTION = 0.5         # pixels at least this fraction of the peak ink count as strokes
MIN_BLOB_FRACTION = 0.003  # ignore specks smaller than this share of the cell
MIN_EDGE_BLOB = 0.15       # pieces touching the trimmed edge thinner than this are leftover grid line
MIN_INK_FRACTION = 0.015   # total digit area below this share of the cell -> empty


def load_normalize_img():
    """Reuse normalize_img from the training-data script, cells get the same centring/scaling as the CNN"""
    spec = importlib.util.spec_from_file_location("parse_chars74k_dataset", TRAINING_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.normalize_img


def cell_to_cnn_input(jpg: bytes, normalize_img) -> bytes:
    """One cell (JPEG bytes) -> 784 bytes: 28x28, white digit on black, or zeros if empty."""
    cell = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    h, w = cell.shape
    my, mx = int(round(h * CELL_TRIM)), int(round(w * CELL_TRIM))
    crop = cell[my:h - my, mx:w - mx]

    paper = np.median(crop)
    ink = np.clip(paper - crop.astype(np.float32), 0, None)
    peak = float(ink.max())
    blank = bytes(28 * 28)
    if peak < MIN_CONTRAST:
        return blank

    mask = (ink >= INK_FRACTION * peak).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    ch, cw = crop.shape
    keep = np.zeros_like(mask)
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        touches_edge = x == 0 or y == 0 or x + bw == cw or y + bh == ch
        line_like = touches_edge and min(bw / cw, bh / ch) < MIN_EDGE_BLOB
        if line_like or area < MIN_BLOB_FRACTION * ch * cw:
            continue
        keep[labels == i] = 1
    if keep.sum() < MIN_INK_FRACTION * ch * cw:
        return blank

    keep = cv2.dilate(keep, np.ones((3, 3), np.uint8))  # retains anti-aliased stroke edges
    digit = ink * keep
    digit = np.clip(digit * (255.0 / digit.max()), 0, 255).astype(np.uint8)
    return normalize_img(digit).astype(np.uint8).tobytes()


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

    normalize_img = load_normalize_img()
    inputs = [cell_to_cnn_input(jpg, normalize_img) for row in cells for jpg in row]
    probs = [list(p) for p in cnn.load(str(MODEL_PATH)).predict(inputs)]

    result = solve_sudoku(probs)
    if result is None:
        raise SystemExit("Found the grid, but cannot build valid solution based on CNN read.")
    print_solution(result)


if __name__ == "__main__":
    main()